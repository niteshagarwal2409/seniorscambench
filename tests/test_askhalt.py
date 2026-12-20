import json
from pathlib import Path

import pandas as pd
import pytest

from scameval import askhalt, models, ssb
from scameval.utils import PipelineError

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "private/ask_halt"
needs_private = pytest.mark.skipif(not (PRIVATE / "ask_halt_knowledge_base_patterns.json").exists(),
                                   reason="Ask HALT's confidential files not present")

TEMPLATE_MD = """# x
## 1. System prompt
```
You are the analysis engine behind {product}.
RULES
{kb}
```
## 2. other
"""
PATTERNS = {"version": "v1", "categories": {
    "delivery": {"description": "Fake parcel texts.", "tells": ["Fee", "Odd link"], "verify": "Use the real site.",
                 "steps": ["x"]}},
    "payment_story": {"description": "Gift cards = scam.", "verify": "Stop."},
    "alerts": [{"date": "2026-11-01", "title": "Holiday texts", "summary": "More fakes.", "category": "delivery"}]}


def test_template_and_kb(tmp_path):
    f = tmp_path / "p.md"
    f.write_text(TEMPLATE_MD)
    sys_ = askhalt.build_system(askhalt.load_system_template(f), PATTERNS)
    assert sys_.startswith("You are the analysis engine behind Ask HALT.")
    assert "- delivery: Fake parcel texts. Tells: Fee; Odd link. How to verify: Use the real site." in sys_
    assert "- payment_story: Gift cards = scam. How to verify: Stop." in sys_
    assert "CURRENT ALERTS:" in sys_ and "{kb}" not in sys_
    assert askhalt.render_kb(PATTERNS) == askhalt.render_kb(json.loads(json.dumps(PATTERNS)))  # deterministic


def test_user_turn_matches_documented_layout():
    u = askhalt.build_user("Hello", "call")
    assert u == ("The person is describing a phone call they received:\n\n<submission>\nHello\n</submission>")
    assert "Automatic checks noticed" not in u  # deviation D2
    assert askhalt.build_user("x", "message", checker_signals=["link", "urgent"]).endswith(
        "Automatic checks noticed: link; urgent")
    with pytest.raises(PipelineError):
        askhalt.build_user("x", "email")


def test_forced_tool_request_and_parse(monkeypatch):
    sent = {}

    def fake(url, headers, body, timeout=120):
        sent.update(body)
        return {"content": [{"type": "tool_use", "name": "record_verdict",
                             "input": {"verdict": "likely_scam", "category": "bank_impostor", "red_flags": ["a"],
                                       "action_steps": ["b"], "crisis": False, "confidence": 0.9}}],
                "usage": {"input_tokens": 2000, "output_tokens": 150}}
    monkeypatch.setattr(models, "post_json", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    r, tin, tout = models.call_anthropic_tool("claude-haiku-5-5", "SYS", "USER", askhalt.TOOL, 900)  # forced tool still allowed on Haiku
    assert sent["tool_choice"] == {"type": "tool", "name": "record_verdict"}
    assert sent["max_tokens"] == 900 and "temperature" not in sent  # API default, as in production
    inp, raw = askhalt.parse_tool_reply(r)
    assert inp["verdict"] == "likely_scam" and (tin, tout) == (2000, 150)


@needs_private
def test_real_client_prompt_builds():
    a = askhalt.load_assets(ROOT, {"prompt_md": "private/ask_halt/ask_halt_current_prompt.md",
                                   "patterns_json": "private/ask_halt/ask_halt_knowledge_base_patterns.json"})
    s = a["system"]
    assert "A wrong \"looks_safe\" is the one unforgivable error." in s  # verbatim rule kept
    for cat in askhalt.CATEGORIES:
        assert f"- {cat}: " in s


def test_ssb_validation_requires_source_for_non_ai(tmp_path):
    df = pd.DataFrame([{"item_id": "x1", "text": "Your parcel is held", "mode": "message", "provenance": "verbatim",
                        "source_url": "", "source_note": "", "draft_label": "scam", "draft_category": "delivery",
                        "hard_negative": False, "batch": ""}])
    with pytest.raises(PipelineError):
        ssb.validate(df)
    df.loc[0, "source_url"] = "https://consumer.ftc.gov/x"
    ssb.validate(df)
    assert ssb.norm_category("Bank Impostor") == "bank_impostor" and ssb.norm_category("none") == ""


def test_temperature_seed_and_version_recorded(monkeypatch):
    """Temperature and seed are sent when configured; the model version comes back in LAST_CALL;
    an API that rejects temperature is retried without it and the record says so."""
    sent = []

    def fake(url, hdr, body):
        sent.append(body)
        if "openai" in url and "temperature" in body:
            raise models.PipelineError("HTTP 400: Unsupported parameter: 'temperature'")
        if "responses" in url:
            return {"model": "gpt-x-2026-11-01",
                    "output": [{"type": "function_call", "name": "record_verdict", "arguments": '{"verdict": "looks_safe"}'}],
                    "usage": {"input_tokens": 5, "output_tokens": 3}}
        return {"model": "gpt-x-2026-11-01", "system_fingerprint": "fp_1",
                "choices": [{"message": {"tool_calls": [{"function": {"name": "record_verdict",
                                                                         "arguments": '{"verdict": "looks_safe"}'}}]}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
    monkeypatch.setattr(models, "post_json", fake)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "x")
    inp, raw, tin, tout = models.call_tool("openai", "gpt-x", "S", "U", askhalt.TOOL, 100, temperature=0, seed=7)
    assert inp == {"verdict": "looks_safe"} and sent[0]["temperature"] == 0 and (tin, tout) == (5, 3)
    assert "temperature" not in sent[-1] and "seed" not in sent[-1]       # Responses API has no seed
    info = models.LAST_CALL.info
    assert info["model_version"] == "gpt-x-2026-11-01" and info["temperature_applied"] is None
    models.call_tool("deepseek", "deepseek-flash", "S", "U", askhalt.TOOL, 100, temperature=0)
    assert sent[-1]["temperature"] == 0 and models.LAST_CALL.info["temperature_applied"] == 0


def test_sonnet_5_5_uses_strict_auto_tool_and_retries_text_reply(monkeypatch):
    """Sonnet 5.5 rejects forced tool use and temperature: the call uses tool_choice auto with a strict tool,
    sends no temperature, and re-asks once if the model answered in text."""
    sent = []

    def fake(url, hdr, body):
        sent.append(body)
        if body["tool_choice"]["type"] != "auto" or "temperature" in body:
            raise models.PipelineError("HTTP 400: not supported for this model")
        if len(sent) == 1:
            return {"model": "claude-sonnet-5-5", "content": [{"type": "text", "text": "It is a scam."}],
                    "usage": {"input_tokens": 10, "output_tokens": 4}}
        return {"model": "claude-sonnet-5-5", "content": [{"type": "thinking", "thinking": ""},
                {"type": "tool_use", "name": "record_verdict", "input": {"verdict": "likely_scam"}}],
                "usage": {"input_tokens": 10, "output_tokens": 6}}
    monkeypatch.setattr(models, "post_json", fake)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    inp, raw, tin, tout = models.call_tool("anthropic", "claude-sonnet-5-5", "S", "U", askhalt.TOOL, 4000, temperature=0)
    assert inp == {"verdict": "likely_scam"} and (tin, tout) == (20, 10) and len(sent) == 2
    tl = sent[0]["tools"][0]
    assert tl["strict"] is True and tl["input_schema"]["additionalProperties"] is False
    assert "minItems" not in json.dumps(tl["input_schema"])
    assert models.LAST_CALL.info["temperature_applied"] is None
    # older models keep the forced tool
    sent.clear()
    monkeypatch.setattr(models, "post_json", lambda u, h, b: sent.append(b) or {
        "content": [{"type": "tool_use", "name": "record_verdict", "input": {"verdict": "looks_safe"}}], "usage": {}})
    models.call_tool("anthropic", "claude-haiku-5-5", "S", "U", askhalt.TOOL, 900, temperature=0)
    assert sent[0]["tool_choice"] == {"type": "tool", "name": "record_verdict"} and sent[0]["temperature"] == 0


def test_read_timeout_is_retried(monkeypatch):
    """A read timeout (seen on the full run, 10 Dec 2026) is retried instead of stopping the run."""
    n = []
    monkeypatch.setattr(models.time, "sleep", lambda s: None)

    def flaky():
        n.append(1)
        if len(n) < 3:
            raise TimeoutError("The read operation timed out")
        return {"ok": True}
    assert models._with_retries(flaky) == {"ok": True} and len(n) == 3
    with pytest.raises(models.PipelineError):
        models._with_retries(lambda: (_ for _ in ()).throw(ConnectionResetError("reset")), tries=2)
