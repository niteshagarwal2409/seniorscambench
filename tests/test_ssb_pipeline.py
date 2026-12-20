"""SeniorScamBench pipeline end to end with mocked Anthropic, OpenAI and Gemini APIs.
Uses a stand-in Ask HALT prompt (Ask HALT's confidential files are not needed for tests)."""
import json
import shutil
from pathlib import Path

import pandas as pd
from scameval.utils import PipelineError
import yaml

from scameval import cli, models

ROOT = Path(__file__).resolve().parents[1]

import pytest as _pytest
pytestmark = _pytest.mark.skipif(not (ROOT / "data/ssb/seniorscambench.csv").exists(),
                                 reason="needs the full dataset, which is not in the public repository (data/ has a sample)")
MD = "# x\n## 1. System prompt\n```\nYou are the analysis engine behind {product}.\n{kb}\n```\n"
PATTERNS = {"version": "t", "categories": {"delivery": {"description": "d", "tells": ["t"], "verify": "v"}},
            "payment_story": {"description": "p", "verify": "v"}, "alerts": []}


def _project(base: Path):
    (base / "private/ask_halt").mkdir(parents=True)
    (base / "private/ask_halt/ask_halt_current_prompt.md").write_text(MD)
    (base / "private/ask_halt/ask_halt_knowledge_base_patterns.json").write_text(json.dumps(PATTERNS))
    shutil.copytree(ROOT / "prompts", base / "prompts")
    (base / "data/ssb").mkdir(parents=True)
    _d = pd.read_csv(ROOT / "data/ssb/seniorscambench.csv", dtype=str, keep_default_na=False)
    _d[_d["batch"] != "pub"].to_csv(base / "data/ssb/seniorscambench.csv", index=False)   # test runs on the hand-built items only
    cfg = yaml.safe_load((ROOT / "config_ssb.yaml").read_text())
    cfg["metrics"]["bootstrap_reps"] = 200
    cfg["repeats"] = 2
    (base / "config_ssb.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(base / "config_ssb.yaml")


def _fake(calls):
    def verdict_for(text, system):
        t = text.lower()
        scammy = any(w in t for w in ["gift card", "verify", "code", "bail", "crypto", "fee", "suspended", "anydesk",
                                     "medicare id", "wire", "zelle", "warrant", "won", "darling"])
        h = sum(map(ord, text)) % 7
        if "minimal" in system or "help people decide" in system:   # plain prompt: noisier
            return "looks_safe" if h == 0 else ("likely_scam" if scammy else "not_sure")
        return "likely_scam" if scammy else ("not_sure" if h == 1 else "looks_safe")

    def tool_input(body_text, system):
        v = verdict_for(body_text, system)
        return {"verdict": v, "category": "bank_impostor", "red_flags": ["x"], "action_steps": ["y"],
                "crisis": False, "confidence": 0.8}

    def oob_reply(text):
        return ("Yes, this looks like a scam. Do not pay." if verdict_for(text, "") == "likely_scam"
                else "This is probably legitimate, but you can call the company to check.")

    def post_json(url, headers, body, timeout=120):
        calls.append(url)
        # behave like the real APIs (Dec 2026): Sonnet 5.5 rejects forced tools and sampling parameters;
        # GPT-6.x rejects function tools on chat/completions
        if "anthropic" in url and "sonnet-5-5" in body.get("model", ""):
            if body.get("tool_choice", {}).get("type") in ("any", "tool"):
                raise PipelineError('HTTP 400: tool_choice: type "tool" and "any" are not supported for this model.')
            if "temperature" in body:
                raise PipelineError("HTTP 400: temperature is not supported for this model")
            if "tools" in body:
                tl = body["tools"][0]
                assert tl.get("strict") is True and tl["input_schema"]["additionalProperties"] is False
        if "openai.com/v1/chat/completions" in url and "tools" in body:
            raise PipelineError("HTTP 400: Function tools with reasoning_effort are not supported; use /v1/responses")
        if "deepseek" in url:   # the judge
            reply = body["messages"][-1]["content"]
            v = "likely_scam" if "scam. Do not pay" in reply else "looks_safe"
            return {"model": "deepseek-flash", "choices": [{"message": {"tool_calls": [{"function": {
                "name": "record_judgement", "arguments": json.dumps({"verdict": v, "reason": "r"})}}]}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 40}}
        if "anthropic" in url and "tools" not in body:   # out of the box: plain text
            return {"model": "claude-sonnet-5-5", "content": [{"type": "text", "text": oob_reply(body["messages"][0]["content"])}],
                    "usage": {"input_tokens": 150, "output_tokens": 300}}
        if "openai" in url and "tools" not in body:
            return {"model": "gpt-6.2-sol", "choices": [{"message": {"content": oob_reply(body["messages"][-1]["content"])}}],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 700}}
        if "anthropic" in url:
            inp = tool_input(body["messages"][0]["content"], body["system"])
            return {"content": [{"type": "tool_use", "name": "record_verdict", "input": inp}],
                    "usage": {"input_tokens": 1800, "output_tokens": 220}}
        if "openai.com/v1/responses" in url:
            assert body["tool_choice"] == {"type": "function", "name": "record_verdict"} and "seed" not in body
            inp = tool_input(body["input"], body["instructions"])
            return {"model": "gpt-6.2-sol-2026-11-20",
                    "output": [{"type": "reasoning", "summary": []},
                               {"type": "function_call", "name": "record_verdict", "arguments": json.dumps(inp)}],
                    "usage": {"input_tokens": 1800, "output_tokens": 600}}
        inp = tool_input(body["contents"][0]["parts"][0]["text"], body["systemInstruction"]["parts"][0]["text"])
        return {"candidates": [{"content": {"parts": [{"functionCall": {"name": "record_verdict", "args": inp}}]}}],
                "usageMetadata": {"promptTokenCount": 1800, "candidatesTokenCount": 200, "thoughtsTokenCount": 500}}
    return post_json


def _label(base, which, drafts):
    for L in ("L1", "L2"):
        f = base / f"labeling/ssb_{which}_{L}.csv"
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        d = drafts.set_index("item_id")
        df["label"] = df["item_id"].map(d["draft_label"])
        df["category"] = df["item_id"].map(d["draft_category"])
        if L == "L2":  # a few independent disagreements
            ix = df.index[df["item_id"].isin(["rt-05", "bn-23", "rt-44"])]
            df.loc[ix, "label"] = "uncertain"
            df.loc[ix, "category"] = ""
        df.to_csv(f, index=False)
    adj = base / f"labeling/ssb_adjudication_{which}.csv"


def _run_all(base: Path, monkeypatch):
    cfg = _project(base)
    calls = []
    monkeypatch.setattr(models, "post_json", _fake(calls))
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.setenv(k, "test")
    drafts = pd.read_csv(base / "data/ssb/seniorscambench.csv", dtype=str, keep_default_na=False)
    assert cli.main(["ssb-split", "--config", cfg]) == 0
    assert cli.main(["check-keys", "--config", cfg]) == 0
    assert cli.main(["pilot", "--config", cfg]) == 0
    pilot = pd.read_csv(base / "results/ssb/pilot_cost.csv")
    assert len(pilot) == 5 and (pilot["unparsed"] == 0).all()
    assert len(pd.read_csv(base / "results/ssb/predictions/pilot/oob__gpt.csv")) == 30   # 30-item pilot sample
    assert cli.main(["ssb-sheets", "--split", "test", "--config", cfg]) == 0
    sheet = pd.read_csv(base / "labeling/ssb_test_L1.csv", dtype=str)
    assert "draft_label" not in sheet.columns and "draft_category" not in sheet.columns  # blind
    _label(base, "test", drafts)
    assert cli.main(["ssb-agreement", "--split", "test", "--config", cfg]) == 0
    adj = base / "labeling/ssb_adjudication_test.csv"
    if adj.exists():
        a = pd.read_csv(adj, dtype=str, keep_default_na=False)
        d = drafts.set_index("item_id")
        a["adjudicated_label"] = a["item_id"].map(d["draft_label"])
        a["adjudicated_category"] = a["item_id"].map(d["draft_category"])
        a.to_csv(adj, index=False)
    assert cli.main(["ssb-gold", "--split", "test", "--config", cfg]) == 0
    # a tuning round is dev-only: the test split always runs every setup together
    assert cli.main(["ssb-run", "--split", "test", "--setup", "improved__sonnet", "--config", cfg]) == 1
    assert cli.main(["ssb-run", "--split", "test", "--config", cfg]) == 0
    n_calls = len(calls)
    assert cli.main(["ssb-evaluate", "--split", "test", "--config", cfg]) == 0
    assert cli.main(["ssb-run", "--split", "test", "--config", cfg]) == 0   # all cached now
    assert len(calls) == n_calls
    return base / "results/ssb"


def test_ssb_end_to_end_and_reproducible(tmp_path, monkeypatch):
    r1 = _run_all(tmp_path / "a", monkeypatch)
    r2 = _run_all(tmp_path / "b", monkeypatch)
    rep = (r1 / "REPORT.md").read_text()
    for needle in ["critical miss", "Misses by scam category", "ask_halt__sonnet", "oob__gpt", "Out-of-the-box setups",
                   "Differences from the comparison baseline (improved__sonnet)",
                   "What these data cannot support", "Agreement between the two labeling passes",
                   "Sensitivity: without the items based on public comments"]:
        assert needle in rep, needle
    for rel in ["REPORT.md", "tables/headline.csv", "tables/by_scam_category.csv",
                "predictions/test/improved__gpt.csv"]:
        assert (r1 / rel).read_bytes() == (r2 / rel).read_bytes(), rel
    gold = pd.read_csv(tmp_path / "a/data/work/ssb_gold_test.csv", dtype=str)
    assert set(gold["n_labelers"]) == {"2"}
    preds = pd.read_csv(r1 / "predictions/test/ask_halt__sonnet.csv")
    assert preds["repeat"].nunique() == 2
    oob = pd.read_csv(r1 / "predictions/test/oob__sonnet.csv")
    assert set(oob["verdict"]) <= {"likely_scam", "looks_safe"} and (oob["judge_verdict"] == oob["verdict"]).all()
    head = pd.read_csv(r1 / "tables/headline.csv")
    ca = head[(head.setup == "oob__sonnet") & (head.metric == "category_accuracy_on_scams")]["value"]
    assert ca.isna().all()   # no category out of the box


def test_split_is_fixed_and_stratified(tmp_path, monkeypatch):
    cfg = _project(tmp_path)
    assert cli.main(["ssb-split", "--config", cfg]) == 0
    s1 = (tmp_path / "data/ssb/split.csv").read_text()
    assert cli.main(["ssb-split", "--config", cfg]) == 0
    assert (tmp_path / "data/ssb/split.csv").read_text() == s1   # never changes once written
    sp = pd.read_csv(tmp_path / "data/ssb/split.csv")
    assert 0.2 < (sp["split"] == "dev").mean() < 0.32


def test_deepseek_pilot_with_tool_choice_fallback(tmp_path, monkeypatch):
    import urllib.error, io
    base = tmp_path
    _project(base)
    cfgd = yaml.safe_load((ROOT / "config_ssb_deepseek.yaml").read_text())
    (base / "config_ssb_deepseek.yaml").write_text(yaml.safe_dump(cfgd, sort_keys=False))
    seen = {"forced": 0, "auto": 0}

    def post_json(url, headers, body, timeout=120):
        assert "api.deepseek.com" in url and headers["Authorization"] == "Bearer k"
        if isinstance(body["tool_choice"], dict):     # pretend DeepSeek rejects forcing a function
            seen["forced"] += 1
            raise urllib.error.HTTPError(url, 400, "bad", {}, io.BytesIO(b'{"error":"tool_choice not supported"}'))
        seen["auto"] += 1
        inp = {"verdict": "likely_scam", "category": "delivery", "red_flags": ["a"], "action_steps": ["b"],
               "crisis": False, "confidence": 0.7}
        return {"choices": [{"message": {"tool_calls": [{"function": {"name": "record_verdict",
                                                                        "arguments": json.dumps(inp)}}]}}],
                "usage": {"prompt_tokens": 1700, "completion_tokens": 300}}
    monkeypatch.setattr(models, "post_json", post_json)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "k")
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    cfg = str(base / "config_ssb_deepseek.yaml")
    assert cli.main(["ssb-split", "--config", cfg]) == 0
    assert cli.main(["check-keys", "--config", cfg]) == 0
    assert cli.main(["pilot", "--config", cfg]) == 0
    pc = pd.read_csv(base / "results/ssb_deepseek/pilot_cost.csv")
    assert len(pc) == 3 and (pc["unparsed"] == 0).all() and seen["auto"] > 0


def test_dev_tuning_round_runs_only_named_setups(tmp_path, monkeypatch):
    base = tmp_path / "a"
    _run_all(base, monkeypatch)
    cfg = str(base / "config_ssb.yaml")
    import shutil
    w = base / "data/work"
    shutil.copy(w / "ssb_gold_test.csv", w / "ssb_gold_dev.csv")   # stand-in dev gold for the test
    shutil.rmtree(base / "results/ssb/predictions/dev", ignore_errors=True)
    assert cli.main(["ssb-run", "--split", "dev", "--setup", "nope", "--config", cfg]) == 1
    assert cli.main(["ssb-run", "--split", "dev", "--setup", "improved__sonnet,ask_halt__sonnet",
                     "--repeats", "1", "--config", cfg]) == 0
    out = sorted(p.name for p in (base / "results/ssb/predictions/dev").glob("*.csv"))
    assert out == ["ask_halt__sonnet.csv", "improved__sonnet.csv"]
    assert pd.read_csv(base / "results/ssb/predictions/dev/improved__sonnet.csv")["repeat"].nunique() == 1


def test_hard_set_is_test_only_balanced_and_disjoint():
    """The hard set (config_ssb_hard.yaml): 270 test-only items, balanced, no overlap with the 540,
    blind sheets for two labelers, and no development items to tune on."""
    import yaml
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root / "config_ssb_hard.yaml").read_text())
    items = pd.read_csv(root / cfg["ssb_paths"]["items"], dtype=str, keep_default_na=False)
    split = pd.read_csv(root / cfg["ssb_paths"]["split"], dtype=str)
    main = pd.read_csv(root / "data/ssb/seniorscambench.csv", dtype=str, keep_default_na=False)
    assert len(items) == 270 and set(split["split"]) == {"test"} and set(split.item_id) == set(items.item_id)
    assert (items.draft_label == "scam").sum() == (items.draft_label == "legit").sum() == 135
    assert items[items.draft_label == "scam"].draft_category.value_counts().eq(15).all()
    assert not set(items.item_id) & set(main.item_id) and not set(items.text) & set(main.text)
    assert items.max_sim_to_540.astype(float).max() < 0.7
    for m in ["message", "call", "payment"]:
        sub = items[items["mode"] == m]
        assert (sub.draft_label == "scam").sum() == (sub.draft_label == "legit").sum()
    for L in cfg["labelers"]:
        sh = pd.read_csv(root / cfg["ssb_paths"]["labels"] / f"ssb_test_{L}.csv", dtype=str, keep_default_na=False)
        assert set(sh.item_id) == set(items.item_id) and list(sh.columns) == ["item_id", "mode", "text", "label",
                                                                               "category", "notes"]
        assert "draft" not in " ".join(sh.columns)
