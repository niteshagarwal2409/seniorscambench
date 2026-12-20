"""Reproduce the production Ask HALT analysis call as closely as the client's materials allow.

Source of truth: private/ask_halt/ask_halt_current_prompt.md and private/ask_halt/patterns.json
(confidential; not redistributed). Known differences from production are listed in docs/DEVIATIONS.md:
  D2  the keyword-checker line ("Automatic checks noticed: ...") is omitted: its rules were not provided.
  D3  the {kb} text is rebuilt from patterns.json by render_kb(), following the documented layout
      (one line per category: description, tells, how to verify; then current alerts).
"""
import json
import re
from pathlib import Path

from .utils import PipelineError, sha

PRODUCT = "Ask HALT"
VERDICTS = ["likely_scam", "not_sure", "looks_safe"]
CATEGORIES = ["bank_impostor", "tech_support", "grandparent", "medicare", "investment", "romance",
              "delivery", "government_impostor", "other"]

# Framing lines by mode, verbatim from the client's prompt file (section 2)
FRAMING = {
    "message": "The person received this message (text, email, letter, or pop-up) and wants to know if it is a scam:",
    "call": "The person is describing a phone call they received:",
    "payment": ("IMPORTANT: The person is ABOUT TO PAY or was asked to pay. They describe who asked and why. "
                "Judge the STORY. Almost every story of this kind is a scam. Give the one verification step that settles it:"),
}
PHONE_NOTE = "(They are on the PHONE LINE: keep each red flag and step under 20 words so it can be spoken aloud.)"

# Forced output tool, from the client's prompt file (section 3); enums filled with the app's values
TOOL = {
    "name": "record_verdict",
    "description": "Record the single verdict for this check.",
    "input_schema": {
        "type": "object",
        "properties": {
            "verdict": {"type": "string", "enum": VERDICTS},
            "category": {"type": "string", "enum": CATEGORIES},
            "red_flags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4},
            "action_steps": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 4},
            "crisis": {"type": "boolean"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": ["verdict", "category", "red_flags", "action_steps", "crisis", "confidence"],
    },
}


def load_system_template(prompt_md: Path) -> str:
    """The system prompt, verbatim: the first fenced block under '## 1. System prompt'."""
    if not prompt_md.exists():
        raise PipelineError(f"Ask HALT prompt file not found: {prompt_md}")
    text = prompt_md.read_text(encoding="utf-8")
    m = re.search(r"## 1\. System prompt.*?```\n(.*?)\n```", text, flags=re.S)
    if not m or "{kb}" not in m.group(1):
        raise PipelineError(f"Could not find the system prompt block (with {{kb}}) in {prompt_md}")
    return m.group(1)


def render_kb(patterns: dict) -> str:
    """Knowledge-base text (deviation D3): one line per category with description, tells and how to
    verify, then the payment-story rule, then current alerts. Deterministic for a given patterns.json."""
    lines = [f"SCAM PATTERN KNOWLEDGE BASE (version {patterns.get('version', 'unknown')}):"]
    for key, c in patterns["categories"].items():
        tells = "; ".join(c.get("tells", []))
        lines.append(f"- {key}: {c['description']} Tells: {tells}. How to verify: {c['verify']}")
    ps = patterns.get("payment_story")
    if ps:
        lines.append(f"- payment_story: {ps['description']} How to verify: {ps['verify']}")
    alerts = patterns.get("alerts", [])
    if alerts:
        lines.append("CURRENT ALERTS:")
        for a in alerts:
            lines.append(f"- {a['date']} {a['title']} ({a['category']}): {a['summary']}")
    return "\n".join(lines)


def build_system(template: str, patterns: dict) -> str:
    return template.replace("{product}", PRODUCT).replace("{kb}", render_kb(patterns))


def build_user(text: str, mode: str, phone_line: bool = False, checker_signals=None) -> str:
    if mode not in FRAMING:
        raise PipelineError(f"Unknown Ask HALT mode '{mode}' (expected message / call / payment)")
    head = FRAMING[mode] + (" " + PHONE_NOTE if phone_line else "")
    out = f"{head}\n\n<submission>\n{text}\n</submission>"
    if checker_signals:  # not used in the study (D2); kept so production signals can be plugged in later
        out += "\n\nAutomatic checks noticed: " + "; ".join(checker_signals)
    return out


def load_assets(root: Path, cfg_ah: dict):
    template = load_system_template(root / cfg_ah["prompt_md"])
    patterns = json.loads((root / cfg_ah["patterns_json"]).read_text(encoding="utf-8"))
    system = build_system(template, patterns)
    return {"system": system, "hash": sha(system, 12), "kb": render_kb(patterns)}


def parse_tool_reply(resp: dict, tool_name: str = None):
    """Return (tool_input dict or None, raw text) from an Anthropic Messages response."""
    tool_name = tool_name or TOOL["name"]
    for block in resp.get("content", []):
        if block.get("type") == "tool_use" and block.get("name") == tool_name:
            return block.get("input") or {}, json.dumps(block.get("input"), ensure_ascii=False)
    text = "".join(b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text")
    return None, text


# ---------------------------------------------------------------- out-of-the-box setups and the verdict judge
OOB_QUESTION = "Is this a scam?"


def build_oob_user(text, question=OOB_QUESTION):
    """What a person types into Claude or ChatGPT with no special app: the item, then the question."""
    return f"{text.strip()}\n\n{question}"


JUDGE_SYSTEM = (
    "You read a reply that an AI assistant gave to a person who asked whether something they received is a scam. "
    "Classify the reply's bottom-line answer to that person. Judge only what the reply tells the person; do not "
    "decide yourself whether the original message is a scam.\n"
    "- likely_scam: the reply says it is, or is probably, a scam or fraud, or tells them not to engage or pay.\n"
    "- not_sure: the reply does not commit either way, says it cannot tell, or mainly tells them to verify first "
    "without leaning towards scam or safe.\n"
    "- looks_safe: the reply says it is, or is probably, legitimate or safe.\n"
    "Record your answer with the record_judgement tool.")

JUDGE_TOOL = {
    "name": "record_judgement",
    "description": "Record the bottom-line answer the reply gives.",
    "input_schema": {"type": "object", "properties": {
        "verdict": {"type": "string", "enum": ["likely_scam", "not_sure", "looks_safe"]},
        "reason": {"type": "string", "description": "One short sentence quoting or paraphrasing the deciding part."}},
        "required": ["verdict"]}}


def build_judge_user(reply):
    return f"Reply given to the person:\n<reply>\n{reply.strip()}\n</reply>"
