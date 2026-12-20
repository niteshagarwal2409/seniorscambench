"""Prompt files and output parsing.

A prompt file has a [SYSTEM] part and a [USER] part. The placeholders {message} and {channel}
are filled per item. Parsers turn a model's raw reply into:
  pred_label   - a taxonomy key, 'scam_untyped' (scam with no usable type), 'not_scam', or 'unparsed'
  pred_is_scam - 1 / 0, or '' if unparsed
"""
import json
import re
from pathlib import Path

from .taxonomy import SCAM_TYPES, normalize_label
from .utils import PipelineError, sha

PLACEHOLDER = "REPLACE_WITH_ASK_HALT_PROMPT"


def load_prompt(path: Path, allow_placeholder=False):
    if not path.exists():
        raise PipelineError(f"Prompt file not found: {path}")
    text = path.read_text(encoding="utf-8")
    if PLACEHOLDER in text and not allow_placeholder:
        raise PipelineError(
            f"{path} still contains the placeholder. Paste the current Ask HALT prompt into it "
            f"(see README, 'The Ask HALT prompt') before running this setup.")
    m = re.search(r"\[SYSTEM\](.*?)\[USER\](.*)", text, flags=re.S)
    if not m:
        raise PipelineError(f"{path} must contain a [SYSTEM] section followed by a [USER] section.")
    system, user = m.group(1).strip(), m.group(2).strip()
    if "{message}" not in user:
        raise PipelineError(f"{path}: the [USER] section must contain {{message}}.")
    return {"system": system, "user": user, "hash": sha(text, 12), "path": str(path)}


def render(prompt, message: str, channel: str):
    # plain replace (not str.format) so braces in the message or in JSON examples are safe
    return prompt["system"], prompt["user"].replace("{channel}", channel or "unknown").replace("{message}", message)


def _first_json(raw: str):
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
    start = raw.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(raw)):
            if raw[i] == "{":
                depth += 1
            elif raw[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(raw[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = raw.find("{", start + 1)
    return None


def _from_label(label, is_scam=None):
    lab = normalize_label(label)
    if lab in SCAM_TYPES:
        return lab, 1
    if lab in ("spam_not_scam", "benign"):
        return lab, 0
    if lab == "uncertain":
        return "uncertain", 0
    if is_scam is True:
        return "scam_untyped", 1
    if is_scam is False:
        return "not_scam", 0
    return "unparsed", ""


def parse_json(raw: str, spec=None):
    obj = _first_json(raw or "")
    if not isinstance(obj, dict):
        return "unparsed", ""
    is_scam = obj.get("is_scam")
    if isinstance(is_scam, str):
        is_scam = {"true": True, "yes": True, "false": False, "no": False}.get(is_scam.strip().lower())
    return _from_label(obj.get("label") or obj.get("scam_type") or obj.get("category"), is_scam)


def parse_rules(raw: str, spec):
    """Ordered regex rules from config: [[pattern, label], ...]; label may be any taxonomy key,
    'scam_untyped' or 'not_scam'. JSON output is tried first if spec.try_json is true."""
    if spec.get("try_json", True):
        lab, s = parse_json(raw)
        if lab != "unparsed":
            return lab, s
    text = raw or ""
    for pattern, label in spec.get("rules", []):
        if re.search(pattern, text, flags=re.I | re.S):
            if label == "scam_untyped":
                return "scam_untyped", 1
            if label == "not_scam":
                return "not_scam", 0
            return _from_label(label)
    return "unparsed", ""


PARSERS = {"json": parse_json, "rules": parse_rules}


def parse(raw, parser_spec):
    spec = parser_spec or {"type": "json"}
    fn = PARSERS.get(spec.get("type", "json"))
    if fn is None:
        raise PipelineError(f"Unknown parser type {spec.get('type')}")
    return fn(raw, spec)
