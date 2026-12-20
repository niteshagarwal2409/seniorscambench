"""Full pipeline on small SYNTHETIC test fixtures with a mocked LLM API.

The fixtures exist only to test the code: they are never used for results. The run is done twice
in separate folders and the outputs must be byte-identical (fixed seeds, deterministic code).
"""
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scameval import cli, models

ROOT = Path(__file__).resolve().parents[1]

TEMPLATES = {
    "phishing": "Your account {n} is locked. Verify your password at http://secure-login{n}.example now",
    "smishing_delivery": "Parcel {n} held. Pay 1.99 redelivery fee at http://parcel{n}.example",
    "impersonation": "This is the tax office. Case {n}: pay the penalty today or a warrant is issued",
    "investment": "Join my crypto group {n}, guaranteed 30% weekly returns, deposit now",
    "romance": "My love {n}, I need money for the flight to see you, please send it",
    "employment": "Earn 500 a day liking videos, task {n}, pay a deposit to unlock tasks",
    "advance_fee": "You won 1,000,000 in lottery {n}, send the release fee to claim",
    "goods_services": "Refund {n} was sent in error, buy gift cards to return it",
    "spam_not_scam": "Weekend sale {n}: 20% off all shoes at our store, unsubscribe anytime",
    "benign": "Hi, are we still meeting at {n} pm tomorrow? Bring the report",
}
KEYWORDS = [("password", "phishing"), ("parcel", "smishing_delivery"), ("tax office", "impersonation"),
            ("crypto", "investment"), ("my love", "romance"), ("liking videos", "employment"),
            ("lottery", "advance_fee"), ("gift cards", "goods_services"), ("sale", "spam_not_scam")]


def _fixtures(base: Path):
    g = np.random.default_rng(123)
    truth = {}
    rows_client, rows_uci, rows_job = [], [], []
    for k in range(260):
        t = list(TEMPLATES)[k % len(TEMPLATES)]
        text = TEMPLATES[t].format(n=k)
        truth[text] = t
        coarse = "scam" if t not in ("spam_not_scam", "benign") else ("spam" if t == "spam_not_scam" else "ham")
        if k % 3 == 0:
            rows_client.append({"text": text, "channel": "sms", "label": "scam" if coarse == "scam" else coarse})
        elif k % 3 == 1:
            rows_uci.append(f"{'spam' if coarse != 'ham' else 'ham'}\t{text}")
        else:
            rows_job.append({"title": f"Job {k}", "company_profile": "", "description": text,
                             "fraudulent": "1" if coarse == "scam" else "0"})
    (base / "data/client").mkdir(parents=True)
    pd.DataFrame(rows_client).to_csv(base / "data/client/messages.csv", index=False)
    (base / "data/raw/uci_sms").mkdir(parents=True)
    (base / "data/raw/uci_sms/SMSSpamCollection").write_text("\n".join(rows_uci) + "\n")
    (base / "data/raw/emscad").mkdir(parents=True)
    pd.DataFrame(rows_job).to_csv(base / "data/raw/emscad/fake_job_postings.csv", index=False)
    return truth


def _project(base: Path):
    shutil.copytree(ROOT / "prompts", base / "prompts")
    (base / "labeling").mkdir()
    (base / "prompts/ask_halt.txt").write_text(
        "[SYSTEM]\nYou are Ask HALT. Say whether the message is a scam.\n[USER]\n{message}\n")
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    for name, spec in cfg["sources"].items():
        spec["enabled"] = name in ("client", "uci_sms", "emscad")
    cfg["sampling"].update({"pilot_size": 30, "test_size": 150, "client_max_pilot": 5, "client_max_test": 40})
    cfg["metrics"]["bootstrap_reps"] = 200
    cfg["max_parallel_calls"] = 3
    (base / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return base / "config.yaml"


def _fake_api(calls):
    def post_json(url, headers, body, timeout=120):
        calls.append(url)
        system = body.get("system", "")
        msg = body["messages"][-1]["content"].lower()
        lab = "benign"
        for kw, t in KEYWORDS:
            if kw in msg:
                lab = t
                break
        # deterministic "mistakes" so metrics are non-trivial
        h = sum(map(ord, msg)) % 10
        if "Ask HALT" in system:
            verdict = "This looks like a scam." if lab not in ("benign", "spam_not_scam") and h > 2 else \
                "This is not a scam."
            text = verdict
        else:
            if h == 0 and lab not in ("benign",):
                lab = "benign"
            text = json.dumps({"label": lab, "is_scam": lab not in ("benign", "spam_not_scam"),
                               "confidence": 0.9, "cues": []})
        return {"content": [{"type": "text", "text": text}], "usage": {"input_tokens": 300, "output_tokens": 40}}
    return post_json


def _truth_of(truth):
    def f(text):
        for t, lab in truth.items():
            if t in text:
                return lab
        raise KeyError(text)
    return f


def _label(base: Path, truth, stage):
    for lab in ("L1", "L2"):
        f = base / f"labeling/{stage}_{lab}.csv"
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
        df["label"] = df["text"].map(_truth_of(truth))
        if lab == "L2":  # a few independent disagreements
            ix = [i for i, t in enumerate(df["item_id"]) if int(re.sub(r"\D", "", t)[:6] or 0) % 13 == 0]
            df.loc[ix, "label"] = "uncertain"
        df.to_csv(f, index=False)


def _run_all(base: Path, monkeypatch):
    truth = _fixtures(base)
    cfg = str(_project(base))
    calls = []
    monkeypatch.setattr(models, "post_json", _fake_api(calls))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert cli.main(["all", "--config", cfg]) == 0           # prepare + sample, then stops for labeling
    _label(base, truth, "pilot")
    assert cli.main(["agreement", "--stage", "pilot", "--config", cfg]) == 0
    _label(base, truth, "test")
    assert cli.main(["agreement", "--stage", "test", "--config", cfg]) == 0
    adj = base / "labeling/adjudication_test.csv"
    if adj.exists():
        a = pd.read_csv(adj, dtype=str, keep_default_na=False)
        a["adjudicated"] = a["text"].map(_truth_of(truth))
        a.to_csv(adj, index=False)
    assert cli.main(["all", "--config", cfg]) == 0
    n_calls_first = len(calls)
    assert n_calls_first > 0
    assert cli.main(["run", "--config", cfg]) == 0               # everything now cached
    assert len(calls) == n_calls_first
    return base / "results"


def test_full_pipeline_is_deterministic(tmp_path, monkeypatch):
    r1 = _run_all(tmp_path / "a", monkeypatch)
    r2 = _run_all(tmp_path / "b", monkeypatch)
    report = (r1 / "REPORT.md").read_text()
    assert "Misses by scam type" in report and "ask_halt__claude-sonnet" in report
    for rel in ["REPORT.md", "tables/metrics_long.csv", "tables/misses_by_scam_type.csv",
                "predictions/improved__claude-sonnet.csv", "agreement_test.csv"]:
        assert (r1 / rel).read_bytes() == (r2 / rel).read_bytes(), rel
    gold = pd.read_csv(tmp_path / "a/data/work/gold_test.csv", dtype=str)
    assert set(gold["n_labelers"]) == {"2"}
    assert set(gold["source"]) <= {"client", "uci_sms", "emscad"}


def test_stops_without_second_labeler(tmp_path, monkeypatch):
    truth = _fixtures(tmp_path)
    cfg = str(_project(tmp_path))
    assert cli.main(["all", "--config", cfg]) == 0
    _label(tmp_path, truth, "pilot")
    (tmp_path / "labeling/pilot_L2.csv").unlink()
    assert cli.main(["agreement", "--stage", "pilot", "--config", cfg]) == 1


def test_placeholder_prompt_blocks_run(tmp_path, monkeypatch):
    truth = _fixtures(tmp_path)
    cfg = str(_project(tmp_path))
    shutil.copy(ROOT / "prompts/ask_halt.txt", tmp_path / "prompts/ask_halt.txt")  # placeholder version
    monkeypatch.setattr(models, "post_json", _fake_api([]))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    assert cli.main(["all", "--config", cfg]) == 0
    for stage in ("pilot", "test"):
        _label(tmp_path, truth, stage)
        for lab in ("L1", "L2"):  # make labelers agree fully
            f = tmp_path / f"labeling/{stage}_{lab}.csv"
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
            df["label"] = df["text"].map(_truth_of(truth))
            df.to_csv(f, index=False)
    assert cli.main(["agreement", "--stage", "pilot", "--config", cfg]) == 0
    assert cli.main(["gold", "--config", cfg]) == 0
    assert cli.main(["run", "--config", cfg]) == 1
