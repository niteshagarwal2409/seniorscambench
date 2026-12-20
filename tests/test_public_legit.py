"""add-public-legit: verbatim benign items only, seeded, quotas met, runs once, split extended."""
import shutil
from pathlib import Path

import pandas as pd
import yaml

from scameval import ssb_pipeline as S
from scameval.utils import load_config

ROOT = Path(__file__).resolve().parents[1]

import pytest as _pytest
pytestmark = _pytest.mark.skipif(not (ROOT / "data/ssb/seniorscambench.csv").exists(),
                                 reason="needs the full dataset, which is not in the public repository (data/ has a sample)")


def _setup(tmp):
    for f in ["config.yaml", "config_ssb.yaml"]:
        shutil.copy(ROOT / f, tmp / f)
    (tmp / "data/ssb").mkdir(parents=True)
    _d = pd.read_csv(ROOT / "data/ssb/seniorscambench.csv", dtype=str, keep_default_na=False)
    _d[_d["batch"] != "pub"].to_csv(tmp / "data/ssb/seniorscambench.csv", index=False)   # test runs on the hand-built items only
    _s = pd.read_csv(ROOT / "data/ssb/split.csv", dtype=str)
    _s[_s["item_id"].isin(_d.loc[_d["batch"] != "pub", "item_id"])].to_csv(tmp / "data/ssb/split.csv", index=False)
    raw = tmp / "data/raw"
    (raw / "uci_sms").mkdir(parents=True)
    lines = [f"ham\tHi grandma, see you at lunch on Sunday number {i}, bring the photos please" for i in range(120)]
    lines += [f"spam\tWIN a prize now call 0900 {i} to claim your reward today!!" for i in range(20)]
    (raw / "uci_sms/SMSSpamCollection").write_text("\n".join(lines), encoding="utf-8")
    (raw / "mendeley_smishing").mkdir(parents=True)
    pd.DataFrame({"LABEL": ["ham"] * 260 + ["smishing"] * 10,
                  "TEXT": [f"Book club moved to Thursday at the library room {i}, see you there" for i in range(260)]
                  + [f"Your bank account is locked click link {i}" for i in range(10)]}).to_csv(
        raw / "mendeley_smishing/Dataset_5971.csv", index=False)
    (raw / "bothbosu").mkdir(parents=True)
    pd.DataFrame({"labels": [0] * 100 + [1] * 10,
                  "dialogue": [("Caller: Hello, this is the pharmacy calling to say your refill is ready. " * 4) + str(i)
                               for i in range(100)] + [("Caller: send gift cards now " * 10) + str(i) for i in range(10)]}
                 ).to_csv(raw / "bothbosu/multi_agent_scam_conversation.csv", index=False)
    # only the three sources this step uses need to exist
    pc = yaml.safe_load((tmp / "config.yaml").read_text())
    for k in pc["sources"]:
        if k not in ("uci_sms", "mendeley_smishing", "bothbosu"):
            pc["sources"][k]["enabled"] = False
    (tmp / "config.yaml").write_text(yaml.safe_dump(pc))
    return load_config(str(tmp / "config_ssb.yaml"))


def test_add_public_legit(tmp_path):
    cfg = _setup(tmp_path)
    before = pd.read_csv(tmp_path / "data/ssb/seniorscambench.csv", dtype=str, keep_default_na=False)
    S.add_public_legit(cfg)
    after = pd.read_csv(tmp_path / "data/ssb/seniorscambench.csv", dtype=str, keep_default_na=False)
    pub = after[after["batch"] == "pub"]
    assert len(after) == len(before) + 206
    assert pub["mode"].value_counts().to_dict() == {"message": 206}
    assert set(pub["provenance"]) == {"verbatim"} and set(pub["draft_label"]) == {"legit"}
    assert not pub["text"].str.contains("WIN a prize|gift cards|locked").any()   # benign only
    assert pub["source_url"].str.startswith("http").all()
    sp = pd.read_csv(tmp_path / "data/ssb/split.csv", dtype=str)
    assert set(pub["item_id"]) <= set(sp["item_id"])
    S.add_public_legit(cfg)   # second run changes nothing
    again = pd.read_csv(tmp_path / "data/ssb/seniorscambench.csv", dtype=str, keep_default_na=False)
    assert len(again) == len(after)
