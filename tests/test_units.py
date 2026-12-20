import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import cohen_kappa_score

from scameval import agreement as agr
from scameval import metrics
from scameval.prompts import parse, load_prompt, PLACEHOLDER
from scameval.utils import PipelineError

CFG = {"seed": 7, "metrics": {"bootstrap_reps": 300}}


def test_kappa_matches_sklearn():
    g = np.random.default_rng(0)
    for _ in range(20):
        a = g.choice(list("abcd"), 200)
        b = np.where(g.random(200) < 0.7, a, g.choice(list("abcd"), 200))
        assert agr.cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b), abs=1e-12)


def test_krippendorff_reference_example():
    # Krippendorff (2011), "Computing Krippendorff's alpha-reliability", nominal example: alpha = 0.743
    A = [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None]
    B = [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3]
    C = [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None]
    D = [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None]
    units = [[x for x in u] for u in zip(A, B, C, D)]
    assert agr.krippendorff_alpha_nominal(units) == pytest.approx(0.743, abs=0.001)


def test_gold_requires_adjudication():
    l1 = pd.DataFrame({"item_id": ["a", "b"], "L1": ["phishing", "benign"]})
    l2 = pd.DataFrame({"item_id": ["a", "b"], "L2": ["phishing", "spam_not_scam"]})
    with pytest.raises(PipelineError):
        agr.build_gold(l1, l2, None)
    adj = pd.DataFrame({"item_id": ["b"], "adjudicated": ["benign"]})
    gold = agr.build_gold(l1, l2, adj)
    assert list(gold["gold"]) == ["phishing", "benign"]
    assert set(gold["n_labelers"]) == {2}


def test_parsers():
    assert parse('{"label": "romance", "is_scam": true}', {"type": "json"}) == ("romance", 1)
    assert parse('```json\n{"label":"benign","is_scam":false}\n```', {"type": "json"}) == ("benign", 0)
    assert parse('{"is_scam": "yes"}', {"type": "json"}) == ("scam_untyped", 1)
    assert parse("no json here", {"type": "json"}) == ("unparsed", "")
    rules = {"type": "rules", "try_json": True,
             "rules": [[r"\bnot\s+(a\s+)?scam\b", "not_scam"], [r"\bscam\b", "scam_untyped"]]}
    assert parse("This is NOT a scam.", rules) == ("not_scam", 0)
    assert parse("Warning: this is a scam!", rules) == ("scam_untyped", 1)


def test_placeholder_blocks_run(tmp_path):
    f = tmp_path / "p.txt"
    f.write_text(f"[SYSTEM]\n{PLACEHOLDER}\n[USER]\n{{message}}")
    with pytest.raises(PipelineError):
        load_prompt(f)


def test_metrics_counts_and_determinism():
    gold = pd.DataFrame({"item_id": [f"i{k}" for k in range(8)],
                         "gold": ["phishing", "phishing", "romance", "romance", "benign", "spam_not_scam",
                                  "uncertain", "investment"]})
    pred = pd.DataFrame({"item_id": gold["item_id"],
                         "pred_label": ["phishing", "not_scam", "investment", "romance", "benign", "phishing",
                                        "benign", "investment"],
                         "pred_is_scam": ["1", "0", "1", "1", "0", "1", "0", "1"], "cost_usd": "0"})
    long, misses, mc, meta = metrics.compute(gold, {"x": pred, "y": pred}, CFG)
    m = misses[misses["setup"] == "x"].set_index("scam_type")
    assert m.loc["phishing", "missed"] == 1 and m.loc["phishing", "n_items"] == 2
    assert m.loc["romance", "missed"] == 0 and m.loc["romance", "flagged_wrong_type"] == 1
    assert meta["n_uncertain_excluded"] == 1
    v = long.set_index(["setup", "metric"])["value"]
    assert v[("x", "bin_recall")] == pytest.approx(4 / 5)
    assert v[("x", "fpr_spam_not_scam")] == 1.0
    long2, *_ = metrics.compute(gold, {"x": pred, "y": pred}, CFG)
    pd.testing.assert_frame_equal(long, long2)


def test_mcnemar_exact():
    gold = pd.DataFrame({"item_id": [f"i{k}" for k in range(10)], "gold": ["phishing"] * 10})
    a = pd.DataFrame({"item_id": gold["item_id"], "pred_label": ["phishing"] * 10, "pred_is_scam": ["1"] * 10})
    b = pd.DataFrame({"item_id": gold["item_id"], "pred_label": ["not_scam"] * 6 + ["phishing"] * 4,
                      "pred_is_scam": ["0"] * 6 + ["1"] * 4})
    _, _, mc, _ = metrics.compute(gold, {"a": a, "b": b}, CFG)
    assert mc.iloc[0]["a_right_b_wrong"] == 6
    assert mc.iloc[0]["p_value"] == pytest.approx(2 / 64)  # exact two-sided binomial, 6 vs 0
