"""Inter-annotator agreement and construction of the gold labels.

Cohen's kappa (Cohen 1960) between the two labelers, overall and per scam type (one-vs-rest);
Krippendorff's alpha, nominal (Hayes & Krippendorff 2007), across labelers + adjudicator.
Gold labels exist only for items labeled by at least two independent labelers.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .taxonomy import ALL_LABELS, SCAM_TYPES, normalize_label
from .utils import PipelineError, read_csv, rng


def cohen_kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    if len(a) == 0:
        return float("nan")
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in cats)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def krippendorff_alpha_nominal(units) -> float:
    """units: list of lists of labels per item (None/'' = missing). Items with <2 labels are skipped."""
    vals = [[v for v in u if v not in (None, "")] for u in units]
    vals = [u for u in vals if len(u) >= 2]
    if not vals:
        return float("nan")
    cats = sorted({v for u in vals for v in u})
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))  # coincidence matrix
    for u in vals:
        m = len(u)
        for i, x in enumerate(u):
            for j, y in enumerate(u):
                if i != j:
                    o[idx[x], idx[y]] += 1.0 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    do = o.sum() - np.trace(o)
    de = (n * n - (n_c ** 2).sum()) / (n - 1)
    if de == 0:
        return 1.0
    return 1.0 - do / de


def _boot_ci(stat_fn, n, seed, salt, reps, alpha=0.05):
    g = rng(seed, salt)
    stats = []
    for _ in range(reps):
        ix = g.integers(0, n, n)
        v = stat_fn(ix)
        if not np.isnan(v):
            stats.append(v)
    if not stats:
        return float("nan"), float("nan")
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def load_labels(path: Path, labeler: str) -> pd.DataFrame:
    df = read_csv(path)
    for c in ("item_id", "label"):
        if c not in df.columns:
            raise PipelineError(f"{path} must have columns item_id and label.")
    df["norm"] = df["label"].map(normalize_label)
    bad = df[(df["label"].str.strip() != "") & (df["norm"] == "")]
    if len(bad):
        raise PipelineError(f"{path}: unrecognised labels {sorted(bad['label'].unique())[:10]}. "
                            f"Allowed: {ALL_LABELS}")
    blank = df[df["norm"] == ""]
    if len(blank):
        raise PipelineError(f"{path}: {len(blank)} items have no label yet (e.g. {blank['item_id'].iloc[0]}).")
    return df[["item_id", "norm"]].rename(columns={"norm": labeler})


def agreement_report(l1: pd.DataFrame, l2: pd.DataFrame, cfg, stage: str, adjudicated=None):
    seed, reps = cfg["seed"], cfg["metrics"]["bootstrap_reps"]
    m = l1.merge(l2, on="item_id", how="inner")
    if len(m) != len(l1) or len(m) != len(l2):
        raise PipelineError(f"{stage}: the two labelers' sheets do not cover the same items.")
    a, b = m.iloc[:, 1].to_numpy(), m.iloc[:, 2].to_numpy()
    n = len(m)
    rows = []
    k = cohen_kappa(a, b)
    lo, hi = _boot_ci(lambda ix: cohen_kappa(a[ix], b[ix]), n, seed, f"kappa:{stage}", reps)
    rows.append({"scope": "overall (11 labels)", "n_items": n, "raw_agreement": float(np.mean(a == b)),
                 "cohen_kappa": k, "kappa_ci_low": lo, "kappa_ci_high": hi})
    ab, bb = np.isin(a, SCAM_TYPES), np.isin(b, SCAM_TYPES)
    kb = cohen_kappa(ab, bb)
    lo, hi = _boot_ci(lambda ix: cohen_kappa(ab[ix], bb[ix]), n, seed, f"kappa_bin:{stage}", reps)
    rows.append({"scope": "scam vs not scam", "n_items": n, "raw_agreement": float(np.mean(ab == bb)),
                 "cohen_kappa": kb, "kappa_ci_low": lo, "kappa_ci_high": hi})
    for t in SCAM_TYPES:
        at, bt = a == t, b == t
        n_pos = int((at | bt).sum())
        kt = cohen_kappa(at, bt) if n_pos else float("nan")
        lo, hi = _boot_ci(lambda ix: cohen_kappa(at[ix], bt[ix]), n, seed, f"kappa:{stage}:{t}", reps) \
            if n_pos else (float("nan"), float("nan"))
        rows.append({"scope": f"type: {t}", "n_items": n_pos, "raw_agreement": float(np.mean(at == bt)),
                     "cohen_kappa": kt, "kappa_ci_low": lo, "kappa_ci_high": hi})
    units = [[x, y] for x, y in zip(a, b)]
    alpha2 = krippendorff_alpha_nominal(units)
    summary = {"stage": stage, "n_items": n, "kappa_overall": k, "alpha_two_labelers": alpha2}
    if adjudicated is not None:
        adj = dict(zip(adjudicated["item_id"], adjudicated["adjudicated"]))
        units3 = [[x, y, adj.get(i, "")] for i, x, y in zip(m["item_id"], a, b)]
        summary["alpha_with_adjudicator"] = krippendorff_alpha_nominal(units3)
    disagreements = m[a != b].copy()
    disagreements.columns = ["item_id", "label_L1", "label_L2"]
    return pd.DataFrame(rows), summary, disagreements


def build_gold(l1, l2, adjudication: pd.DataFrame | None):
    m = l1.merge(l2, on="item_id", how="inner")
    m.columns = ["item_id", "label_L1", "label_L2"]
    m["gold"] = np.where(m["label_L1"] == m["label_L2"], m["label_L1"], "")
    need = m[m["gold"] == ""]
    if len(need):
        if adjudication is None:
            raise PipelineError(f"{len(need)} disagreements have no adjudicated label. "
                                f"Fill labels/adjudication_test.csv (see README) and rerun.")
        adj = dict(zip(adjudication["item_id"], adjudication["adjudicated"]))
        m.loc[m["gold"] == "", "gold"] = m.loc[m["gold"] == "", "item_id"].map(lambda i: adj.get(i, ""))
        missing = m[m["gold"] == ""]
        if len(missing):
            raise PipelineError(f"{len(missing)} disagreements still lack an adjudicated label "
                                f"(e.g. {missing['item_id'].iloc[0]}).")
    m["n_labelers"] = 2
    m["resolved_by"] = np.where(m["label_L1"] == m["label_L2"], "agreement", "adjudication")
    return m


def load_adjudication(path: Path):
    if not path.exists():
        return None
    df = read_csv(path)
    if "adjudicated" not in df.columns:
        raise PipelineError(f"{path} needs an 'adjudicated' column.")
    df["adjudicated"] = df["adjudicated"].map(normalize_label)
    filled = df[df["adjudicated"] != ""]
    return filled[["item_id", "adjudicated"]]
