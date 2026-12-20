"""Metrics with paired, seeded bootstrap confidence intervals.

Items whose gold label is 'uncertain' are excluded from all headline metrics (counted separately).
A scam item is MISSED when the setup does not flag it as a scam at all; a flagged scam with the
wrong type is a type error, reported separately for setups that output a type.
"""
from math import comb

import numpy as np
import pandas as pd

from .taxonomy import SCAM_TYPES, UNCERTAIN
from .utils import rng

Z = 1.959963984540054


def wilson(k, n):
    """95% Wilson score interval for a proportion k/n (sensible even at 0% or 100%)."""
    if n == 0:
        return np.nan, np.nan
    ph = k / n
    den = 1 + Z * Z / n
    c = (ph + Z * Z / (2 * n)) / den
    h = Z * np.sqrt(ph * (1 - ph) / n + Z * Z / (4 * n * n)) / den
    return float(max(0.0, c - h)), float(min(1.0, c + h))


def compute(gold_df: pd.DataFrame, preds: dict, cfg):
    """gold_df: item_id, gold. preds: setup -> DataFrame(item_id, pred_label, pred_is_scam, cost_usd)."""
    seed, reps = cfg["seed"], cfg["metrics"]["bootstrap_reps"]
    g = gold_df[gold_df["gold"] != UNCERTAIN].sort_values("item_id").reset_index(drop=True)
    n_uncertain = int((gold_df["gold"] == UNCERTAIN).sum())
    ids = g["item_id"].to_numpy()
    gold = g["gold"].to_numpy()
    n = len(g)
    setups = list(preds)
    P_lab, P_scam, typed = {}, {}, {}
    for s in setups:
        d = g[["item_id"]].merge(preds[s], on="item_id", how="left")
        if d["pred_label"].isna().any():
            missing = d.loc[d["pred_label"].isna(), "item_id"].iloc[0]
            raise ValueError(f"Setup {s} has no prediction for item {missing}")
        P_lab[s] = d["pred_label"].astype(str).to_numpy()
        P_scam[s] = (d["pred_is_scam"].astype(str) == "1").to_numpy()
        typed[s] = bool(np.isin(P_lab[s], SCAM_TYPES).any())

    def stats(ix):
        """All metrics for a resample (index array) -> dict of setup -> dict."""
        gd = gold[ix]
        gs = np.isin(gd, SCAM_TYPES)
        out = {}
        for s in setups:
            pl, ps = P_lab[s][ix], P_scam[s][ix]
            tp = np.sum(gs & ps); fp = np.sum(~gs & ps); fn = np.sum(gs & ~ps)
            prec = tp / (tp + fp) if tp + fp else np.nan
            rec = tp / (tp + fn) if tp + fn else np.nan
            f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and prec + rec) else np.nan
            r = {"bin_precision": prec, "bin_recall": rec, "bin_f1": f1}
            for neg in ("spam_not_scam", "benign"):
                m = gd == neg
                r[f"fpr_{neg}"] = np.mean(ps[m]) if m.any() else np.nan
            f1s = []
            for t in SCAM_TYPES:
                m = gd == t
                r[f"miss_{t}"] = np.mean(~ps[m]) if m.any() else np.nan
                if typed[s]:
                    tp_t = np.sum(m & (pl == t)); pp = np.sum(pl == t)
                    p_t = tp_t / pp if pp else np.nan
                    r_t = tp_t / m.sum() if m.any() else np.nan
                    f_t = 2 * p_t * r_t / (p_t + r_t) if (p_t == p_t and r_t == r_t and p_t + r_t) else (0.0 if m.any() else np.nan)
                    r[f"prec_{t}"], r[f"rec_{t}"], r[f"f1_{t}"] = p_t, r_t, f_t
                    if m.any():
                        f1s.append(f_t)
            r["macro_f1"] = float(np.mean(f1s)) if typed[s] and f1s else np.nan
            out[s] = r
        return out

    point = stats(np.arange(n))

    # (successes, trials) for every metric that is a proportion -> Wilson intervals
    props = {}
    g_scam_all = np.isin(gold, SCAM_TYPES)
    for s in setups:
        pl, ps = P_lab[s], P_scam[s]
        tp = int(np.sum(g_scam_all & ps)); fp = int(np.sum(~g_scam_all & ps)); fn = int(np.sum(g_scam_all & ~ps))
        props[(s, "bin_precision")] = (tp, tp + fp)
        props[(s, "bin_recall")] = (tp, tp + fn)
        for neg in ("spam_not_scam", "benign"):
            m = gold == neg
            props[(s, f"fpr_{neg}")] = (int(np.sum(ps[m])), int(m.sum()))
        for t in SCAM_TYPES:
            m = gold == t
            props[(s, f"miss_{t}")] = (int(np.sum(~ps[m])), int(m.sum()))
            if typed[s]:
                props[(s, f"prec_{t}")] = (int(np.sum(m & (pl == t))), int(np.sum(pl == t)))
                props[(s, f"rec_{t}")] = (int(np.sum(m & (pl == t))), int(m.sum()))
    g_rng = rng(seed, "bootstrap:metrics")
    boots = {s: {k: [] for k in point[s]} for s in setups}
    for _ in range(reps):
        ix = g_rng.integers(0, n, n)
        b = stats(ix)
        for s in setups:
            for k, v in b[s].items():
                boots[s][k].append(v)

    def ci(s, k):
        if (s, k) in props:
            return wilson(*props[(s, k)])
        arr = np.array(boots[s][k], dtype=float)
        arr = arr[~np.isnan(arr)]
        if len(arr) == 0:
            return np.nan, np.nan
        return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))

    rows = []
    for s in setups:
        for k, v in point[s].items():
            lo, hi = ci(s, k)
            rows.append({"setup": s, "metric": k, "value": v, "ci_low": lo, "ci_high": hi})
    long = pd.DataFrame(rows)

    # misses by scam type (counts)
    miss_rows = []
    for t in SCAM_TYPES:
        m = gold == t
        for s in setups:
            missed = int(np.sum(m & ~P_scam[s]))
            wrong_type = int(np.sum(m & P_scam[s] & (P_lab[s] != t))) if typed[s] else None
            lo, hi = ci(s, f"miss_{t}")
            miss_rows.append({"scam_type": t, "setup": s, "n_items": int(m.sum()), "missed": missed,
                              "miss_rate": missed / m.sum() if m.any() else np.nan, "ci_low": lo, "ci_high": hi,
                              "flagged_wrong_type": wrong_type})
    misses = pd.DataFrame(miss_rows)

    # paired McNemar (exact) on binary correctness, Holm-corrected
    mc = []
    g_scam = np.isin(gold, SCAM_TYPES)
    for i, a in enumerate(setups):
        for b in setups[i + 1:]:
            ca, cb = P_scam[a] == g_scam, P_scam[b] == g_scam
            n01, n10 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
            k, nn = min(n01, n10), n01 + n10
            pval = min(1.0, 2 * sum(comb(nn, j) for j in range(k + 1)) / 2 ** nn) if nn else 1.0
            mc.append({"setup_a": a, "setup_b": b, "a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": pval})
    mc = pd.DataFrame(mc)
    if len(mc):
        order = np.argsort(mc["p_value"].to_numpy())
        adj, running = np.empty(len(mc)), 0.0
        for rank, idx in enumerate(order):
            running = max(running, min(1.0, (len(mc) - rank) * mc["p_value"].iloc[idx]))
            adj[idx] = running
        mc["p_holm"] = adj

    meta = {"n_items_evaluated": n, "n_uncertain_excluded": n_uncertain,
            "gold_counts": pd.Series(gold).value_counts().to_dict(), "typed_setups": typed,
            "unparsed": {s: int(np.sum(P_lab[s] == "unparsed")) for s in setups},
            "bootstrap_reps": reps, "seed": seed}
    return long, misses, mc, meta
