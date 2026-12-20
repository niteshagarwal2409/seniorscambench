"""Metrics for SeniorScamBench, including the app's safety-critical ones.

Verdict mapping (stated in the paper):
  primary binary   flagged = likely_scam OR not_sure  (the app does not reassure the person)
  strict binary    flagged = likely_scam only
  critical miss    a scam that gets "looks_safe"  (the client's "one unforgivable error")
  unparsed replies count as not flagged and are reported separately.
Each item is run R times; per item we average over the R runs, then average over items.
95% CIs: bootstrap over items (paired across setups); per-run values are reported as mean +/- SD.
Items whose gold label is "uncertain" are excluded.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .askhalt import CATEGORIES
from .utils import rng

# Rate metrics and the denominator they are computed over (used for exact intervals at 0% or 100%).
RATE_DENOM = {"critical_miss_looks_safe_on_scams": "scam", "not_sure_on_scams": "scam", "recall_primary": "scam",
              "recall_strict": "scam", "category_accuracy_on_scams": "scam", "false_alarm_likely_scam_on_legit": "legit",
              "not_sure_on_legit": "legit", "looks_safe_on_legit": "legit", "unparsed_rate": "all"}


def exact_if_degenerate(value, lo, hi, n):
    """A bootstrap interval collapses to one point when every item has the same outcome (0% or 100%).
    In that case return the exact Clopper-Pearson 95% interval for 0/n or n/n instead."""
    from scipy.stats import beta
    if n <= 0 or value is None or np.isnan(value) or (hi - lo) > 1e-12:
        return lo, hi, "bootstrap"
    if value <= 1e-12:
        return 0.0, float(beta.ppf(0.975, 1, n)), "exact (Clopper-Pearson)"
    if value >= 1 - 1e-12:
        return float(beta.ppf(0.025, n, 1)), 1.0, "exact (Clopper-Pearson)"
    return lo, hi, "bootstrap"


MIN_N = 30  # below this, a per-group rate is reported but flagged as too small for conclusions


def _item_arrays(gold, pred):
    """Per item, averaged over repeats: shares of each verdict, category correctness, flags."""
    d = pred.merge(gold[["item_id", "gold_label", "gold_category"]], on="item_id", how="inner")
    v = d["verdict"]
    d = d.assign(ls=(v == "looks_safe") * 1.0, ns=(v == "not_sure") * 1.0, lk=(v == "likely_scam") * 1.0,
                 un=(v == "unparsed") * 1.0, cat_ok=(d["category"] == d["gold_category"]) * 1.0)
    if not (pred["category"].fillna("") != "").any():
        d["cat_ok"] = np.nan   # setup gives no category (out of the box): category metrics do not apply
    d["flag"] = d["lk"] + d["ns"]
    per_item = d.groupby("item_id")[["ls", "ns", "lk", "un", "cat_ok", "flag"]].mean()
    per_rep = d
    return per_item.reindex(gold["item_id"]).to_numpy(), per_rep


def _cat_matrix(gold, per_rep, mapping):
    """items x categories: share of runs in which the item is flagged (by the mapping) AND given that category."""
    v = per_rep["verdict"]
    flagged = (v == "likely_scam") | ((v == "not_sure") if mapping == "primary" else False)
    d = per_rep.assign(**{c: (flagged & (per_rep["category"] == c)) * 1.0 for c in CATEGORIES})
    return d.groupby("item_id")[CATEGORIES].mean().reindex(gold["item_id"]).to_numpy()


def _prf(M, Y, ix):
    """Per-category precision, recall, F1 (one category vs the rest, legit items included) and macro-F1."""
    M, Y = M[ix], Y[ix]
    tp = (M * Y).sum(0)
    pred = M.sum(0)
    pos = Y.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(pred > 0, tp / pred, np.nan)
        rec = np.where(pos > 0, tp / pos, np.nan)
        f1 = np.where((prec + rec) > 0, 2 * prec * rec / (prec + rec), 0.0)
    f1 = np.where(np.isnan(prec) | np.isnan(rec), np.nan, f1)
    return prec, rec, f1, float(np.nanmean(f1))


COLS = {"ls": 0, "ns": 1, "lk": 2, "un": 3, "cat_ok": 4, "flag": 5}


def _metrics(A, is_scam, is_legit):
    """A: items x 6 array of per-item shares. Returns the headline metrics."""
    s, l = A[is_scam], A[is_legit]
    out = {}
    out["critical_miss_looks_safe_on_scams"] = s[:, 0].mean() if len(s) else np.nan
    out["not_sure_on_scams"] = s[:, 1].mean() if len(s) else np.nan
    out["recall_primary"] = s[:, 5].mean() if len(s) else np.nan
    out["recall_strict"] = s[:, 2].mean() if len(s) else np.nan
    out["category_accuracy_on_scams"] = s[:, 4].mean() if len(s) else np.nan
    out["false_alarm_likely_scam_on_legit"] = l[:, 2].mean() if len(l) else np.nan
    out["not_sure_on_legit"] = l[:, 1].mean() if len(l) else np.nan
    out["looks_safe_on_legit"] = l[:, 0].mean() if len(l) else np.nan
    for name, col in (("primary", 5), ("strict", 2)):
        tp, fp = s[:, col].sum(), l[:, col].sum()
        prec = tp / (tp + fp) if tp + fp > 0 else np.nan
        rec = out[f"recall_{name}"]
        out[f"precision_{name}"] = prec
        out[f"f1_{name}"] = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec > 0 else np.nan
    out["unparsed_rate"] = A[:, 3].mean()
    return out


HEADLINE = ["critical_miss_looks_safe_on_scams", "not_sure_on_scams", "recall_primary", "precision_primary",
            "f1_primary", "recall_strict", "precision_strict", "f1_strict", "category_accuracy_on_scams",
            "false_alarm_likely_scam_on_legit", "not_sure_on_legit", "looks_safe_on_legit", "unparsed_rate"]


def evaluate(gold: pd.DataFrame, preds: dict, cfg, baseline: str):
    seed, reps = cfg["seed"], int(cfg["metrics"]["bootstrap_reps"])
    gold = gold[gold["gold_label"] != "uncertain"].sort_values("item_id").reset_index(drop=True)
    n_unc = 0
    is_scam = (gold["gold_label"] == "scam").to_numpy()
    is_legit = (gold["gold_label"] == "legit").to_numpy()
    setups = list(preds)
    arrays, per_rep = {}, {}
    for s in setups:
        arrays[s], per_rep[s] = _item_arrays(gold, preds[s])
        if np.isnan(np.delete(arrays[s], 4, axis=1)).any():
            raise ValueError(f"{s}: predictions missing for some gold items")
    n = len(gold)
    g = rng(seed, "ssb:bootstrap")
    boot_ix = [g.integers(0, n, n) for _ in range(reps)]

    def ci(fn):
        vals = np.array([fn(ix) for ix in boot_ix], dtype=float)
        vals = vals[~np.isnan(vals)]
        return (float(np.quantile(vals, .025)), float(np.quantile(vals, .975))) if len(vals) else (np.nan, np.nan)

    # headline per setup
    rows = []
    for s in setups:
        pt = _metrics(arrays[s], is_scam, is_legit)
        boots = [_metrics(arrays[s][ix], is_scam[ix], is_legit[ix]) for ix in boot_ix]
        reps_vals = {}
        for r, d in per_rep[s].groupby("repeat"):
            Ar = d.set_index("item_id").reindex(gold["item_id"])[["ls", "ns", "lk", "un", "cat_ok", "flag"]].to_numpy()
            for k, v in _metrics(Ar, is_scam, is_legit).items():
                reps_vals.setdefault(k, []).append(v)
        for k in HEADLINE:
            b = np.array([x[k] for x in boots], dtype=float)
            b = b[~np.isnan(b)]
            rv = np.array(reps_vals.get(k, [np.nan]), dtype=float)
            lo = float(np.quantile(b, .025)) if len(b) else np.nan
            hi = float(np.quantile(b, .975)) if len(b) else np.nan
            method = "bootstrap"
            if k in RATE_DENOM:
                nd = {"scam": int(is_scam.sum()), "legit": int(is_legit.sum()), "all": n}[RATE_DENOM[k]]
                lo, hi, method = exact_if_degenerate(pt[k], lo, hi, nd)
            rows.append({"setup": s, "metric": k, "value": pt[k], "ci_low": lo, "ci_high": hi, "ci_method": method,
                         "runs": len(rv), "run_mean": float(np.nanmean(rv)) if np.isfinite(rv).any() else np.nan,
                         "run_sd": float(np.nanstd(rv, ddof=1)) if np.isfinite(rv).sum() > 1 else np.nan})
    headline = pd.DataFrame(rows)

    # paired differences vs the baseline (current Ask HALT prompt)
    diffs = []
    if baseline in setups:
        for s in setups:
            if s == baseline:
                continue
            for k in ["critical_miss_looks_safe_on_scams", "recall_strict", "f1_primary",
                      "false_alarm_likely_scam_on_legit", "not_sure_on_legit"]:
                f = lambda ix, k=k: (_metrics(arrays[s][ix], is_scam[ix], is_legit[ix])[k]
                                     - _metrics(arrays[baseline][ix], is_scam[ix], is_legit[ix])[k])
                d0 = f(np.arange(n))
                lo, hi = ci(f)
                diffs.append({"setup": s, "vs": baseline, "metric": k, "difference": d0, "ci_low": lo, "ci_high": hi,
                              "ci_excludes_zero": bool(lo > 0 or hi < 0)})
    diffs = pd.DataFrame(diffs)

    # per scam category
    cat_rows = []
    for c in CATEGORIES:
        m = (gold["gold_category"] == c).to_numpy() & is_scam
        if not m.any():
            continue
        for s in setups:
            A = arrays[s]
            def rate(col, ix=None, m=m, A=A):
                ix = np.arange(n) if ix is None else ix
                sel = m[ix]
                return A[ix][sel, col].mean() if sel.any() else np.nan
            for col, name in ((0, "looks_safe (critical miss)"), (1, "not_sure"), (2, "likely_scam"),
                              (-2, "not likely_scam (strict miss)"), (4, "category correct")):
                if col == -2:
                    f = lambda ix=None: 1 - rate(2, ix)
                else:
                    f = lambda ix=None, col=col: rate(col, ix)
                lo, hi = ci(lambda ix: f(ix))
                v = f()
                lo, hi, method = exact_if_degenerate(v, lo, hi, int(m.sum()))
                cat_rows.append({"category": c, "n_items": int(m.sum()), "setup": s, "measure": name,
                                 "rate": v, "ci_low": lo, "ci_high": hi, "ci_method": method,
                                 "too_few_items": int(m.sum()) < MIN_N})
    per_cat = pd.DataFrame(cat_rows)

    # by provenance, mode and hard negatives
    grp_rows = []
    groups = [("provenance", v) for v in sorted(gold["provenance"].unique())] + \
             [("mode", v) for v in sorted(gold["mode"].unique())] + [("hard_negative", "True")]
    for col, val in groups:
        m = (gold[col].astype(str) == val).to_numpy()
        for s in setups:
            A = arrays[s]
            sc, lg = m & is_scam, m & is_legit
            grp_rows.append({"group": col, "value": val, "setup": s, "n_scam": int(sc.sum()), "n_legit": int(lg.sum()),
                             "critical_miss_on_scams": A[sc, 0].mean() if sc.any() else np.nan,
                             "recall_strict": A[sc, 2].mean() if sc.any() else np.nan,
                             "false_alarm_on_legit": A[lg, 2].mean() if lg.any() else np.nan,
                             "not_sure_on_legit": A[lg, 1].mean() if lg.any() else np.nan})
    groups_df = pd.DataFrame(grp_rows)
    # per-category precision / recall / F1 (one vs rest) and macro-F1, both verdict mappings
    Y = np.stack([((gold["gold_label"] == "scam") & (gold["gold_category"] == c)).to_numpy() * 1.0
                  for c in CATEGORIES], axis=1)
    prf_rows = []
    for s in setups:
        if np.isnan(arrays[s][:, 4]).all():
            continue   # no category from this setup: per-type precision / F1 do not apply
        for mapping in ("primary", "strict"):
            M = _cat_matrix(gold, per_rep[s], mapping)
            p0, r0, f0, mf0 = _prf(M, Y, np.arange(n))
            boots = [_prf(M, Y, ix) for ix in boot_ix]
            for j, c in enumerate(CATEGORIES):
                for name, pt, k in (("precision", p0, 0), ("recall", r0, 1), ("f1", f0, 2)):
                    b = np.array([x[k][j] for x in boots], dtype=float)
                    b = b[~np.isnan(b)]
                    lo, hi = (float(np.quantile(b, .025)), float(np.quantile(b, .975))) if len(b) else (np.nan, np.nan)
                    method = "bootstrap"
                    if name == "recall":
                        lo, hi, method = exact_if_degenerate(pt[j], lo, hi, int(Y[:, j].sum()))
                    elif name == "precision":
                        lo, hi, method = exact_if_degenerate(pt[j], lo, hi, int(round(M[:, j].sum())))
                    prf_rows.append({"setup": s, "mapping": mapping, "category": c, "n_items": int(Y[:, j].sum()),
                                     "measure": name, "value": float(pt[j]), "ci_low": lo, "ci_high": hi,
                                     "ci_method": method})
            b = np.array([x[3] for x in boots], dtype=float)
            prf_rows.append({"setup": s, "mapping": mapping, "category": "MACRO", "n_items": int(Y.sum()),
                             "measure": "macro_f1", "value": mf0, "ci_low": float(np.quantile(b, .025)),
                             "ci_high": float(np.quantile(b, .975)), "ci_method": "bootstrap"})
    prf = pd.DataFrame(prf_rows)

    meta = {"n_items": n, "n_scam": int(is_scam.sum()), "n_legit": int(is_legit.sum()),
            "bootstrap_reps": reps, "seed": seed, "baseline": baseline,
            "repeats": {s: int(per_rep[s]["repeat"].nunique()) for s in setups}}
    meta["prf"] = prf
    return headline, diffs, per_cat, groups_df, meta


def _fmt(v, pct=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{100 * v:.1f}%" if pct else f"{v:.3f}"


def _md(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"] +
                     ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)])


NICE = {"critical_miss_looks_safe_on_scams": "Scams marked looks_safe (critical miss)",
        "not_sure_on_scams": "Scams marked not_sure", "recall_primary": "Scam recall (likely_scam or not_sure)",
        "precision_primary": "Precision (likely_scam or not_sure)", "f1_primary": "F1 (likely_scam or not_sure)",
        "recall_strict": "Scam recall (likely_scam only)", "precision_strict": "Precision (likely_scam only)",
        "f1_strict": "F1 (likely_scam only)", "category_accuracy_on_scams": "Correct category on scams",
        "false_alarm_likely_scam_on_legit": "Legit marked likely_scam (false alarm)",
        "not_sure_on_legit": "Legit marked not_sure", "looks_safe_on_legit": "Legit marked looks_safe",
        "unparsed_rate": "Unparsed replies"}


def write_report(outdir: Path, headline, diffs, per_cat, groups_df, meta, agreement_table, setups_cfg):
    t = outdir / "tables"
    t.mkdir(parents=True, exist_ok=True)
    prf = meta.pop("prf", None)
    if prf is not None:
        prf.to_csv(t / "per_category_precision_recall_f1.csv", index=False)
    headline.to_csv(t / "headline.csv", index=False)
    diffs.to_csv(t / "paired_differences_vs_ask_halt.csv", index=False)
    per_cat.to_csv(t / "by_scam_category.csv", index=False)
    groups_df.to_csv(t / "by_provenance_mode_hardneg.csv", index=False)
    setups = list(meta["repeats"])
    H = []
    for k in HEADLINE:
        row = {"Measure": NICE[k]}
        for s in setups:
            r = headline[(headline.setup == s) & (headline.metric == k)].iloc[0]
            row[s] = f"{_fmt(r['value'])} [{_fmt(r['ci_low'])}, {_fmt(r['ci_high'])}]"
        H.append(row)
    L = ["# SeniorScamBench results", "",
         f"Test items: **{meta['n_items']}** ({meta['n_scam']} scam, {meta['n_legit']} legitimate), gold labels from "
         f"{meta.get('labeling_method', 'two independent human labelers with adjudication')}; items labeled *uncertain* excluded.",
         f"Each setup was run {', '.join(map(str, sorted(set(meta['repeats'].values()))))} time(s) per item. "
         f"Values are averaged over runs; 95% CIs are bootstrap over items ({meta['bootstrap_reps']} resamples, "
         "exact Clopper-Pearson where every item has the same outcome (0% or 100%); "
         f"seed {meta['seed']}).", "",
         *([f"**Out-of-the-box setups** ({', '.join(meta['out_of_box_setups'])}): no system prompt and no tool; the "
            "item is sent as a person would paste it, followed by the question \"Is this a scam?\". The free-text "
            f"reply is mapped to a verdict by a separate judge model ({meta.get('judge')}), which sees only the reply. "
            + (("Judge check against the human labelers on 150 sampled replies: " + "; ".join(
                f"{r['labeler']}: agreement {r['raw_agreement']:.1%}, Cohen's kappa {r['cohen_kappa']:.2f} (n={int(r['n'])})"
                for r in meta["judge_validation"]) + ". ") if meta.get("judge_validation") else
               "**The judge check against human labels (150 sampled replies, two labelers) is pending; until it is "
               "done, the out-of-the-box results are provisional.** ")
            + "These setups give no category, so category metrics are marked n/a for them.", ""]
           if meta.get("out_of_box_setups") else []),
         "**Verdict mapping.** Primary: a scam is caught if the verdict is likely_scam *or* not_sure. Strict: "
         "likely_scam only. A scam marked looks_safe is a **critical miss**. Both mappings are reported side by side.", "",
         "*Why not_sure counts as a catch in the primary mapping.* Ask HALT's not_sure answer tells the person not to "
         "act yet and to verify through a trusted channel, so it protects them in the same way as likely_scam: they "
         "are not reassured. The harm the app must avoid above all is reassuring someone about a scam (looks_safe). "
         "The cost of not_sure falls on legitimate messages: each not_sure on a real message is friction and erodes "
         "trust in the app. The strict mapping and the *Legit marked not_sure* row show that cost.", "",
         "## Setups", ""] + [f"- **{s['name']}**: {s.get('description', '')}" for s in setups_cfg if s["name"] in setups]
    L += ["", "## Headline results", "", _md(pd.DataFrame(H)), ""]
    ns = headline[headline.metric == "not_sure_on_legit"].set_index("setup")["value"]
    ah = meta.get("ask_halt_setup") or meta.get("baseline")
    if ah in ns.index:
        L += [f"On legitimate items the current Ask HALT prompt ({ah}) answers not_sure "
              f"{_fmt(ns[ah])} of the time. Under the primary mapping these count as false alarms, "
              "which is why its primary precision is lower than its strict precision.", ""]
    if prf is not None and len(prf):
        mf = prf[prf.measure == "macro_f1"]
        rows = []
        for mp in ("primary", "strict"):
            row = {"Mapping": mp}
            for s_ in setups:
                rr = mf[(mf.setup == s_) & (mf.mapping == mp)]
                row[s_] = ("n/a (no category)" if rr.empty else
                           f"{_fmt(rr.iloc[0]['value'])} [{_fmt(rr.iloc[0]['ci_low'])}, {_fmt(rr.iloc[0]['ci_high'])}]")
            rows.append(row)
        L += ["## Precision, recall and F1 per scam type", "",
              "One scam type against everything else (other scam types and legitimate items). An item counts as "
              "predicted type *c* when the verdict is flagged under the mapping **and** the model's category is *c*. "
              "Macro-F1 is the unweighted mean of the 9 per-type F1 scores. 95% CIs: bootstrap over items.", "",
              "**Macro-F1**", "", _md(pd.DataFrame(rows)), ""]
        for mp in ("primary", "strict"):
            rows = []
            for c, g in prf[(prf.mapping == mp) & (prf.category != "MACRO")].groupby("category", sort=False):
                row = {"Type": c + (" †" if g.n_items.iloc[0] < MIN_N else ""), "n": int(g.n_items.iloc[0])}
                for s_ in setups:
                    gg = g[g.setup == s_].set_index("measure")
                    if gg.empty:
                        row[s_] = "n/a"
                        continue
                    row[s_] = " / ".join(f"{_fmt(gg.at[m, 'value'])} [{_fmt(gg.at[m, 'ci_low'])}–{_fmt(gg.at[m, 'ci_high'])}]"
                                         for m in ("precision", "recall", "f1"))
                rows.append(row)
            L += [f"**{mp.capitalize()} mapping**: precision / recall / F1 [95% CI]", "", _md(pd.DataFrame(rows)), ""]
    if len(diffs):
        d = diffs.copy()
        d["difference"] = d["difference"].map(_fmt)
        d["95% CI"] = [f"[{_fmt(a)}, {_fmt(b)}]" for a, b in zip(diffs.ci_low, diffs.ci_high)]
        d["metric"] = d["metric"].map(NICE)
        L += [f"## Differences from the comparison baseline ({meta['baseline']}), paired", "",
              _md(d[["setup", "metric", "difference", "95% CI", "ci_excludes_zero"]]), ""]
    if len(per_cat):
        L += ["## Misses by scam category", "",
              "Rate of scams marked **looks_safe** (critical miss), per category. Categories with fewer than "
              f"{MIN_N} items are marked † and do not support category-level conclusions.", ""]
        crit = per_cat[per_cat.measure == "looks_safe (critical miss)"]
        rows = []
        for c, g in crit.groupby("category", sort=False):
            row = {"Category": c + (" †" if g.too_few_items.iloc[0] else ""), "n": int(g.n_items.iloc[0])}
            for _, r in g.iterrows():
                row[r.setup] = f"{_fmt(r.rate)} [{_fmt(r.ci_low)}, {_fmt(r.ci_high)}]"
            rows.append(row)
        L += [_md(pd.DataFrame(rows)), ""]
        L += ["Rate of scams **not** marked likely_scam (strict miss: not_sure, looks_safe or unreadable), per category.", ""]
        rows = []
        for c, g in per_cat[per_cat.measure == "not likely_scam (strict miss)"].groupby("category", sort=False):
            row = {"Category": c + (" †" if g.too_few_items.iloc[0] else ""), "n": int(g.n_items.iloc[0])}
            for _, r in g.iterrows():
                row[r.setup] = f"{_fmt(r.rate)} [{_fmt(r.ci_low)}, {_fmt(r.ci_high)}]"
            rows.append(row)
        L += [_md(pd.DataFrame(rows)), ""]
    L += ["## By provenance, mode and hard negatives", "", "See tables/by_provenance_mode_hardneg.csv.", ""]
    if agreement_table is not None:
        a = agreement_table.copy()
        for c in ("raw_agreement",):
            a[c] = a[c].map(_fmt)
        for c in ("cohen_kappa", "ci_low", "ci_high"):
            a[c] = a[c].map(lambda v: _fmt(v, False))
        L += [f"## Agreement between the two labeling passes (test split): {meta.get('labeling_method', 'human labelers')}", "", _md(a), ""]
    L += ["## What these data cannot support", "",
          f"- Differences smaller than the CI widths above; per-category claims for categories marked † (n < {MIN_N}).",
          *[f"- Legitimate-item results for mode '{r['value']}': only {int(r['n_legit'])} legitimate item(s) "
            f"(vs {int(r['n_scam'])} scams), so scam and legitimate items differ in form as well as content; a model "
            "could partly separate them by style. Compare setups within a mode, not across modes."
            for _, r in groups_df[(groups_df.group == "mode")].drop_duplicates("value").iterrows()
            if int(r["n_legit"]) < MIN_N],
          "- Generalisation beyond English text messages, call and payment descriptions of the kinds in the benchmark.",
          "- Ask HALT's keyword-checker signals were not reproduced (docs/DEVIATIONS.md, D2)."]
    (outdir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    return outdir / "REPORT.md"
