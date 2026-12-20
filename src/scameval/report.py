"""Write results tables (CSV) and a readable Markdown report."""
from pathlib import Path

import numpy as np
import pandas as pd

from .taxonomy import DISPLAY, SCAM_TYPES


def _f(v, pct=True):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    return f"{100 * v:.1f}%" if pct else f"{v:.3f}"


def _vci(long, s, k, pct=True):
    r = long[(long["setup"] == s) & (long["metric"] == k)]
    if r.empty or pd.isna(r["value"].iloc[0]):
        return "–"
    v, lo, hi = r["value"].iloc[0], r["ci_low"].iloc[0], r["ci_high"].iloc[0]
    return f"{_f(v, pct)} [{_f(lo, pct)}, {_f(hi, pct)}]"


def _md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def write(results_dir: Path, long, misses, mcnemar, meta, setups_cfg, costs, agreement, notes):
    t = results_dir / "tables"
    t.mkdir(parents=True, exist_ok=True)
    long.to_csv(t / "metrics_long.csv", index=False)
    misses.to_csv(t / "misses_by_scam_type.csv", index=False)
    mcnemar.to_csv(t / "pairwise_mcnemar.csv", index=False)
    setups = list(meta["typed_setups"])
    desc = {s["name"]: s.get("description", "") for s in setups_cfg}

    summary = pd.DataFrame([{
        "Setup": s, "Scam precision": _vci(long, s, "bin_precision"), "Scam recall": _vci(long, s, "bin_recall"),
        "Scam F1": _vci(long, s, "bin_f1"), "False alarms on spam": _vci(long, s, "fpr_spam_not_scam"),
        "False alarms on benign": _vci(long, s, "fpr_benign"),
        "Type macro-F1": _vci(long, s, "macro_f1") if meta["typed_setups"][s] else "n/a (no types)",
        "Unparsed": meta["unparsed"][s], "Cost (USD)": f"{costs.get(s, 0.0):.2f}"} for s in setups])
    summary.to_csv(t / "summary.csv", index=False)

    mt = []
    for ty in SCAM_TYPES:
        row = {"Scam type": DISPLAY[ty], "n": int(misses.loc[misses["scam_type"] == ty, "n_items"].iloc[0])}
        for s in setups:
            r = misses[(misses["scam_type"] == ty) & (misses["setup"] == s)].iloc[0]
            row[s] = "–" if r["n_items"] == 0 else \
                f"{r['missed']} ({_f(r['miss_rate'])} [{_f(r['ci_low'])}, {_f(r['ci_high'])}])"
        mt.append(row)
    miss_table = pd.DataFrame(mt)
    miss_table.to_csv(t / "misses_by_scam_type_wide.csv", index=False)

    typed_tables = []
    for s in setups:
        if not meta["typed_setups"][s]:
            continue
        tt = pd.DataFrame([{"Scam type": DISPLAY[ty], "Precision": _vci(long, s, f"prec_{ty}"),
                            "Recall": _vci(long, s, f"rec_{ty}"), "F1": _vci(long, s, f"f1_{ty}", pct=False)}
                           for ty in SCAM_TYPES])
        tt.to_csv(t / f"per_type_{s}.csv", index=False)
        typed_tables.append((s, tt))

    L = ["# Results: scam detection by scam type", ""]
    L += [f"Test set: **{meta['n_items_evaluated']} items** with gold labels from two independent human labelers "
          f"(disagreements adjudicated); {meta['n_uncertain_excluded']} items labeled *uncertain* are excluded.",
          f"95% confidence intervals: Wilson score intervals for rates (precision, recall, miss and false-alarm rates); "
          f"paired bootstrap for F1 scores ({meta['bootstrap_reps']} resamples, seed {meta['seed']}).", ""]
    for n_ in notes:
        L.append(f"> {n_}")
    L += ["", "## Setups compared", ""]
    L += [f"- **{s}**: {desc.get(s, '')}" for s in setups]
    L += ["", "## Overall detection (scam vs not scam)", "", _md(summary), ""]
    L += ["## Misses by scam type", "",
          "Each cell: number of scams of that type the setup did **not** flag, then miss rate [95% CI]. Lower is better.",
          "", _md(miss_table), ""]
    for s, tt in typed_tables:
        L += [f"## Per-type precision and recall: {s}", "",
              "A scam counts as correct for a type only if the setup flags it *and* names that type.", "", _md(tt), ""]
    if len(mcnemar):
        mm = mcnemar.copy()
        mm["p_value"] = mm["p_value"].map(lambda v: f"{v:.4f}")
        mm["p_holm"] = mm["p_holm"].map(lambda v: f"{v:.4f}")
        L += ["## Pairwise comparison (exact McNemar test on scam vs not scam, Holm-corrected)", "", _md(mm), ""]
    if agreement is not None:
        L += ["## Agreement between the two human labelers (test set)", "", _md(agreement.assign(
            raw_agreement=agreement["raw_agreement"].map(lambda v: _f(v)),
            cohen_kappa=agreement["cohen_kappa"].map(lambda v: _f(v, False)),
            kappa_ci_low=agreement["kappa_ci_low"].map(lambda v: _f(v, False)),
            kappa_ci_high=agreement["kappa_ci_high"].map(lambda v: _f(v, False)))), ""]
    L += ["## Gold label counts", "", _md(pd.DataFrame(sorted(meta["gold_counts"].items()), columns=["label", "n"])), ""]
    (results_dir / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    return results_dir / "REPORT.md"
