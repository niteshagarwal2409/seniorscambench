"""Command line: python -m scameval <step> [--config config.yaml]

Steps, in order:  prepare -> sample -> agreement --stage pilot -> agreement --stage test
                  -> gold -> run -> evaluate        (or `all` to run every step that is ready)
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import pandas as pd

from . import agreement as agr
from . import data, metrics, models, report, sample
from . import ssb_pipeline as S
from .prompts import PLACEHOLDER
from .taxonomy import ALL_LABELS
from .utils import PipelineError, load_config, p, read_csv, set_seeds, sha, write_json


# ------------------------------------------------------------------ steps
def step_prepare(cfg):
    corpus = data.build_corpus(cfg)
    out = p(cfg, "work") / "corpus.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_csv(out, index=False)
    counts = corpus.groupby(["source", "orig_coarse"]).size().rename("n").reset_index()
    counts.to_csv(p(cfg, "work") / "corpus_counts.csv", index=False)
    print(f"prepare: {len(corpus)} unique items from {corpus['source'].nunique()} sources -> {out}")
    print(counts.to_string(index=False))


def step_sample(cfg):
    corpus = read_csv(p(cfg, "work") / "corpus.csv")
    pilot, test = sample.make_samples(corpus, cfg)
    w = p(cfg, "work")
    pilot.to_csv(w / "pilot_items.csv", index=False)
    test.to_csv(w / "test_items.csv", index=False)
    lab = p(cfg, "labels")
    files = sample.write_sheets(pilot, "pilot", lab, cfg["seed"], cfg["labelers"]) + \
        sample.write_sheets(test, "test", lab, cfg["seed"], cfg["labelers"])
    print(f"sample: pilot {len(pilot)} items, test {len(test)} items (disjoint).")
    print("Blind labeling sheets (original labels hidden, different order per labeler):")
    for f in files:
        print("  ", f)
    print(f"Allowed labels: {', '.join(ALL_LABELS)}  (definitions: labeling/CODEBOOK.md)")


def _two_labelers(cfg, stage):
    labs = cfg["labelers"]
    if len(labs) < 2:
        raise PipelineError("config.yaml must list at least two labelers.")
    lab = p(cfg, "labels")
    return agr.load_labels(lab / f"{stage}_{labs[0]}.csv", labs[0]), agr.load_labels(lab / f"{stage}_{labs[1]}.csv", labs[1])


def step_agreement(cfg, stage):
    l1, l2 = _two_labelers(cfg, stage)
    adj_path = p(cfg, "labels") / f"adjudication_{stage}.csv"
    adjud = agr.load_adjudication(adj_path)
    table, summary, dis = agr.agreement_report(l1, l2, cfg, stage, adjud)
    res = p(cfg, "results")
    res.mkdir(parents=True, exist_ok=True)
    table.to_csv(res / f"agreement_{stage}.csv", index=False)
    write_json(res / f"agreement_{stage}.json", summary)
    if not adj_path.exists() and len(dis):
        items = read_csv(p(cfg, "work") / f"{stage}_items.csv")[["item_id", "text"]]
        t = dis.merge(items, on="item_id")[["item_id", "text", "label_L1", "label_L2"]]
        t["adjudicated"] = ""
        t["notes"] = ""
        t.to_csv(adj_path, index=False)
        print(f"Wrote {len(t)} disagreements for the adjudicator: {adj_path}")
    k = summary["kappa_overall"]
    print(f"agreement ({stage}): n={summary['n_items']}  Cohen's kappa={k:.3f}  "
          f"Krippendorff's alpha={summary['alpha_two_labelers']:.3f}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    gate = cfg["sampling"]["kappa_gate"]
    if stage == "pilot":
        if k < gate:
            raise PipelineError(f"Pilot kappa {k:.3f} is below the {gate} gate. Revise the codebook with both "
                                f"labelers, relabel a fresh pilot, then start the test set.")
        print(f"Pilot gate passed (kappa >= {gate}). Labelers can start the test set.")


def step_gold(cfg):
    l1, l2 = _two_labelers(cfg, "test")
    adjud = agr.load_adjudication(p(cfg, "labels") / "adjudication_test.csv")
    gold = agr.build_gold(l1, l2, adjud)
    items = read_csv(p(cfg, "work") / "test_items.csv")
    gold = items.merge(gold, on="item_id", how="inner")
    if len(gold) != len(items):
        raise PipelineError("Gold labels do not cover every test item.")
    gold.to_csv(p(cfg, "work") / "gold_test.csv", index=False)
    print(f"gold: {len(gold)} items, {int((gold['resolved_by'] == 'adjudication').sum())} resolved by adjudication.")
    print(gold["gold"].value_counts().to_string())


def _check_final(cfg, gold):
    allowed = set(cfg["allowed_sources"])
    bad = set(gold["source"]) - allowed
    if bad:
        raise PipelineError(f"Test items from sources not allowed: {bad}")
    if (gold["n_labelers"].astype(int) < 2).any():
        raise PipelineError("Every gold label must come from at least two independent labelers.")
    names = [s["name"] for s in cfg["setups"] if s.get("enabled", True)]
    if len(names) < 3:
        raise PipelineError("At least three setups must be enabled for the comparison.")
    roles = {s.get("role") for s in cfg["setups"] if s.get("enabled", True)}
    if not {"ask_halt", "improved"} <= roles:
        raise PipelineError("Enable at least one setup with role: ask_halt and one with role: improved.")


def step_run(cfg, only=None):
    root = Path(cfg["_root"])
    gold = read_csv(p(cfg, "work") / "gold_test.csv")
    _check_final(cfg, gold)
    excluded = set(read_csv(p(cfg, "work") / "pilot_items.csv")["item_id"]) | set(gold["item_id"])
    corpus = read_csv(p(cfg, "work") / "corpus.csv")
    outdir = p(cfg, "results") / "predictions"
    outdir.mkdir(parents=True, exist_ok=True)
    budget = models.Budget(cfg["budget_usd"])
    log = p(cfg, "results") / "cost_log.jsonl"
    items = gold[["item_id", "text", "channel"]]
    for s in cfg["setups"]:
        if not s.get("enabled", True) or (only and s["name"] != only):
            continue
        print(f"run: {s['name']} ...", flush=True)
        if s["type"] == "llm":
            pred = models.run_llm(s, items, cfg, root, p(cfg, "cache") / s["name"], budget, log)
        elif s["type"] == "tfidf_lr":
            pred, n_train = models.run_tfidf_lr(s, items, corpus, excluded, cfg)
            print(f"   trained on {n_train} items outside the pilot and test samples")
        elif s["type"] == "file":
            pred = models.run_file(s, items, root, cfg)
        else:
            raise PipelineError(f"Unknown setup type {s['type']}")
        pred.to_csv(outdir / f"{s['name']}.csv", index=False)
        print(f"   {len(pred)} predictions, unparsed={int((pred['pred_label'] == 'unparsed').sum())}, "
              f"cost=${pred['cost_usd'].astype(float).sum():.2f}")
    print(f"run: new API spend this run ${budget.spent:.2f}")


def step_evaluate(cfg):
    gold = read_csv(p(cfg, "work") / "gold_test.csv")
    _check_final(cfg, gold)
    preds, costs, used = {}, {}, []
    for s in cfg["setups"]:
        if not s.get("enabled", True):
            continue
        f = p(cfg, "results") / "predictions" / f"{s['name']}.csv"
        preds[s["name"]] = read_csv(f)
        costs[s["name"]] = preds[s["name"]]["cost_usd"].astype(float).sum()
        used.append(s)
    long, misses, mc, meta = metrics.compute(gold[["item_id", "gold"]], preds, cfg)
    agreement_path = p(cfg, "results") / "agreement_test.csv"
    agreement = pd.read_csv(agreement_path) if agreement_path.exists() else None
    notes = []
    for s in used:
        if s["type"] == "tfidf_lr":
            notes.append(f"{s['name']} is binary (scam / not scam): it has miss rates but no per-type precision.")
    path = report.write(p(cfg, "results"), long, misses, mc, meta, used, costs, agreement, notes)
    write_manifest(cfg, used)
    print(f"evaluate: report written to {path}")


def write_manifest(cfg, used):
    import numpy, sklearn
    root = Path(cfg["_root"])
    files = {}
    for name, spec in cfg["sources"].items():
        f = root / spec["path"]
        if spec.get("enabled", True) and f.exists():
            files[name] = sha(f.read_bytes().hex(), 16) if f.stat().st_size < 50_000_000 else f"size={f.stat().st_size}"
    prompts = {s["name"]: sha((root / s["prompt"]).read_text(encoding="utf-8"), 12) for s in used if s.get("prompt")}
    write_json(p(cfg, "results") / "run_manifest.json", {
        "seed": cfg["seed"], "python": platform.python_version(), "pandas": pd.__version__,
        "numpy": numpy.__version__, "sklearn": sklearn.__version__, "data_file_hashes": files,
        "prompt_hashes": prompts, "setups": [{k: v for k, v in s.items()} for s in used]})


def step_ssb_import(cfg, xlsx, provenance):
    from . import ssb
    out = Path(cfg["_root"]) / "data/ssb/seniorscambench.csv"
    df = ssb.import_workbook(Path(xlsx), provenance, out)
    print(f"ssb-import: {len(df)} items in {out}")
    print(ssb.summary(ssb.load(out)).to_string())


def step_all(cfg):
    lab = p(cfg, "labels")
    step_prepare(cfg)
    if not (lab / f"test_{cfg['labelers'][0]}.csv").exists():
        step_sample(cfg)
        print("\nNext: the two labelers fill in the pilot sheets, then rerun `all`.")
        return
    step_agreement(cfg, "pilot")
    step_agreement(cfg, "test")
    step_gold(cfg)
    step_run(cfg)
    step_evaluate(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="scameval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "sample", "agreement", "gold", "run", "evaluate", "all", "ssb-import",
                                     "ssb-split", "check-keys", "pilot", "ssb-sheets", "ssb-agreement", "ssb-gold",
                                     "ssb-run", "ssb-evaluate", "add-public-legit",
                                     "judge-sheet", "judge-agreement"])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--stage", choices=["pilot", "test"], default="test")
    ap.add_argument("--split", choices=["dev", "test"], default="test", help="SeniorScamBench split")
    ap.add_argument("--setup", help="run only these setups (comma-separated; dev split only for ssb-run)")
    ap.add_argument("--repeats", type=int, help="ssb-run: repeats per item (overrides the config; tuning uses 1)")
    ap.add_argument("--xlsx", help="ssb-import: path to the SeniorScamBench workbook")
    ap.add_argument("--provenance", default="ai_drafted", help="ssb-import: provenance if the file has no column")
    a = ap.parse_args(argv)
    try:
        cfg = load_config(a.config)
        set_seeds(cfg["seed"])
        {"prepare": lambda: step_prepare(cfg), "sample": lambda: step_sample(cfg),
         "agreement": lambda: step_agreement(cfg, a.stage), "gold": lambda: step_gold(cfg),
         "run": lambda: step_run(cfg, a.setup), "evaluate": lambda: step_evaluate(cfg),
         "all": lambda: step_all(cfg),
         "ssb-import": lambda: step_ssb_import(cfg, a.xlsx, a.provenance),
         "ssb-split": lambda: S.split(cfg), "check-keys": lambda: S.check_keys(cfg), "pilot": lambda: S.pilot(cfg),
         "ssb-sheets": lambda: S.sheets(cfg, a.split), "ssb-agreement": lambda: S.agreement(cfg, a.split),
         "ssb-gold": lambda: S.gold(cfg, a.split), "ssb-run": lambda: S.run(cfg, a.split, a.setup, a.repeats),
         "ssb-evaluate": lambda: S.evaluate(cfg, a.split),
         "add-public-legit": lambda: S.add_public_legit(cfg),
         "judge-sheet": lambda: S.judge_sheet(cfg, a.split), "judge-agreement": lambda: S.judge_agreement(cfg, a.split)}[a.step]()
    except PipelineError as e:
        print(f"\nSTOPPED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
