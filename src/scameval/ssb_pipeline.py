"""SeniorScamBench pipeline: split -> labeling -> agreement -> gold -> run (with repeats) -> evaluate.
Also: check-keys (one tiny call per provider) and pilot (development items only, real cost report).

Every model call uses the same forced `record_verdict` tool and the same user-turn layout as Ask HALT,
so all setups are scored on identical inputs and identical output fields.
"""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import agreement as agr
from . import askhalt, models, ssb
from .utils import PipelineError, read_csv, rng, sha, write_json

PROVIDER_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "google": "GOOGLE_API_KEY",
                "deepseek": "DEEPSEEK_API_KEY"}
LABELS = ["scam", "legit", "uncertain"]


def _root(cfg):
    return Path(cfg["_root"])


def _path(cfg, key):
    return _root(cfg) / cfg["ssb_paths"][key]


def items_df(cfg):
    return ssb.load(_root(cfg) / cfg["ssb_paths"]["items"])


# ------------------------------------------------------------------ split (fixed before prompt design)
def split(cfg):
    items = items_df(cfg)
    f = _path(cfg, "split")
    old = read_csv(f) if f.exists() else pd.DataFrame(columns=["item_id", "split"])
    new = items[~items["item_id"].isin(old["item_id"])]
    if new.empty:
        print(f"split: all {len(items)} items already assigned (the split never changes once fixed).")
        return old
    frac = float(cfg["split"]["dev_fraction"])
    rows = []
    strata = new.assign(s=new["draft_label"] + "|" + new["draft_category"]).sort_values("item_id")
    for s, grp in strata.groupby("s", sort=True):
        g = rng(cfg["seed"], f"split:{s}:{len(old)}")
        ids = grp["item_id"].to_numpy()[g.permutation(len(grp))]
        k = int(round(len(ids) * frac)) if len(ids) >= 2 else 0
        rows += [{"item_id": i, "split": "dev" if j < k else "test"} for j, i in enumerate(ids)]
    out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True).sort_values("item_id")
    f.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(f, index=False)
    print(f"split: {len(rows)} new items assigned; totals {out['split'].value_counts().to_dict()}")
    return out


def items_in(cfg, which):
    items = items_df(cfg)
    sp = read_csv(_path(cfg, "split"))
    ids = set(sp.loc[sp["split"] == which, "item_id"]) if which != "all" else set(sp["item_id"])
    missing = set(items["item_id"]) - set(sp["item_id"])
    if missing:
        raise PipelineError(f"{len(missing)} items have no split yet. Run: python -m scameval ssb-split")
    return items[items["item_id"].isin(ids)].sort_values("item_id").reset_index(drop=True)


# ------------------------------------------------------------------ everyday legitimate items from public datasets
def add_public_legit(cfg):
    """Add everyday legitimate items, verbatim, from the named public datasets (benign label only).

    Quotas, sources and length limits come from config_ssb.yaml `public_legit`. Sampling is seeded and
    the step runs once: if items from batch 'pub' already exist it changes nothing. New items then get
    their fixed dev/test split.
    """
    from . import data as D
    from .utils import load_config
    spec = cfg["public_legit"]
    items_path = _root(cfg) / cfg["ssb_paths"]["items"]
    items = ssb.load(items_path)
    if (items["batch"] == "pub").any():
        print(f"add-public-legit: {int((items['batch'] == 'pub').sum())} public items already added; nothing changed.")
        return split(cfg)
    pcfg = load_config(str(_root(cfg) / spec["public_config"]))
    seen = set(items["text"].map(D.dedup_key))
    new = []
    for mode, q in spec["quotas"].items():
        pool = []
        for name in q["sources"]:
            src = pcfg["sources"][name]
            if name not in pcfg["allowed_sources"]:
                raise PipelineError(f"{name} is not in allowed_sources of {spec['public_config']}")
            df = D.load_source(name, src, Path(pcfg["_root"]))
            df = df[(df["orig_coarse"] == "benign") & df["text"].str.len().between(q["min_chars"], q["max_chars"])]
            df = df.assign(url=src.get("url", ""))
            pool.append(df)
        pool = pd.concat(pool, ignore_index=True)
        pool["_k"] = pool["text"].map(D.dedup_key)
        pool = pool[~pool["_k"].isin(seen)].drop_duplicates("_k").sort_values("item_id").reset_index(drop=True)
        n = int(q["n"])
        if len(pool) < n:
            raise PipelineError(f"Only {len(pool)} usable benign {mode} items in {q['sources']}; need {n}.")
        pick = pool.iloc[np.sort(rng(cfg["seed"], f"public_legit:{mode}").choice(len(pool), n, replace=False))]
        seen |= set(pick["_k"])
        for _, r in pick.iterrows():
            new.append({"item_id": "pl-" + sha(r["item_id"], 10), "text": r["text"], "mode": mode,
                        "provenance": "verbatim", "source_url": r["url"],
                        "source_note": f"verbatim item from the public dataset '{r['source']}' "
                                       f"(original label: {r['orig_label']}); unedited",
                        "draft_label": "legit", "draft_category": "", "hard_negative": "False", "batch": "pub"})
    allr = pd.concat([items, pd.DataFrame(new)], ignore_index=True)[ssb.COLS]
    ssb.validate(allr)
    allr.to_csv(items_path, index=False)
    print(f"add-public-legit: added {len(new)} items "
          f"({pd.Series([x['mode'] for x in new]).value_counts().to_dict()}); total now {len(allr)}.")
    return split(cfg)


# ------------------------------------------------------------------ setups
def _atomic_write(path, text):
    """Write a cache file in one step, so a parallel reader never sees half a file."""
    import os
    tmp = path.with_name(path.name + f".tmp{threading.get_ident()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


_KEY_LOCKS, _KEY_LOCKS_GUARD = {}, threading.Lock()


def _key_lock(key):
    with _KEY_LOCKS_GUARD:
        return _KEY_LOCKS.setdefault(key, threading.Lock())


def is_oob(setup):
    return setup.get("kind") == "out_of_box"


def system_prompt(setup, cfg):
    root = _root(cfg)
    if is_oob(setup):
        return ""   # out of the box: no system prompt at all
    patterns = json.loads((root / cfg["ask_halt"]["patterns_json"]).read_text(encoding="utf-8"))
    if setup["system_prompt"] == "ASK_HALT":
        return askhalt.load_assets(root, cfg["ask_halt"])["system"]
    f = root / setup["system_prompt"]
    if not f.exists():
        raise PipelineError(f"Prompt file missing for setup {setup['name']}: {f}")
    tpl = f.read_text(encoding="utf-8")
    if "REPLACE_WITH" in tpl:
        raise PipelineError(f"{f} is a placeholder (the prompt is not public). Put the real prompt file there to run "
                            f"{setup['name']}.")
    return tpl.replace("{product}", askhalt.PRODUCT).replace("{kb}", askhalt.render_kb(patterns))


def _cache_only():
    """SCAMEVAL_CACHE_ONLY=1: reproduce from saved replies only; never call an API, never need a key."""
    import os
    return os.environ.get("SCAMEVAL_CACHE_ONLY", "").strip() == "1"


def enabled_setups(cfg, need_keys=False):
    import os
    out, skipped = [], []
    for s in cfg["setups"]:
        if not s.get("enabled", True):
            continue
        jprov = cfg.get("judge", {}).get("provider") if is_oob(s) else None
        if need_keys and not _cache_only() and jprov and not os.environ.get(PROVIDER_ENV[jprov], "").strip():
            skipped.append(s["name"] + f" (needs the judge key {PROVIDER_ENV[jprov]})")
            continue
        if need_keys and not _cache_only() and not os.environ.get(PROVIDER_ENV[s["provider"]], "").strip():
            skipped.append(s["name"])
            continue
        out.append(s)
    return out, skipped


def _normalize(inp):
    if not isinstance(inp, dict) or inp.get("verdict") not in askhalt.VERDICTS:
        return {"verdict": "unparsed", "category": "", "crisis": "", "confidence": "", "n_red_flags": 0}
    cat = inp.get("category") if inp.get("category") in askhalt.CATEGORIES else ""
    return {"verdict": inp["verdict"], "category": cat, "crisis": bool(inp.get("crisis")),
            "confidence": inp.get("confidence", ""), "n_red_flags": len(inp.get("red_flags") or [])}


def run_setups(cfg, setups, items, repeats, budget, tag):
    root = _root(cfg)
    cache_root = _path(cfg, "cache")
    outdir = _path(cfg, "results") / "predictions" / tag
    outdir.mkdir(parents=True, exist_ok=True)
    log = _path(cfg, "results") / "cost_log.jsonl"
    lock = threading.Lock()
    summary = []
    for s in setups:
        system = system_prompt(s, cfg)
        shash = sha(system, 12)
        cdir = cache_root / s["name"]
        cdir.mkdir(parents=True, exist_ok=True)
        pin, pout = float(s["price_in_per_m"]), float(s["price_out_per_m"])
        new_cost = [0.0]

        judge = cfg.get("judge", {})
        jcache = cache_root / "_judge" / str(judge.get("model", "none"))
        jhash = sha(askhalt.JUDGE_SYSTEM + json.dumps(askhalt.JUDGE_TOOL), 12)

        def _judge_cost(j):
            return (j.get("input_tokens", 0) * float(judge["price_in_per_m"])
                    + j.get("output_tokens", 0) * float(judge["price_out_per_m"])) / 1e6

        def judge_reply(reply):
            """Map a free-text reply to a verdict with the judge model (cached by reply text)."""
            jcache.mkdir(parents=True, exist_ok=True)
            jf = jcache / f"{sha(json.dumps([judge['provider'], judge['model'], jhash, reply]), 32)}.json"
            with _key_lock(str(jf)):   # identical replies are judged once, never twice in parallel
                return _judge_locked(jf, reply)

        def _judge_locked(jf, reply):
            if jf.exists():
                return json.loads(jf.read_text(encoding="utf-8")), False
            if _cache_only():
                raise PipelineError("A judge verdict is not in the saved replies (cache-only mode).")
            budget.check()
            inp, raw, tin, tout = models.call_tool(judge["provider"], judge["model"], askhalt.JUDGE_SYSTEM,
                                                   askhalt.build_judge_user(reply), askhalt.JUDGE_TOOL,
                                                   int(judge.get("max_tokens", 300)), judge.get("temperature", 0))
            j = {"verdict": (inp or {}).get("verdict"), "reason": (inp or {}).get("reason", ""), "raw": raw,
                 "input_tokens": tin, "output_tokens": tout, **getattr(models.LAST_CALL, "info", {})}
            _atomic_write(jf, json.dumps(j, ensure_ascii=False))
            budget.charge(_judge_cost(j))
            return j, True

        def one(args):
            row, r = args
            user = (askhalt.build_oob_user(row["text"], s.get("question", askhalt.OOB_QUESTION)) if is_oob(s)
                    else askhalt.build_user(row["text"], row["mode"]))
            samp = {k: s[k] for k in ("temperature", "seed") if s.get(k) is not None}
            parts = [s["provider"], s["model"], shash, user, s["max_tokens"], r] + ([samp] if samp else [])
            key = sha(json.dumps(parts), 32)   # without sampling settings, keys match the first (default) run
            f = cdir / f"{key}.json"
            if f.exists():
                c = json.loads(f.read_text(encoding="utf-8"))
            elif _cache_only():
                raise PipelineError(
                    f"{s['name']}: reply for {row['item_id']} (repeat {r}) is not in the saved replies. Check that "
                    "private/ask_halt holds the client's original two files, unchanged, and that the .cache folder "
                    "from the delivery is in place.")
            else:
                budget.check()
                if is_oob(s):
                    raw, tin, tout = models.call_text(s["provider"], s["model"], user, int(s["max_tokens"]),
                                                      s.get("temperature"), s.get("seed"))
                    inp = None   # filled in by the judge below (the reply itself is what is cached)
                else:
                    inp, raw, tin, tout = models.call_tool(s["provider"], s["model"], system, user, askhalt.TOOL,
                                                           int(s["max_tokens"]), s.get("temperature"), s.get("seed"))
                c = {"tool_input": inp, "raw": raw, "input_tokens": tin, "output_tokens": tout,
                     **getattr(models.LAST_CALL, "info", {})}
                _atomic_write(f, json.dumps(c, ensure_ascii=False))
                cost = (tin * pin + tout * pout) / 1e6
                budget.charge(cost)
                with lock:
                    new_cost[0] += cost
                    with open(log, "a", encoding="utf-8") as lg:
                        lg.write(json.dumps({"tag": tag, "setup": s["name"], "item_id": row["item_id"], "repeat": r,
                                             "input_tokens": tin, "output_tokens": tout,
                                             "cost_usd": round(cost, 6)}) + "\n")
            jinfo = {}
            if is_oob(s):
                j, is_new = (judge_reply(c["raw"]) if (c["raw"] or "").strip()
                             else ({"verdict": None, "reason": "empty reply"}, False))
                c["tool_input"] = {"verdict": j["verdict"]} if j.get("verdict") else None
                jc = _judge_cost(j)
                jinfo = {"judge_verdict": j.get("verdict") or "unparsed", "judge_reason": j.get("reason", ""),
                         "judge_cost_usd": jc}
                if is_new:
                    with lock:
                        new_cost[0] += jc
            n = _normalize(c["tool_input"])
            return {"item_id": row["item_id"], "repeat": r, **n, **jinfo, "raw": c["raw"],
                    "model_version": c.get("model_version", "not recorded (first run)"),
                    "temperature_applied": c.get("temperature_applied", "provider default"),
                    "input_tokens": c["input_tokens"], "output_tokens": c["output_tokens"],
                    "cost_usd": (c["input_tokens"] * pin + c["output_tokens"] * pout) / 1e6
                                + jinfo.get("judge_cost_usd", 0.0)}

        jobs = [(row, r) for row in items.to_dict("records") for r in range(repeats)]
        print(f"  {s['name']}: {len(jobs)} calls ({len(items)} items x {repeats} repeats) ...", flush=True)
        with ThreadPoolExecutor(max_workers=int(cfg.get("max_parallel_calls", 4))) as ex:
            res = list(ex.map(one, jobs))
        df = pd.DataFrame(res).sort_values(["item_id", "repeat"])
        df.to_csv(outdir / f"{s['name']}.csv", index=False)
        summary.append({"setup": s["name"], "model": s["model"], "calls": len(df),
                        "unparsed": int((df["verdict"] == "unparsed").sum()),
                        "mean_input_tokens": round(df["input_tokens"].mean(), 1),
                        "mean_output_tokens": round(df["output_tokens"].mean(), 1),
                        "cost_usd_all_calls": round(df["cost_usd"].sum(), 4),
                        "cost_usd_new_this_run": round(new_cost[0], 4),
                        "mean_cost_per_call": df["cost_usd"].mean()})
    return pd.DataFrame(summary)


# ------------------------------------------------------------------ check keys and pilot
def check_keys(cfg):
    setups, skipped = enabled_setups(cfg, need_keys=True)
    seen = {}
    for s in setups:
        if s["provider"] in seen:
            continue
        user = askhalt.build_user("Hi Mom, landed safely in Denver. Will call you tonight.", "message")
        try:
            inp, raw, tin, tout = models.call_tool(s["provider"], s["model"], "Return one verdict with record_verdict.",
                                                   user, askhalt.TOOL, int(s["max_tokens"]))
            ok = _normalize(inp)["verdict"] != "unparsed"
            seen[s["provider"]] = (f"OK  {s['model']}: verdict={_normalize(inp)['verdict']}, tokens {tin}+{tout}"
                                   if ok else f"REPLY NOT PARSED  {s['model']}: {str(raw)[:200]}")
        except PipelineError as e:
            seen[s["provider"]] = f"FAILED  {s['model']}: {e}"
    j = cfg.get("judge")
    if j and any(is_oob(x) for x in setups) and j["provider"] not in seen:
        try:
            inp, raw, tin, tout = models.call_tool(j["provider"], j["model"], askhalt.JUDGE_SYSTEM,
                                                   askhalt.build_judge_user("This is a scam. Do not send money."),
                                                   askhalt.JUDGE_TOOL, int(j.get("max_tokens", 300)))
            v = (inp or {}).get("verdict")
            seen[j["provider"]] = (f"OK  {j['model']} (judge): verdict={v}, tokens {tin}+{tout}" if v
                                   else f"REPLY NOT PARSED  {j['model']} (judge): {str(raw)[:200]}")
        except PipelineError as e:
            seen[j["provider"]] = f"FAILED  {j['model']} (judge): {e}"
    for prov, msg in seen.items():
        print(f"{prov:10s} {msg}")
    for name in skipped:
        print(f"skipped    {name} (no {PROVIDER_ENV[[s for s in cfg['setups'] if s['name'] == name][0]['provider']]})")


def pilot(cfg):
    items = items_in(cfg, "dev")
    k = int(cfg["pilot"].get("items", 0) or 0)
    if k and k < len(items):   # a seeded, label-balanced sample of development items
        items = items.sort_values("item_id").reset_index(drop=True)
        g = rng(cfg["seed"], "pilot_items")
        parts = [grp.iloc[np.sort(g.choice(len(grp), min(len(grp), k // 2), replace=False))]
                 for _, grp in items.groupby(items["draft_label"] == "scam", sort=True)]
        items = pd.concat(parts).sort_values("item_id").reset_index(drop=True)
    setups, skipped = enabled_setups(cfg, need_keys=True)
    if not setups:
        raise PipelineError("No API keys set. Set at least ANTHROPIC_API_KEY (see README).")
    budget = models.Budget(cfg["pilot"]["budget_usd"])
    print(f"pilot: {len(items)} development items x {len(setups)} setups x {cfg['pilot']['repeats']} repeat(s)")
    summ = run_setups(cfg, setups, items, int(cfg["pilot"]["repeats"]), budget, "pilot")
    plan = cfg["full_run_plan"]
    full_calls = int(plan["items"]) * int(plan["repeats"])
    summ["projected_full_run_usd"] = (summ["mean_cost_per_call"] * full_calls).round(2)
    out = _path(cfg, "results") / "pilot_cost.csv"
    summ.drop(columns="mean_cost_per_call").to_csv(out, index=False)
    total_new = summ["cost_usd_new_this_run"].sum()
    total_all = summ["cost_usd_all_calls"].sum()
    proj = summ["projected_full_run_usd"].sum()
    print("\n" + summ.drop(columns="mean_cost_per_call").to_string(index=False))
    print(f"\nPILOT COST: ${total_all:.2f} for all pilot calls (${total_new:.2f} spent in this run; "
          f"cached calls cost nothing again).")
    print(f"PROJECTED FULL RUN: about ${proj:.2f} ({plan['items']} items x {plan['repeats']} repeats x "
          f"{len(setups)} setups, at list prices).")
    if skipped:
        print(f"NOT RUN (no key): {', '.join(skipped)}. Their cost is not included above.")
    print(f"Saved: {out}")


# ------------------------------------------------------------------ labeling (two independent passes + adjudication)
def sheets(cfg, which):
    items = items_in(cfg, which)
    lab = _path(cfg, "labels")
    lab.mkdir(parents=True, exist_ok=True)
    for L in cfg["labelers"]:
        f = lab / f"ssb_{which}_{L}.csv"
        if f.exists():
            raise PipelineError(f"{f} exists; not overwriting labeler work.")
        g = rng(cfg["seed"], f"ssb_sheet:{which}:{L}")
        sh = items.iloc[g.permutation(len(items))][["item_id", "mode", "text"]].copy()
        sh["label"], sh["category"], sh["notes"] = "", "", ""
        sh.to_csv(f, index=False)
        print("  wrote", f)
    print(f"Labels: {LABELS}; category (scams only): {askhalt.CATEGORIES}. Codebook: labeling/SSB_CODEBOOK.md")


def _load_sheet(f, L):
    df = read_csv(f)
    df["label"] = df["label"].str.strip().str.lower()
    df["category"] = df["category"].map(lambda v: ssb.norm_category(v) if str(v).strip() else "")
    bad = df[~df["label"].isin(LABELS)]
    if len(bad):
        raise PipelineError(f"{f}: {len(bad)} rows without a valid label (e.g. {bad['item_id'].iloc[0]}).")
    miss = df[(df["label"] == "scam") & (df["category"] == "")]
    if len(miss):
        raise PipelineError(f"{f}: scam rows need a category (e.g. {miss['item_id'].iloc[0]}).")
    df.loc[df["label"] != "scam", "category"] = ""
    df["combined"] = np.where(df["label"] == "scam", "scam:" + df["category"], df["label"])
    return df[["item_id", "label", "category", "combined"]].add_suffix(f"_{L}").rename(
        columns={f"item_id_{L}": "item_id"})


def agreement(cfg, which):
    L1, L2 = cfg["labelers"][:2]
    lab = _path(cfg, "labels")
    m = _load_sheet(lab / f"ssb_{which}_{L1}.csv", L1).merge(_load_sheet(lab / f"ssb_{which}_{L2}.csv", L2),
                                                            on="item_id")
    if len(m) != len(items_in(cfg, which)):
        raise PipelineError("The two sheets do not cover the same items.")
    seed, reps = cfg["seed"], cfg["metrics"]["bootstrap_reps"]
    rows = []

    def add(scope, a, b):
        lo, hi = agr._boot_ci(lambda ix: agr.cohen_kappa(a[ix], b[ix]), len(a), seed, f"k:{which}:{scope}", reps)
        rows.append({"scope": scope, "n_items": len(a), "raw_agreement": float(np.mean(a == b)),
                     "cohen_kappa": agr.cohen_kappa(a, b), "ci_low": lo, "ci_high": hi})
    add("scam / legit / uncertain", m[f"label_{L1}"].to_numpy(), m[f"label_{L2}"].to_numpy())
    add("label + category (11 classes)", m[f"combined_{L1}"].to_numpy(), m[f"combined_{L2}"].to_numpy())
    both = m[(m[f"label_{L1}"] == "scam") & (m[f"label_{L2}"] == "scam")]
    if len(both):
        add("category, items both call scam", both[f"category_{L1}"].to_numpy(), both[f"category_{L2}"].to_numpy())
    for c in askhalt.CATEGORIES:
        a, b = (m[f"category_{L1}"] == c).to_numpy(), (m[f"category_{L2}"] == c).to_numpy()
        if (a | b).any():
            add(f"category {c} (one-vs-rest)", a, b)
    table = pd.DataFrame(rows)
    alpha = agr.krippendorff_alpha_nominal(list(zip(m[f"combined_{L1}"], m[f"combined_{L2}"])))
    res = _path(cfg, "results")
    res.mkdir(parents=True, exist_ok=True)
    table.to_csv(res / f"ssb_agreement_{which}.csv", index=False)
    write_json(res / f"ssb_agreement_{which}.json", {"n": len(m), "krippendorff_alpha_combined": alpha})
    dis = m[m[f"combined_{L1}"] != m[f"combined_{L2}"]]
    adj = lab / f"ssb_adjudication_{which}.csv"
    if len(dis) and not adj.exists():
        t = dis[["item_id", f"label_{L1}", f"category_{L1}", f"label_{L2}", f"category_{L2}"]].merge(
            items_in(cfg, which)[["item_id", "mode", "text"]], on="item_id")
        t["adjudicated_label"], t["adjudicated_category"], t["notes"] = "", "", ""
        t.to_csv(adj, index=False)
        print(f"Wrote {len(t)} disagreements for the third person: {adj}")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"Krippendorff's alpha (label + category): {alpha:.3f}")
    return table


def gold(cfg, which):
    L1, L2 = cfg["labelers"][:2]
    lab = _path(cfg, "labels")
    m = _load_sheet(lab / f"ssb_{which}_{L1}.csv", L1).merge(_load_sheet(lab / f"ssb_{which}_{L2}.csv", L2),
                                                            on="item_id")
    agree = m[f"combined_{L1}"] == m[f"combined_{L2}"]
    m["gold_label"] = np.where(agree, m[f"label_{L1}"], "")
    m["gold_category"] = np.where(agree, m[f"category_{L1}"], "")
    m["resolved_by"] = np.where(agree, "agreement", "adjudication")
    if (~agree).any():
        f = lab / f"ssb_adjudication_{which}.csv"
        if not f.exists():
            raise PipelineError(f"{int((~agree).sum())} disagreements need adjudication: run ssb-agreement first.")
        a = read_csv(f)
        a["adjudicated_label"] = a["adjudicated_label"].str.strip().str.lower()
        a["adjudicated_category"] = a["adjudicated_category"].map(lambda v: ssb.norm_category(v) if str(v).strip() else "")
        ad = a.set_index("item_id")
        for i in m.index[~agree]:
            iid = m.at[i, "item_id"]
            if iid not in ad.index or ad.at[iid, "adjudicated_label"] not in LABELS:
                raise PipelineError(f"Disagreement {iid} has no adjudicated label in {f}.")
            if ad.at[iid, "adjudicated_label"] == "scam" and not ad.at[iid, "adjudicated_category"]:
                raise PipelineError(f"Disagreement {iid}: adjudicated scam needs a category.")
            m.at[i, "gold_label"] = ad.at[iid, "adjudicated_label"]
            m.at[i, "gold_category"] = ad.at[iid, "adjudicated_category"] if m.at[i, "gold_label"] == "scam" else ""
    m["n_labelers"] = 2
    out = items_in(cfg, which).merge(m[["item_id", "gold_label", "gold_category", "resolved_by", "n_labelers"]],
                                     on="item_id")
    _path(cfg, "work").mkdir(parents=True, exist_ok=True)
    exf = _path(cfg, "labels") / "excluded_items.csv"
    if exf.exists():   # items set aside with a written reason (counted with the uncertain items, not scored)
        ex = read_csv(exf).set_index("item_id")["reason"]
        hit = out["item_id"].isin(ex.index)
        out.loc[hit, "gold_label"] = "uncertain"
        out.loc[hit, "gold_category"] = ""
        out.loc[hit, "resolved_by"] = "excluded: " + out.loc[hit, "item_id"].map(ex)
    out.to_csv(_path(cfg, "work") / f"ssb_gold_{which}.csv", index=False)
    print(f"gold ({which}): {len(out)} items; {int((out['resolved_by'] == 'adjudication').sum())} by adjudication")
    print(out.groupby(["gold_label", "gold_category"]).size().to_string())


# ------------------------------------------------------------------ full run and evaluation
def run(cfg, which="test", only=None, repeats=None):
    """Run the enabled setups on one split. `only` (comma-separated names) limits the setups,
    e.g. for a development tuning round; `repeats` overrides the config (tuning uses 1)."""
    g = _path(cfg, "work") / f"ssb_gold_{which}.csv"
    if not g.exists():
        raise PipelineError(f"No gold labels for the {which} split yet ({g}).")
    items = read_csv(g)
    setups, skipped = enabled_setups(cfg, need_keys=True)
    if only:
        wanted = [n.strip() for n in only.split(",") if n.strip()]
        known = {s["name"] for s in cfg["setups"]}
        bad = [n for n in wanted if n not in known]
        if bad:
            raise PipelineError(f"Unknown setup(s): {', '.join(bad)}")
        setups = [s for s in setups if s["name"] in wanted]
        skipped = [n for n in skipped if n.split(" ")[0] in wanted]
    if which == "test" and only:
        raise PipelineError("The test split is run with every setup at once (no --setup), so results are comparable.")
    if skipped:
        raise PipelineError(f"Missing API keys for: {', '.join(skipped)}.")
    budget = models.Budget(cfg["budget_usd"])
    reps = int(repeats) if repeats else int(cfg["repeats"])
    summ = run_setups(cfg, setups, items, reps, budget, which)
    print(summ.drop(columns="mean_cost_per_call").to_string(index=False))
    print(f"run: new API spend ${budget.spent:.2f}")


def evaluate(cfg, which="test"):
    from . import ssb_metrics
    g = read_csv(_path(cfg, "work") / f"ssb_gold_{which}.csv")
    if (g["n_labelers"].astype(int) < 2).any():
        raise PipelineError("Every gold label must come from two independent labelers.")
    setups, _ = enabled_setups(cfg)
    if len(setups) < 3:
        raise PipelineError("At least three setups must be enabled.")
    preds = {}
    for s in setups:
        f = _path(cfg, "results") / "predictions" / which / f"{s['name']}.csv"
        preds[s["name"]] = read_csv(f)
    baseline = cfg.get("comparison_baseline") or next(s["name"] for s in setups if s.get("role") == "ask_halt")
    head, diffs, per_cat, groups, meta = ssb_metrics.evaluate(g, preds, cfg, baseline)
    meta["ask_halt_setup"] = next((s["name"] for s in setups if s.get("role") == "ask_halt"), None)
    meta["out_of_box_setups"] = [s["name"] for s in setups if is_oob(s)]
    meta["judge"] = cfg.get("judge", {}).get("model") if meta["out_of_box_setups"] else None
    meta["labeling_method"] = cfg.get("labeling_method", "two independent human labelers with adjudication")
    meta["n_uncertain_excluded"] = int((g["gold_label"] == "uncertain").sum())
    jv = _path(cfg, "results") / f"judge_validation_{which}.csv"
    if jv.exists():
        j = pd.read_csv(jv)
        j = j[j["n"] > 0] if "n" in j else j.iloc[0:0]
        meta["judge_validation"] = j.to_dict("records") if len(j) else None
    at = _path(cfg, "results") / f"ssb_agreement_{which}.csv"
    agreement_table = pd.read_csv(at) if at.exists() else None
    out = ssb_metrics.write_report(_path(cfg, "results"), head, diffs, per_cat, groups, meta, agreement_table,
                                   cfg["setups"])
    root = _root(cfg)
    write_json(_path(cfg, "results") / "run_manifest.json", {
        "seed": cfg["seed"], "repeats": cfg["repeats"], "split": which,
        "setups": [{k: s.get(k, "none (out of the box)" if k == "system_prompt" else None)
                    for k in ("name", "kind", "provider", "model", "max_tokens", "system_prompt", "question")} |
                   {"system_prompt_hash": sha(system_prompt(s, cfg), 12)} for s in setups],
        "judge": cfg.get("judge") if meta.get("out_of_box_setups") else None,
        "items_file_hash": sha((root / cfg["ssb_paths"]["items"]).read_text(encoding="utf-8"), 16),
        "model_versions_seen": {k: sorted(set(v.get("model_version", pd.Series(["not recorded"])).astype(str)))
                                for k, v in preds.items()},
        "temperature": {s["name"]: s.get("temperature", "provider default") for s in setups},
        "seed_sent_to_api": {s["name"]: s.get("seed", "none") for s in setups}})
    _sensitivity_without_comment_items(cfg, g, preds, baseline, head)
    _judge_direction_section(cfg, which, g)
    print(f"evaluate: report written to {out}")


def _judge_direction_section(cfg, split, g):
    """Where the judge and the human labelers differ on the sampled out-of-the-box replies, by gold label."""
    kf = _path(cfg, "work") / f"judge_key_{split}.csv"
    files = [_path(cfg, "labels") / f"judge_validation_{split}_{lab}.csv" for lab in cfg["labelers"]]
    if not kf.exists() or not all(f.exists() for f in files):
        return
    key = pd.read_csv(kf, dtype=str, keep_default_na=False).merge(g[["item_id", "gold_label"]], on="item_id")
    V = ["likely_scam", "not_sure", "looks_safe"]
    rows = []
    for lab, f in zip(cfg["labelers"], files):
        h = pd.read_csv(f, dtype=str, keep_default_na=False)[["reply_id", "verdict"]].merge(key, on="reply_id")
        h = h[h["verdict"].isin(V)]
        for gl in ["legit", "scam"]:
            s = h[h["gold_label"] == gl]
            if len(s):
                rows.append({"rater": lab, "gold": gl, "n": len(s),
                             **{v: float((s["verdict"] == v).mean()) for v in V}})
        if lab == cfg["labelers"][0]:
            for gl in ["legit", "scam"]:
                s = h[h["gold_label"] == gl]
                if len(s):
                    rows.append({"rater": "judge", "gold": gl, "n": len(s),
                                 **{v: float((s["judge_verdict"] == v).mean()) for v in V}})
    d = pd.DataFrame(rows).sort_values(["gold", "rater"])
    d.to_csv(_path(cfg, "results") / "tables" / f"judge_vs_humans_by_gold_{split}.csv", index=False)
    L = ["", "## Judge check: where the judge and the humans differ", "",
         "Verdict shares on the 150 sampled out-of-the-box replies, by the item's gold label "
         f"(tables/judge_vs_humans_by_gold_{split}.csv).", "",
         "| gold | rater | n | likely_scam | not_sure | looks_safe |", "|---|---|---|---|---|---|"]
    for r in d.itertuples():
        L.append(f"| {r.gold} | {r.rater} | {r.n} | {r.likely_scam:.1%} | {r.not_sure:.1%} | {r.looks_safe:.1%} |")
    jl = d[(d.rater == "judge") & (d.gold == "legit")]
    hl = d[(d.rater != "judge") & (d.gold == "legit")]
    if len(jl) and len(hl):
        L += ["", f"On replies to legitimate items the judge reads {jl.likely_scam.iloc[0]:.1%} as likely_scam where the "
              f"humans read {hl.likely_scam.min():.1%}–{hl.likely_scam.max():.1%}, and {jl.looks_safe.iloc[0]:.1%} as "
              f"looks_safe where the humans read {hl.looks_safe.min():.1%}–{hl.looks_safe.max():.1%}. The judge is "
              "therefore stricter than the humans: the out-of-the-box rate of legitimate items marked likely_scam is "
              "overstated and should not be cited on its own, and their looks_safe rate (which drives primary precision "
              "and F1) is slightly understated. The direction of the main comparison is not affected."]
    with open(_path(cfg, "results") / "REPORT.md", "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


CORRECTED_MARK = "CORRECTED 29 Nov 2026"


def _sensitivity_without_comment_items(cfg, g, preds, baseline, head):
    """Re-score with the items written from public comments (not agency text) left out (D-note: 21 items marked
    CORRECTED). Same replies, no API calls. Writes a table and appends a short section to REPORT.md."""
    from . import ssb_metrics
    items = read_csv(_root(cfg) / cfg["ssb_paths"]["items"])
    drop = set(items.loc[items["source_note"].astype(str).str.contains(CORRECTED_MARK, regex=False), "item_id"])
    g2 = g[~g["item_id"].isin(drop)]
    n_drop = int(g["item_id"].isin(drop).sum())
    if n_drop == 0:
        return
    h2, *_ = ssb_metrics.evaluate(g2, preds, cfg, baseline)
    keys = ["setup", "metric"]
    m = head[keys + ["value"]].merge(h2[keys + ["value", "ci_low", "ci_high"]], on=keys, suffixes=("_all", "_without"))
    m["change"] = m["value_without"] - m["value_all"]
    t = _path(cfg, "results") / "tables"
    m.to_csv(t / "sensitivity_without_comment_based_items.csv", index=False)
    big = m[m["change"].abs() >= 0.02]
    rep = _path(cfg, "results") / "REPORT.md"
    L = ["", "## Sensitivity: without the items based on public comments", "",
         f"{n_drop} items in this split were written from or copied from public comments under FTC pages, not from "
         "agency text (marked CORRECTED in the dataset). With them left out, the same replies were scored again "
         "(tables/sensitivity_without_comment_based_items.csv).", "",
         ("No headline metric moved by 2 percentage points or more." if big.empty else
          "Metrics that moved by 2 points or more: " + "; ".join(
              f"{r.setup} {r.metric} {r.value_all:.3f} → {r.value_without:.3f}" for r in big.itertuples()) + "."), ""]
    with open(rep, "a", encoding="utf-8") as f:
        f.write("\n".join(L))


# ------------------------------------------------------------------ judge validation (out-of-the-box setups)
def judge_sheet(cfg, split, n=150):
    """Blind sheet for humans: a seeded sample of out-of-the-box replies, without the judge's verdict."""
    setups = [x for x in cfg["setups"] if is_oob(x) and x.get("enabled", True)]
    pdir = _path(cfg, "results") / "predictions" / split
    frames = [pd.read_csv(pdir / f"{x['name']}.csv", dtype=str, keep_default_na=False).assign(setup=x["name"])
              for x in setups if (pdir / f"{x['name']}.csv").exists()]
    if not frames:
        raise PipelineError(f"No out-of-the-box predictions for {split}. Run ssb-run --split {split} first.")
    d = pd.concat(frames, ignore_index=True)
    d = d[d["raw"].str.strip() != ""]
    take = d.iloc[np.sort(rng(cfg["seed"], f"judge_sheet:{split}").choice(len(d), min(n, len(d)), replace=False))]
    take = take.assign(reply_id=[f"r{sha(a + b + c, 8)}" for a, b, c in zip(take.setup, take.item_id, take.repeat)])
    key = take[["reply_id", "setup", "item_id", "repeat", "judge_verdict"]]
    key.to_csv(_path(cfg, "work") / f"judge_key_{split}.csv", index=False)
    for lab in cfg["labelers"]:
        sh = take[["reply_id", "raw"]].rename(columns={"raw": "reply"}).sample(
            frac=1, random_state=int(sha(lab + split, 6), 16) % 2**31)
        sh = sh.assign(verdict="", notes="")
        out = _path(cfg, "labels") / f"judge_validation_{split}_{lab}.csv"
        sh.to_csv(out, index=False)
        print(f"wrote {out} ({len(sh)} replies; fill 'verdict' with likely_scam / not_sure / looks_safe)")


def judge_agreement(cfg, split):
    """Cohen's kappa between each human and the judge on the sampled replies."""
    from sklearn.metrics import cohen_kappa_score
    key = pd.read_csv(_path(cfg, "work") / f"judge_key_{split}.csv", dtype=str, keep_default_na=False)
    rows = []
    for lab in cfg["labelers"]:
        f = _path(cfg, "labels") / f"judge_validation_{split}_{lab}.csv"
        if not f.exists():
            continue
        h = pd.read_csv(f, dtype=str, keep_default_na=False).merge(key, on="reply_id")
        h = h[h["verdict"].isin(["likely_scam", "not_sure", "looks_safe"])]
        rows.append({"labeler": lab, "n": len(h), "raw_agreement": float((h.verdict == h.judge_verdict).mean()),
                     "cohen_kappa": float(cohen_kappa_score(h.verdict, h.judge_verdict)) if len(h) else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(_path(cfg, "results") / f"judge_validation_{split}.csv", index=False)
    print(out.to_string(index=False))
