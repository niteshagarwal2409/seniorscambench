"""Draw the pilot and test samples and write blind labeling sheets for two labelers.

The sample is stratified by source x original coarse label, with scam-labelled strata
over-weighted so that every scam type has enough items. The original labels are NOT written to
the labeling sheets, so labelers cannot see them.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import PipelineError, rng

COARSE_WEIGHT = {"scam": 0.65, "spam": 0.15, "not_scam": 0.20, "benign": 0.20, "unknown": 0.30}


def _alloc(total, caps, weights):
    """Largest-remainder allocation of `total` across strata, never exceeding caps."""
    caps = np.asarray(caps, dtype=int)
    w = np.asarray(weights, dtype=float)
    alloc = np.zeros(len(caps), dtype=int)
    remaining = min(total, int(caps.sum()))
    while remaining > 0:
        open_ = alloc < caps
        if not open_.any():
            break
        share = np.where(open_, w, 0.0)
        share = share / share.sum() if share.sum() > 0 else open_ / open_.sum()
        raw = share * remaining
        add = np.minimum(np.floor(raw).astype(int), caps - alloc)
        if add.sum() == 0:  # hand out the rest one at a time by largest remainder
            order = np.argsort(-(raw - np.floor(raw)) - open_ * 1e-9, kind="stable")
            for i in order:
                if remaining == 0:
                    break
                if alloc[i] < caps[i]:
                    alloc[i] += 1
                    remaining -= 1
            continue
        alloc += add
        remaining -= int(add.sum())
    return alloc


def draw(corpus: pd.DataFrame, n: int, seed: int, salt: str, client_source: str, client_max: int):
    g = rng(seed, salt)
    corpus = corpus.sort_values("item_id").reset_index(drop=True)  # order-independent of load order
    parts = []
    client = corpus[corpus["source"] == client_source]
    if len(client):
        k = min(len(client), client_max, n)
        parts.append(client.iloc[g.permutation(len(client))[:k]])
    rest = corpus[corpus["source"] != client_source]
    n_rest = n - sum(len(x) for x in parts)
    if n_rest > 0 and len(rest):
        strata = rest.groupby(["source", "orig_coarse"]).size().reset_index(name="avail")
        # equal weight per source, then coarse-label weights inside each source
        n_src = strata["source"].nunique()
        strata["w"] = strata.apply(
            lambda r: (1.0 / n_src) * COARSE_WEIGHT.get(r["orig_coarse"], 0.3)
            / sum(COARSE_WEIGHT.get(c, 0.3) for c in strata.loc[strata["source"] == r["source"], "orig_coarse"]),
            axis=1)
        strata["take"] = _alloc(n_rest, strata["avail"], strata["w"])
        for _, s in strata.iterrows():
            pool = rest[(rest["source"] == s["source"]) & (rest["orig_coarse"] == s["orig_coarse"])]
            parts.append(pool.iloc[g.permutation(len(pool))[: s["take"]]])
    out = pd.concat(parts, ignore_index=True) if parts else corpus.iloc[:0]
    return out.sort_values("item_id").reset_index(drop=True)


def make_samples(corpus, cfg):
    s = cfg["sampling"]
    seed = cfg["seed"]
    client_source = cfg.get("client_source", "client")
    pilot = draw(corpus, s["pilot_size"], seed, "pilot", client_source, s.get("client_max_pilot", 20))
    remaining = corpus[~corpus["item_id"].isin(pilot["item_id"])]
    test = draw(remaining, s["test_size"], seed, "test", client_source, s.get("client_max_test", 10**9))
    if len(test) < s["test_size"]:
        print(f"Note: only {len(test)} items available for the test sample (target {s['test_size']}).")
    return pilot, test


def write_sheets(sample: pd.DataFrame, stage: str, outdir: Path, seed: int, labelers):
    outdir.mkdir(parents=True, exist_ok=True)
    written = []
    for lab in labelers:
        g = rng(seed, f"sheet:{stage}:{lab}")  # different order per labeler: no shared order effects
        sheet = sample.iloc[g.permutation(len(sample))][["item_id", "channel", "text"]].copy()
        sheet["label"] = ""
        sheet["notes"] = ""
        f = outdir / f"{stage}_{lab}.csv"
        if f.exists():
            raise PipelineError(f"{f} already exists; not overwriting labeler work. Delete it to regenerate.")
        sheet.to_csv(f, index=False)
        written.append(f)
    return written
