"""Load the client's data and the named public datasets into one corpus.

Every dataset is read from a local file described in config.yaml (path, format, text and label
columns, mapping of its original labels). Only sources listed in config `allowed_sources` are
accepted, so nothing else can enter the evaluation.
"""
import re
import unicodedata
from pathlib import Path

import pandas as pd

from .utils import PipelineError, read_csv, sha

COLUMNS = ["item_id", "source", "channel", "text", "orig_label", "orig_coarse", "dup_sources"]


def normalize_text(t: str) -> str:
    t = unicodedata.normalize("NFKC", str(t))
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t)
    return t.strip()


def dedup_key(t: str) -> str:
    return sha(re.sub(r"\W+", " ", t.lower()).strip(), 24)


def _read_table(path: Path, spec: dict) -> pd.DataFrame:
    fmt = spec.get("format", "csv")
    if fmt == "csv":
        return read_csv(path, encoding=spec.get("encoding", "utf-8"))
    if fmt == "tsv_noheader":  # e.g. UCI SMSSpamCollection: "<label>\t<text>"
        rows = []
        for line in path.read_text(encoding=spec.get("encoding", "utf-8"), errors="replace").splitlines():
            if "\t" in line:
                lab, txt = line.split("\t", 1)
                rows.append({"label": lab, "text": txt})
        return pd.DataFrame(rows, dtype=str)
    if fmt == "jsonl":
        return pd.read_json(path, lines=True, dtype=False).astype(str)
    raise PipelineError(f"Unknown format '{fmt}' for {path}")


def _find_col(df, wanted, path):
    if wanted is None:
        return None
    for c in df.columns:
        if c.strip().lower() == str(wanted).strip().lower():
            return c
    raise PipelineError(
        f"Column '{wanted}' not found in {path}. Columns present: {list(df.columns)}. "
        f"Set the right column name for this dataset in config.yaml.")


def load_source(name: str, spec: dict, root: Path) -> pd.DataFrame:
    path = root / spec["path"]
    if not path.exists():
        where = f"Download it from {spec['url']}" if spec.get("url") else "Put your messages there"
        raise PipelineError(
            f"Source '{name}' is enabled but its file is missing: {path}\n"
            f"{where} (README section 2, 'Put the data in place'), or set enabled: false for it in config.yaml.")
    df = _read_table(path, spec)
    # text may be one column or several joined (e.g. email subject + body)
    tcols = spec.get("text_cols") or [spec.get("text_col", "text")]
    tcols = [_find_col(df, c, path) for c in tcols]
    text = df[tcols].astype(str).apply(lambda r: "\n\n".join(v for v in r if v.strip()), axis=1)
    lcol = _find_col(df, spec.get("label_col"), path) if spec.get("label_col") else None
    ccol = _find_col(df, spec.get("channel_col"), path) if spec.get("channel_col") else None
    lmap = {str(k).strip().lower(): v for k, v in (spec.get("label_map") or {}).items()}
    out = pd.DataFrame({
        "source": name,
        "channel": df[ccol] if ccol else spec.get("channel", "unknown"),
        "text": text.map(normalize_text),
        "orig_label": df[lcol].astype(str).str.strip() if lcol else str(spec.get("constant_label", "")),
    })
    max_chars = int(spec.get("max_chars", 6000))  # very long emails are truncated for labeling and models
    out["text"] = out["text"].str.slice(0, max_chars)
    out["orig_coarse"] = out["orig_label"].str.lower().map(lambda v: lmap.get(v, "unknown"))
    out["row"] = range(len(out))
    out = out[out["text"].str.len() >= int(spec.get("min_chars", 3))]
    if spec.get("max_items"):
        out = out.iloc[: int(spec["max_items"])]
    out["item_id"] = [f"{name}-{sha(name + ':' + str(r) + ':' + t, 12)}" for r, t in zip(out["row"], out["text"])]
    return out.drop(columns="row")


def build_corpus(cfg) -> pd.DataFrame:
    root = Path(cfg["_root"])
    allowed = set(cfg["allowed_sources"])
    frames = []
    for name, spec in cfg["sources"].items():
        if not spec.get("enabled", True):
            continue
        if name not in allowed:
            raise PipelineError(f"Source '{name}' is not in allowed_sources; refusing to use it.")
        frames.append(load_source(name, spec, root))
    if not frames:
        raise PipelineError("No sources enabled in config.yaml.")
    df = pd.concat(frames, ignore_index=True)
    # Exact/near-exact duplicates across sources (e.g. UCI SMS vs the Mendeley set): keep the first
    # by source priority (order in config), record where the copies came from.
    df["_k"] = df["text"].map(dedup_key)
    dup = df.groupby("_k")["source"].agg(lambda s: ";".join(sorted(set(s))))
    df = df.drop_duplicates("_k", keep="first").copy()
    df["dup_sources"] = df["_k"].map(dup)
    return df[COLUMNS].reset_index(drop=True)
