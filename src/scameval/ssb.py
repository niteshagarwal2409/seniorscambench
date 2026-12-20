"""SeniorScamBench: the primary, older-adult test set.

Items live in data/ssb/seniorscambench.csv with one row per item:
  item_id, text, mode (message/call/payment), provenance (ai_drafted / written_from_case / verbatim),
  source_url, source_note, draft_label (scam/legit), draft_category (one of the 9 app categories or ''),
  hard_negative (true/false), batch
draft_label / draft_category are the client's AI-assisted drafts. They are NEVER shown to labelers and
NEVER used as ground truth; the gold labels come from two independent human labelers + adjudication.
"""
import re
from pathlib import Path

import pandas as pd

from .askhalt import CATEGORIES
from .utils import PipelineError, read_csv

COLS = ["item_id", "text", "mode", "provenance", "source_url", "source_note", "draft_label",
        "draft_category", "hard_negative", "batch"]
PROVENANCE = ["ai_drafted", "written_from_case", "verbatim"]
MODES = ["message", "call", "payment"]


def norm_category(v) -> str:
    v = re.sub(r"[\s\-]+", "_", str(v or "").strip().lower())
    if v in ("", "none", "nan", "legit"):
        return ""
    if v not in CATEGORIES:
        raise PipelineError(f"Unknown category '{v}'. Allowed: {CATEGORIES}")
    return v


def import_workbook(xlsx: Path, provenance: str, out: Path):
    """Convert the client's review workbook (sheet 'Items') into the project CSV."""
    if provenance not in PROVENANCE:
        raise PipelineError(f"provenance must be one of {PROVENANCE}")
    df = pd.read_excel(xlsx, sheet_name="Items", dtype=str).dropna(how="all").fillna("")
    need = ["ID", "Message / call text", "Label", "Category", "Mode", "Batch", "Hard negative"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise PipelineError(f"{xlsx}: missing columns {miss}")
    has_prov = "Provenance" in df.columns  # used if the client's full file carries it
    rows = pd.DataFrame({
        "item_id": df["ID"].str.strip(),
        "text": df["Message / call text"].str.strip(),
        "mode": df["Mode"].str.strip().str.lower(),
        "provenance": df["Provenance"].str.strip().str.lower().str.replace(" ", "_") if has_prov else provenance,
        "source_url": df.get("Source URL", ""),
        "source_note": "client workbook " + re.sub(r"^[0-9a-f]{8}-", "", xlsx.name),
        "draft_label": df["Label"].str.strip().str.lower(),
        "draft_category": df["Category"].map(norm_category),
        "hard_negative": df["Hard negative"].str.strip().str.lower().isin(["true", "yes", "1"]),
        "batch": df["Batch"].str.strip(),
    })
    validate(rows)
    if out.exists():
        old = read_csv(out)
        clash = set(old["item_id"]) & set(rows["item_id"])
        rows = pd.concat([old[~old["item_id"].isin(clash)], rows], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows[COLS].to_csv(out, index=False)
    return rows


def validate(df: pd.DataFrame):
    if df["item_id"].duplicated().any():
        raise PipelineError(f"Duplicate item_id: {df.loc[df['item_id'].duplicated(), 'item_id'].tolist()[:5]}")
    bad = df[~df["mode"].isin(MODES)]
    if len(bad):
        raise PipelineError(f"Bad mode for {bad['item_id'].tolist()[:5]} (allowed {MODES})")
    bad = df[~df["provenance"].isin(PROVENANCE)]
    if len(bad):
        raise PipelineError(f"Bad provenance for {bad['item_id'].tolist()[:5]} (allowed {PROVENANCE})")
    nonai = df[df["provenance"] != "ai_drafted"]
    if (nonai["source_url"].astype(str).str.strip() == "").any():
        raise PipelineError("Every written_from_case / verbatim item needs a source_url.")
    if (df["text"].str.len() < 5).any():
        raise PipelineError("Some items have empty text.")


def load(path: Path) -> pd.DataFrame:
    df = read_csv(path)
    validate(df)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    t = df.assign(cat=df["draft_category"].replace("", "(legit)"))
    return pd.crosstab([t["cat"]], [t["draft_label"], t["provenance"]], margins=True)
