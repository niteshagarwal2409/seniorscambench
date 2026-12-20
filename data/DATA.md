# Dataset structure

## Main set (SeniorScamBench, 540 items)

| | Development | Test |
|---|---|---|
| Scam | 66 | 198 |
| Legitimate | 70 | 204 |
| Uncertain (excluded from scoring) | 0 | 2 |

Forms: message 366, phone-call description 139, payment-request description 35.
Provenance: verbatim from public sources 230, written from documented cases 230, AI-drafted by the Ask HALT team 80.

## Columns

| Column | Meaning |
|---|---|
| `item_id` | stable ID (prefixes show the batch; they are hidden from labelers) |
| `split` | `dev` (prompt design and the cost pilot only) or `test` |
| `mode` | `message`, `call` (description of a phone call) or `payment` (who is asking, how, and why) |
| `text` | what the older adult pastes or describes |
| `gold_label` | `scam`, `legit` or `uncertain`, from two human labelers plus adjudication |
| `gold_category` | for scams, one of the nine categories below |
| `provenance` | `verbatim`, `written_from_case` or `ai_drafted` |
| `hard_negative` | `True` for legitimate items that deliberately look like a scam |
| `source_url`, `source_note` | where the item or its pattern comes from |

The hard set (`sample_hard_set.csv`) adds `topic` (the category an item belongs to or imitates), `hard_type`,
`tricky_note` (what makes the item hard) and the drafted label. Its gold labels are pending.

## Categories (scams)

| Key | The scam… | Main-set scams |
|---|---|---|
| `bank_impostor` | pretends to be the person's bank, card company, Zelle or its fraud team | 29 |
| `tech_support` | is about a virus, a hacked account, a fake renewal or refund that needs remote access | 24 |
| `grandparent` | is a relative in trouble needing money, or their "lawyer" or "officer" | 29 |
| `medicare` | is about Medicare cards, benefits, or free equipment or tests needing a Medicare number | 30 |
| `investment` | is about trading, crypto or guaranteed returns, including a friend who leads into investing | 28 |
| `romance` | is an online love interest who needs money | 27 |
| `delivery` | is about a package, redelivery or customs fee | 28 |
| `government_impostor` | is an IRS, Social Security, police, court or jury-duty threat or "refund" | 38 |
| `other` | prizes, jobs, charity, utility shut-offs and the rest | 31 |

Counts follow the human gold categories (labelers re-assigned some drafted categories), so they are not exactly 30.

## Samples in this repository

- `sample_main_set.csv`: 36 items, two scams per category and 18 legitimate items (6 from the Ask HALT team's own
  set, 6 hard negatives, 6 public SMS), with gold labels.
- `sample_hard_set.csv`: 18 items, one scam and one legitimate item per category, with drafted labels and notes.

Web addresses in scam items are invented look-alikes or reported scam patterns. Do not visit them.
