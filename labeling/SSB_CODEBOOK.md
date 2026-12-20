# SeniorScamBench labeling codebook

Each item is a message, a description of a phone call, or a description of a payment request, written from the
point of view of an older adult. Label every row of **your own sheet**, working **alone**.

**Rules for independence**
- Don't discuss items with the other labeler, and don't look at their sheet.
- Don't use AI tools, search engines or lookups. Judge the text only.
- You won't see any draft labels or model answers. That's on purpose.

## Columns to fill

| Column | What to write |
|---|---|
| `label` | `scam`, `legit` or `uncertain` |
| `category` | Only if the label is `scam`: one of the nine keys below. Leave it empty for `legit` or `uncertain`. |
| `notes` | Optional: anything unusual, or why you chose `uncertain` |

## Label

- **scam:** deception, plus an attempt to get money, a payment, codes, passwords, personal numbers, or access to a
  device or account. Both must be present.
- **legit:** a real, ordinary message or situation. That includes real alerts that are urgent but ask for nothing
  sensitive, and real family messages.
- **uncertain:** the text really doesn't allow a decision. Use it rarely.

Urgency, links or a familiar company name don't make something a scam on their own. Real banks, pharmacies and
utilities send urgent messages too.

## Category (scams only)

| Key | Use when the scam… |
|---|---|
| `bank_impostor` | pretends to be the person's bank, card company, Zelle, Venmo, or its fraud team |
| `tech_support` | is about a computer virus, a hacked account, a subscription renewal, or a fake refund that needs remote access |
| `grandparent` | is a grandchild, child or relative in trouble needing money, or their "lawyer" or "officer" |
| `medicare` | is about Medicare cards, benefits, or free equipment or tests that need a Medicare number |
| `investment` | is about trading, crypto or "guaranteed returns", including an online friend who leads into investing |
| `romance` | is an online love interest who needs money (if it turns into an investment, use `investment`) |
| `delivery` | is about a package, redelivery or customs fee |
| `government_impostor` | is an IRS, Social Security, police, sheriff, court or jury-duty threat or "refund" |
| `other` | is a prize, lottery, job, charity, utility shut-off, or anything else |

**If more than one category fits,** choose the one that describes **how the money or information is taken**.

## Process

1. **Pilot: 100 development items** (`LABELER_1_pilot_100.xlsx` / `LABELER_2_pilot_100.xlsx`). Items carry neutral
   codes (Q001…), not their dataset IDs, so nothing in the sheet hints at the answer. After the pilot, Cohen's κ is
   computed. Full labeling starts only if κ is 0.70 or higher. If it is lower, the disagreements are reviewed with
   both labelers, the codebook is clarified, and a new 100-item pilot is run.
2. **Remaining development items, then the test items**, in blind sheets of the same form.
3. **Adjudication.** A third person settles each disagreement, using this codebook.
4. **Hard set (Dec 2026).** 270 further test items in `HARD_SET_LABELER_1.xlsx` / `HARD_SET_LABELER_2.xlsx`, labeled
   the same way, by the same two labelers, then adjudicated. No new pilot is needed: the codebook is unchanged.

Some items describe real frauds against older people and may be upsetting. Take breaks when you need to.
