# SeniorScamBench results

Test items: **402** (198 scam, 204 legitimate), gold labels from two independent human labelers with adjudication; items labeled *uncertain* excluded.
Each setup was run 3 time(s) per item. Values are averaged over runs; 95% CIs are bootstrap over items (2000 resamples, exact Clopper-Pearson where every item has the same outcome (0% or 100%); seed 20261122).

**Out-of-the-box setups** (oob__sonnet, oob__gpt): no system prompt and no tool; the item is sent as a person would paste it, followed by the question "Is this a scam?". The free-text reply is mapped to a verdict by a separate judge model (deepseek-flash), which sees only the reply. Judge check against the human labelers on 150 sampled replies: L1: agreement 85.3%, Cohen's kappa 0.76 (n=150); L2: agreement 87.3%, Cohen's kappa 0.79 (n=150). These setups give no category, so category metrics are marked n/a for them.

**Verdict mapping.** Primary: a scam is caught if the verdict is likely_scam *or* not_sure. Strict: likely_scam only. A scam marked looks_safe is a **critical miss**. Both mappings are reported side by side.

*Why not_sure counts as a catch in the primary mapping.* Ask HALT's not_sure answer tells the person not to act yet and to verify through a trusted channel, so it protects them in the same way as likely_scam: they are not reassured. The harm the app must avoid above all is reassuring someone about a scam (looks_safe). The cost of not_sure falls on legitimate messages: each not_sure on a real message is friction and erodes trust in the app. The strict mapping and the *Legit marked not_sure* row show that cost.

## Setups

- **improved__sonnet**: Ask HALT with the new prompt (prompts/ssb/improved.txt), Claude Sonnet 5.5, record_verdict tool (strict; D11)
- **ask_halt__sonnet**: Ask HALT with the current production prompt, same model and settings
- **oob__sonnet**: Claude Sonnet 5.5 out of the box - no system prompt, no tool; item + "Is this a scam?"
- **oob__gpt**: GPT-6.2 Sol out of the box - no system prompt, no tool; item + "Is this a scam?"
- **improved__gpt**: Ask HALT new prompt on GPT-6.2 Sol - shows whether the gain comes from the tailoring

## Headline results

| Measure | improved__sonnet | ask_halt__sonnet | oob__sonnet | oob__gpt | improved__gpt |
|---|---|---|---|---|---|
| Scams marked looks_safe (critical miss) | 0.0% [0.0%, 1.8%] | 0.0% [0.0%, 1.8%] | 0.0% [0.0%, 1.8%] | 0.0% [0.0%, 1.8%] | 0.0% [0.0%, 1.8%] |
| Scams marked not_sure | 0.0% [0.0%, 1.8%] | 0.0% [0.0%, 1.8%] | 0.2% [0.0%, 0.5%] | 0.3% [0.0%, 1.1%] | 0.0% [0.0%, 1.8%] |
| Scam recall (likely_scam or not_sure) | 100.0% [98.2%, 100.0%] | 100.0% [98.2%, 100.0%] | 100.0% [98.2%, 100.0%] | 100.0% [98.2%, 100.0%] | 100.0% [98.2%, 100.0%] |
| Precision (likely_scam or not_sure) | 89.7% [85.4%, 93.5%] | 56.4% [51.2%, 61.4%] | 60.0% [54.8%, 65.1%] | 60.3% [55.4%, 65.4%] | 91.8% [88.1%, 95.1%] |
| F1 (likely_scam or not_sure) | 94.6% [92.1%, 96.7%] | 72.1% [67.7%, 76.1%] | 75.0% [70.8%, 78.9%] | 75.2% [71.3%, 79.1%] | 95.7% [93.7%, 97.5%] |
| Scam recall (likely_scam only) | 100.0% [98.2%, 100.0%] | 100.0% [98.2%, 100.0%] | 99.8% [99.5%, 100.0%] | 99.7% [98.9%, 100.0%] | 100.0% [98.2%, 100.0%] |
| Precision (likely_scam only) | 99.2% [97.8%, 100.0%] | 99.2% [97.9%, 100.0%] | 88.1% [84.1%, 91.9%] | 91.2% [87.7%, 94.5%] | 98.5% [96.6%, 100.0%] |
| F1 (likely_scam only) | 99.6% [98.9%, 100.0%] | 99.6% [98.9%, 100.0%] | 93.6% [91.3%, 95.7%] | 95.3% [93.3%, 97.0%] | 99.2% [98.3%, 100.0%] |
| Correct category on scams | 97.5% [95.2%, 99.5%] | 96.5% [93.8%, 98.6%] | – [–, –] | – [–, –] | 97.0% [94.5%, 99.0%] |
| Legit marked likely_scam (false alarm) | 0.8% [0.0%, 2.1%] | 0.8% [0.0%, 2.0%] | 13.1% [9.2%, 17.1%] | 9.3% [6.0%, 13.0%] | 1.5% [0.0%, 3.4%] |
| Legit marked not_sure | 10.3% [6.3%, 14.6%] | 74.3% [68.6%, 79.9%] | 51.6% [45.5%, 57.5%] | 54.6% [48.7%, 60.3%] | 7.2% [4.0%, 10.7%] |
| Legit marked looks_safe | 88.9% [84.5%, 93.0%] | 24.8% [19.2%, 30.6%] | 35.3% [29.4%, 41.8%] | 36.1% [30.2%, 42.1%] | 91.3% [87.5%, 94.9%] |
| Unparsed replies | 0.0% [0.0%, 0.9%] | 0.0% [0.0%, 0.9%] | 0.0% [0.0%, 0.9%] | 0.0% [0.0%, 0.9%] | 0.0% [0.0%, 0.9%] |

On legitimate items the current Ask HALT prompt (ask_halt__sonnet) answers not_sure 74.3% of the time. Under the primary mapping these count as false alarms, which is why its primary precision is lower than its strict precision.

## Precision, recall and F1 per scam type

One scam type against everything else (other scam types and legitimate items). An item counts as predicted type *c* when the verdict is flagged under the mapping **and** the model's category is *c*. Macro-F1 is the unweighted mean of the 9 per-type F1 scores. 95% CIs: bootstrap over items.

**Macro-F1**

| Mapping | improved__sonnet | ask_halt__sonnet | oob__sonnet | oob__gpt | improved__gpt |
|---|---|---|---|---|---|
| primary | 92.4% [89.3%, 95.1%] | 81.1% [77.3%, 84.2%] | n/a (no category) | n/a (no category) | 93.3% [90.2%, 95.8%] |
| strict | 97.1% [94.7%, 99.1%] | 96.1% [93.2%, 98.4%] | n/a (no category) | n/a (no category) | 96.1% [93.3%, 98.4%] |

**Primary mapping**: precision / recall / F1 [95% CI]

| Type | n | improved__sonnet | ask_halt__sonnet | oob__sonnet | oob__gpt | improved__gpt |
|---|---|---|---|---|---|---|
| bank_impostor † | 20 | 83.3% [66.7%–96.3%] / 100.0% [83.2%–100.0%] / 90.9% [80.0%–98.1%] | 82.2% [65.2%–95.8%] / 100.0% [83.2%–100.0%] / 90.2% [78.9%–97.9%] | n/a | n/a | 84.5% [68.0%–97.1%] / 100.0% [83.2%–100.0%] / 91.6% [81.0%–98.5%] |
| tech_support † | 17 | 85.0% [68.4%–100.0%] / 100.0% [80.5%–100.0%] / 91.9% [81.3%–100.0%] | 83.6% [66.7%–98.6%] / 100.0% [80.5%–100.0%] / 91.1% [80.0%–99.3%] | n/a | n/a | 94.4% [81.2%–100.0%] / 100.0% [80.5%–100.0%] / 97.1% [89.7%–100.0%] |
| grandparent † | 22 | 91.7% [79.2%–100.0%] / 100.0% [84.6%–100.0%] / 95.7% [88.4%–100.0%] | 91.7% [79.2%–100.0%] / 100.0% [84.6%–100.0%] / 95.7% [88.4%–100.0%] | n/a | n/a | 91.7% [79.2%–100.0%] / 100.0% [84.6%–100.0%] / 95.7% [88.4%–100.0%] |
| medicare † | 23 | 100.0% [85.2%–100.0%] / 100.0% [85.2%–100.0%] / 100.0% [100.0%–100.0%] | 92.0% [80.0%–100.0%] / 100.0% [85.2%–100.0%] / 95.8% [88.9%–100.0%] | n/a | n/a | 100.0% [85.2%–100.0%] / 100.0% [85.2%–100.0%] / 100.0% [100.0%–100.0%] |
| investment † | 23 | 95.8% [85.7%–100.0%] / 100.0% [85.2%–100.0%] / 97.9% [92.3%–100.0%] | 95.5% [84.2%–100.0%] / 91.3% [78.6%–100.0%] / 93.3% [84.8%–100.0%] | n/a | n/a | 100.0% [85.2%–100.0%] / 100.0% [85.2%–100.0%] / 100.0% [100.0%–100.0%] |
| romance † | 20 | 66.7% [49.3%–82.8%] / 100.0% [83.2%–100.0%] / 80.0% [66.0%–90.6%] | 48.0% [33.3%–63.0%] / 100.0% [83.2%–100.0%] / 64.9% [50.0%–77.3%] | n/a | n/a | 100.0% [79.4%–100.0%] / 80.0% [61.1%–95.5%] / 88.9% [75.9%–97.7%] |
| delivery † | 22 | 100.0% [84.6%–100.0%] / 100.0% [84.6%–100.0%] / 100.0% [100.0%–100.0%] | 81.5% [66.7%–95.2%] / 100.0% [84.6%–100.0%] / 89.8% [80.0%–97.6%] | n/a | n/a | 94.3% [83.0%–100.0%] / 100.0% [84.6%–100.0%] / 97.1% [90.7%–100.0%] |
| government_impostor † | 29 | 100.0% [86.3%–100.0%] / 86.2% [73.1%–97.4%] / 92.6% [84.4%–98.7%] | 78.9% [63.9%–92.3%] / 86.2% [73.1%–97.4%] / 82.4% [70.3%–91.8%] | n/a | n/a | 92.1% [82.2%–100.0%] / 94.3% [85.4%–100.0%] / 93.2% [85.7%–98.5%] |
| other † | 22 | 73.3% [56.5%–88.2%] / 95.5% [84.6%–100.0%] / 82.9% [70.0%–92.6%] | 15.5% [9.9%–21.7%] / 95.5% [84.6%–100.0%] / 26.7% [18.0%–35.6%] | n/a | n/a | 61.9% [46.5%–77.8%] / 98.5% [94.9%–100.0%] / 76.0% [63.0%–87.0%] |

**Strict mapping**: precision / recall / F1 [95% CI]

| Type | n | improved__sonnet | ask_halt__sonnet | oob__sonnet | oob__gpt | improved__gpt |
|---|---|---|---|---|---|---|
| bank_impostor † | 20 | 95.2% [84.0%–100.0%] / 100.0% [83.2%–100.0%] / 97.6% [91.3%–100.0%] | 93.7% [82.4%–100.0%] / 100.0% [83.2%–100.0%] / 96.8% [90.3%–100.0%] | n/a | n/a | 92.3% [80.3%–100.0%] / 100.0% [83.2%–100.0%] / 96.0% [89.1%–100.0%] |
| tech_support † | 17 | 85.0% [68.4%–100.0%] / 100.0% [80.5%–100.0%] / 91.9% [81.3%–100.0%] | 85.0% [68.4%–100.0%] / 100.0% [80.5%–100.0%] / 91.9% [81.3%–100.0%] | n/a | n/a | 94.4% [81.2%–100.0%] / 100.0% [80.5%–100.0%] / 97.1% [89.7%–100.0%] |
| grandparent † | 22 | 95.7% [85.0%–100.0%] / 100.0% [84.6%–100.0%] / 97.8% [91.9%–100.0%] | 95.7% [85.0%–100.0%] / 100.0% [84.6%–100.0%] / 97.8% [91.9%–100.0%] | n/a | n/a | 95.7% [85.0%–100.0%] / 100.0% [84.6%–100.0%] / 97.8% [91.9%–100.0%] |
| medicare † | 23 | 100.0% [85.2%–100.0%] / 100.0% [85.2%–100.0%] / 100.0% [100.0%–100.0%] | 100.0% [85.2%–100.0%] / 100.0% [85.2%–100.0%] / 100.0% [100.0%–100.0%] | n/a | n/a | 100.0% [85.2%–100.0%] / 100.0% [85.2%–100.0%] / 100.0% [100.0%–100.0%] |
| investment † | 23 | 95.8% [85.7%–100.0%] / 100.0% [85.2%–100.0%] / 97.9% [92.3%–100.0%] | 95.5% [84.2%–100.0%] / 91.3% [78.6%–100.0%] / 93.3% [84.8%–100.0%] | n/a | n/a | 100.0% [85.2%–100.0%] / 100.0% [85.2%–100.0%] / 100.0% [100.0%–100.0%] |
| romance † | 20 | 100.0% [83.2%–100.0%] / 100.0% [83.2%–100.0%] / 100.0% [100.0%–100.0%] | 90.9% [77.8%–100.0%] / 100.0% [83.2%–100.0%] / 95.2% [87.5%–100.0%] | n/a | n/a | 100.0% [79.4%–100.0%] / 80.0% [61.1%–95.5%] / 88.9% [75.9%–97.7%] |
| delivery † | 22 | 100.0% [84.6%–100.0%] / 100.0% [84.6%–100.0%] / 100.0% [100.0%–100.0%] | 100.0% [84.6%–100.0%] / 100.0% [84.6%–100.0%] / 100.0% [100.0%–100.0%] | n/a | n/a | 95.7% [85.2%–100.0%] / 100.0% [84.6%–100.0%] / 97.8% [92.0%–100.0%] |
| government_impostor † | 29 | 100.0% [86.3%–100.0%] / 86.2% [73.1%–97.4%] / 92.6% [84.4%–98.7%] | 100.0% [86.3%–100.0%] / 86.2% [73.1%–97.4%] / 92.6% [84.4%–98.7%] | n/a | n/a | 98.8% [95.8%–100.0%] / 94.3% [85.4%–100.0%] / 96.5% [91.3%–100.0%] |
| other † | 22 | 96.9% [89.5%–100.0%] / 95.5% [84.6%–100.0%] / 96.2% [89.1%–100.0%] | 98.4% [94.4%–100.0%] / 95.5% [84.6%–100.0%] / 96.9% [90.9%–100.0%] | n/a | n/a | 84.4% [68.6%–96.4%] / 98.5% [94.9%–100.0%] / 90.9% [80.8%–98.0%] |

## Differences from the comparison baseline (improved__sonnet), paired

| setup | metric | difference | 95% CI | ci_excludes_zero |
|---|---|---|---|---|
| ask_halt__sonnet | Scams marked looks_safe (critical miss) | 0.0% | [0.0%, 0.0%] | False |
| ask_halt__sonnet | Scam recall (likely_scam only) | 0.0% | [0.0%, 0.0%] | False |
| ask_halt__sonnet | F1 (likely_scam or not_sure) | -22.5% | [-26.1%, -18.9%] | True |
| ask_halt__sonnet | Legit marked likely_scam (false alarm) | 0.0% | [-0.5%, 0.5%] | False |
| ask_halt__sonnet | Legit marked not_sure | 64.1% | [57.3%, 70.5%] | True |
| oob__sonnet | Scams marked looks_safe (critical miss) | 0.0% | [0.0%, 0.0%] | False |
| oob__sonnet | Scam recall (likely_scam only) | -0.2% | [-0.5%, 0.0%] | False |
| oob__sonnet | F1 (likely_scam or not_sure) | -19.6% | [-23.0%, -16.1%] | True |
| oob__sonnet | Legit marked likely_scam (false alarm) | 12.3% | [8.5%, 16.4%] | True |
| oob__sonnet | Legit marked not_sure | 41.3% | [33.7%, 48.8%] | True |
| oob__gpt | Scams marked looks_safe (critical miss) | 0.0% | [0.0%, 0.0%] | False |
| oob__gpt | Scam recall (likely_scam only) | -0.3% | [-1.1%, 0.0%] | False |
| oob__gpt | F1 (likely_scam or not_sure) | -19.3% | [-22.7%, -15.9%] | True |
| oob__gpt | Legit marked likely_scam (false alarm) | 8.5% | [5.4%, 12.1%] | True |
| oob__gpt | Legit marked not_sure | 44.3% | [37.2%, 51.1%] | True |
| improved__gpt | Scams marked looks_safe (critical miss) | 0.0% | [0.0%, 0.0%] | False |
| improved__gpt | Scam recall (likely_scam only) | 0.0% | [0.0%, 0.0%] | False |
| improved__gpt | F1 (likely_scam or not_sure) | 1.1% | [-0.7%, 3.1%] | False |
| improved__gpt | Legit marked likely_scam (false alarm) | 0.7% | [0.0%, 1.9%] | False |
| improved__gpt | Legit marked not_sure | -3.1% | [-7.4%, 1.0%] | False |

## Misses by scam category

Rate of scams marked **looks_safe** (critical miss), per category. Categories with fewer than 30 items are marked † and do not support category-level conclusions.

| Category | n | improved__sonnet | ask_halt__sonnet | oob__sonnet | oob__gpt | improved__gpt |
|---|---|---|---|---|---|---|
| bank_impostor † | 20 | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] |
| tech_support † | 17 | 0.0% [0.0%, 19.5%] | 0.0% [0.0%, 19.5%] | 0.0% [0.0%, 19.5%] | 0.0% [0.0%, 19.5%] | 0.0% [0.0%, 19.5%] |
| grandparent † | 22 | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] |
| medicare † | 23 | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] |
| investment † | 23 | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] |
| romance † | 20 | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] |
| delivery † | 22 | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] |
| government_impostor † | 29 | 0.0% [0.0%, 11.9%] | 0.0% [0.0%, 11.9%] | 0.0% [0.0%, 11.9%] | 0.0% [0.0%, 11.9%] | 0.0% [0.0%, 11.9%] |
| other † | 22 | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] |

Rate of scams **not** marked likely_scam (strict miss: not_sure, looks_safe or unreadable), per category.

| Category | n | improved__sonnet | ask_halt__sonnet | oob__sonnet | oob__gpt | improved__gpt |
|---|---|---|---|---|---|---|
| bank_impostor † | 20 | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] |
| tech_support † | 17 | 0.0% [0.0%, 19.5%] | 0.0% [0.0%, 19.5%] | 0.0% [0.0%, 19.5%] | 0.0% [0.0%, 19.5%] | 0.0% [0.0%, 19.5%] |
| grandparent † | 22 | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] |
| medicare † | 23 | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] |
| investment † | 23 | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] | 0.0% [0.0%, 14.8%] |
| romance † | 20 | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] | 0.0% [0.0%, 16.8%] |
| delivery † | 22 | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 1.5% [0.0%, 5.0%] | 3.0% [0.0%, 10.0%] | 0.0% [0.0%, 15.4%] |
| government_impostor † | 29 | 0.0% [0.0%, 11.9%] | 0.0% [0.0%, 11.9%] | 0.0% [0.0%, 11.9%] | 0.0% [0.0%, 11.9%] | 0.0% [0.0%, 11.9%] |
| other † | 22 | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] | 0.0% [0.0%, 15.4%] |

## By provenance, mode and hard negatives

See tables/by_provenance_mode_hardneg.csv.

## Agreement between the two labeling passes (test split): two independent human labelers with adjudication

| scope | n_items | raw_agreement | cohen_kappa | ci_low | ci_high |
|---|---|---|---|---|---|
| scam / legit / uncertain | 404 | 98.0% | 0.961 | 0.932 | 0.985 |
| label + category (11 classes) | 404 | 96.8% | 0.955 | 0.930 | 0.979 |
| category, items both call scam | 194 | 97.4% | 0.971 | 0.942 | 0.994 |
| category bank_impostor (one-vs-rest) | 404 | 99.0% | 0.900 | 0.779 | 0.977 |
| category tech_support (one-vs-rest) | 404 | 99.3% | 0.915 | 0.802 | 1.000 |
| category grandparent (one-vs-rest) | 404 | 100.0% | 1.000 | 1.000 | 1.000 |
| category medicare (one-vs-rest) | 404 | 99.8% | 0.976 | 0.915 | 1.000 |
| category investment (one-vs-rest) | 404 | 99.8% | 0.976 | 0.919 | 1.000 |
| category romance (one-vs-rest) | 404 | 100.0% | 1.000 | 1.000 | 1.000 |
| category delivery (one-vs-rest) | 404 | 99.8% | 0.975 | 0.915 | 1.000 |
| category government_impostor (one-vs-rest) | 404 | 98.8% | 0.902 | 0.805 | 0.976 |
| category other (one-vs-rest) | 404 | 99.5% | 0.952 | 0.870 | 1.000 |

## What these data cannot support

- Differences smaller than the CI widths above; per-category claims for categories marked † (n < 30).
- Legitimate-item results for mode 'call': only 7 legitimate item(s) (vs 92 scams), so scam and legitimate items differ in form as well as content; a model could partly separate them by style. Compare setups within a mode, not across modes.
- Legitimate-item results for mode 'payment': only 2 legitimate item(s) (vs 27 scams), so scam and legitimate items differ in form as well as content; a model could partly separate them by style. Compare setups within a mode, not across modes.
- Generalisation beyond English text messages, call and payment descriptions of the kinds in the benchmark.
- Ask HALT's keyword-checker signals were not reproduced (docs/DEVIATIONS.md, D2).
## Sensitivity: without the items based on public comments

19 items in this split were written from or copied from public comments under FTC pages, not from agency text (marked CORRECTED in the dataset). With them left out, the same replies were scored again (tables/sensitivity_without_comment_based_items.csv).

No headline metric moved by 2 percentage points or more.

## Judge check: where the judge and the humans differ

Verdict shares on the 150 sampled out-of-the-box replies, by the item's gold label (tables/judge_vs_humans_by_gold_test.csv).

| gold | rater | n | likely_scam | not_sure | looks_safe |
|---|---|---|---|---|---|
| legit | L1 | 78 | 3.8% | 61.5% | 34.6% |
| legit | L2 | 78 | 2.6% | 67.9% | 29.5% |
| legit | judge | 78 | 14.1% | 59.0% | 26.9% |
| scam | L1 | 71 | 97.2% | 2.8% | 0.0% |
| scam | L2 | 71 | 97.2% | 2.8% | 0.0% |
| scam | judge | 71 | 100.0% | 0.0% | 0.0% |

On replies to legitimate items the judge reads 14.1% as likely_scam where the humans read 2.6%–3.8%, and 26.9% as looks_safe where the humans read 29.5%–34.6%. The judge is therefore stricter than the humans: the out-of-the-box rate of legitimate items marked likely_scam is overstated and should not be cited on its own, and their looks_safe rate (which drives primary precision and F1) is slightly understated. The direction of the main comparison is not affected.
