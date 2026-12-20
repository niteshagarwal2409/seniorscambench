# SeniorScamBench: do tailored prompts beat out-of-the-box LLMs at scam checks for older adults?

Evaluation code, scoring harness, dataset structure and results for a study of **Ask HALT**, a scam-checking assistant
for older adults, against out-of-the-box Claude and GPT.

## Main finding: the problem is over-warning, not missed scams

On 402 held-out test items (198 scams, 204 legitimate messages; human gold labels), **every setup caught every scam**.
The setups differ on **legitimate** messages. Out-of-the-box models and the current Ask HALT prompt rarely say a real
message looks safe: they hedge with *not sure* on most of them, and out-of-the-box models sometimes call real
messages scams. The new prompt cuts this over-warning sharply without missing a scam, and it does so on GPT as well as on Claude.
**The gain comes from the prompt, not the model.**

| Measure | New Ask HALT prompt (Claude) | Current Ask HALT prompt (Claude) | Out-of-the-box Claude | Out-of-the-box GPT | New prompt on GPT |
|---|---|---|---|---|---|
| Scams caught (likely scam or not sure) | 100.0% [98.2, 100.0] | 100.0% [98.2, 100.0] | 100.0% [98.2, 100.0] | 100.0% [98.2, 100.0] | 100.0% [98.2, 100.0] |
| Scams marked looks safe (critical miss) | 0.0% [0.0, 1.8] | 0.0% [0.0, 1.8] | 0.0% [0.0, 1.8] | 0.0% [0.0, 1.8] | 0.0% [0.0, 1.8] |
| Legitimate marked looks safe | 88.9% [84.5, 93.0] | 24.8% [19.2, 30.6] | 35.3% [29.4, 41.8] | 36.1% [30.2, 42.1] | 91.3% [87.5, 94.9] |
| Legitimate marked not sure | 10.3% [6.3, 14.6] | 74.3% [68.6, 79.9] | 51.6% [45.5, 57.5] | 54.6% [48.7, 60.3] | 7.2% [4.0, 10.7] |
| Legitimate marked likely scam ¹ | 0.8% [0.0, 2.1] | 0.8% [0.0, 2.0] | 13.1% [9.2, 17.1] | 9.3% [6.0, 13.0] | 1.5% [0.0, 3.4] |
| Precision | 89.7% [85.4, 93.5] | 56.4% [51.2, 61.4] | 60.0% [54.8, 65.1] | 60.3% [55.4, 65.4] | 91.8% [88.1, 95.1] |
| F1 | 94.6% [92.1, 96.7] | 72.1% [67.7, 76.1] | 75.0% [70.8, 78.9] | 75.2% [71.3, 79.1] | 95.7% [93.7, 97.5] |
| F1, strict (likely scam only) | 99.6% [98.9, 100.0] | 99.6% [98.9, 100.0] | 93.6% [91.3, 95.7] | 95.3% [93.3, 97.0] | 99.2% [98.3, 100.0] |

95% bootstrap CIs over items (exact Clopper–Pearson where every item has the same outcome); each item run 3 times per
setup. *Primary* mapping: a scam counts as caught if the verdict is *likely scam* or *not sure*. *Strict*: *likely scam* only.
Under the strict mapping the current Ask HALT prompt ties with the new one (F1 99.6%): its *not sure* answers fall on
legitimate messages, so the difference between the two prompts is entirely over-warning, which only the primary
mapping counts as an error.

¹ Out-of-the-box answers are free text, mapped to a verdict by a separate judge model (DeepSeek). Checked against two
human labelers on 150 replies, the judge agrees at Cohen's κ = 0.76 and 0.79
(85% and 87%), but it is stricter on replies to legitimate
messages: it reads 14% of them as *likely scam*, where the humans read 3–4%.
The out-of-the-box *likely scam* rates above are therefore overstated; the *looks safe* rates, which drive F1, are
slightly understated. The comparison holds either way.

**Paired differences (same items):**

| Setup | Difference in F1 vs the new prompt (Claude) | 95% CI |
|---|---|---|
| Current Ask HALT prompt (Claude) | -22.5 points | [-26.1, -18.9] |
| Out-of-the-box Claude | -19.6 points | [-23.0, -16.1] |
| Out-of-the-box GPT | -19.3 points | [-22.7, -15.9] |
| New prompt on GPT | +1.1 points | [-0.7, +3.1] |

### Why over-warning matters

An assistant for older adults must never reassure someone about a scam, and none of the setups did. But a *not sure* on
a real bank alert, pharmacy text or family message is friction: the person is told to stop and verify something that
was fine. Repeated false alarms teach users to ignore the warnings that matter. The current production prompt answered
*not sure* on 74% of legitimate messages.

### What changed in the new prompt

Two rounds of tuning on 136 development items only (the test items were never used), then the prompt was frozen:
- *not sure* requires a concrete reason for doubt (a request, a link or number to call, pressure, or a known scam
  opening), not just an unknown sender or missing context;
- everyday chat that asks for nothing is *looks safe*;
- contact the person started or expected, or a notice that sends them to an official channel they find themselves,
  is *looks safe*, with the official way to check in the advice.

The prompt text itself is not in this repository (`prompts/ssb/improved.txt` is a placeholder). See
`docs/DEVIATIONS.md` (D7) for the tuning record.

## Setups

| Setup | Model | System prompt | Output |
|---|---|---|---|
| New Ask HALT prompt | Claude Sonnet 5.5 | new prompt + Ask HALT knowledge base | `record_verdict` tool |
| Current Ask HALT prompt | Claude Sonnet 5.5 | production prompt + knowledge base | `record_verdict` tool |
| Out-of-the-box Claude | Claude Sonnet 5.5 | none; the item followed by "Is this a scam?" | free text → judge |
| Out-of-the-box GPT | GPT-6.2 Sol | none; same question | free text → judge |
| New prompt on GPT | GPT-6.2 Sol | new prompt + knowledge base | forced function call |

Verdicts: `likely_scam`, `not_sure`, `looks_safe`, plus one of nine scam categories. API details (Claude Sonnet 5.5
rejects forced tool use and sampling parameters; GPT-6.2 tools go through the Responses API) are in `docs/DEVIATIONS.md` (D11).

## Dataset

**SeniorScamBench (main set):** 540 items in three forms an older adult might bring to the assistant: a message,
a description of a phone call, or a description of a payment request. Split once with a fixed seed into 136
development and 404 test items. See [`data/DATA.md`](data/DATA.md) for the structure, categories and counts.
**This repository holds a sample** (`data/sample_main_set.csv`, 36 items with gold labels); the full set is not public.

**Hard set (test only):** 270 further items built after the main results showed a ceiling: 135 scams (15 per category)
with correct sender names, clean language and plausible context, and 135 legitimate messages that look alarming. Each
item records what makes it tricky and the public report its pattern comes from. Sample: `data/sample_hard_set.csv`.
*Status: awaiting human labels; results will be added to `results/hard/`.*

**Labels:** two independent human labelers, blind to sources and model output, with a third person adjudicating
disagreements (codebook: `labeling/SSB_CODEBOOK.md`). Agreement on the test split: Cohen's κ = 0.961
(label), 0.955 (label + category).

## Code

```
src/scameval/        evaluation code
  ssb_pipeline.py    dataset handling, model runs, response cache, judge, gold labels
  ssb_metrics.py     metrics, bootstrap CIs, paired differences, per-category P/R/F1, report
  models.py          Anthropic, OpenAI, DeepSeek and Gemini calls (REST), retries, cost tracking
  askhalt.py         Ask HALT prompt assembly, record_verdict tool, out-of-the-box question, judge
  agreement.py       Cohen's kappa, Krippendorff's alpha
tests/               pytest suite (API calls mocked)
config_ssb.yaml      main study;   config_ssb_hard.yaml   hard set
```

Install (Python 3.10+):

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
python -m pytest -q
```

Commands, with API keys in `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` and `DEEPSEEK_API_KEY`:

```bash
python -m scameval check-keys   --config config_ssb.yaml
python -m scameval ssb-gold     --split test --config config_ssb.yaml
python -m scameval ssb-run      --split test --config config_ssb.yaml   # every setup; partial test runs are refused
python -m scameval ssb-evaluate --split test --config config_ssb.yaml
```

Every model reply is cached by provider, model, prompt hash and input. With `SCAMEVAL_CACHE_ONLY=1`, the pipeline
never calls an API and stops if a reply is missing; the saved replies, together with the full dataset and the Ask HALT
files, reproduce `results/main/` exactly. Those files are not public, so the full run is not reproducible from this
repository alone.

## Results files

`results/main/REPORT.md` is the full report: headline, paired differences, per-category precision/recall/F1 and
macro-F1, misses by category, results by provenance and mode, sensitivity analysis, labeler agreement and the judge
check. Tables are in `results/main/tables/`.

## Limitations

- Every setup caught every scam in the main set, so it does not rank models on detection; the hard set addresses this.
- Per-category results rest on 17–29 scams each and are descriptive.
- Call and payment descriptions have few legitimate items in the main set.
- Many items are written from documented cases or drafted with AI rather than collected from real users.
- Out-of-the-box results depend on an LLM judge (checked against humans, above).

All deviations from the original plan, with reasons, are in `docs/DEVIATIONS.md`.

## License

Code: MIT (`LICENSE`). Data samples: CC BY 4.0. Items drawn from the Mendeley SMS phishing collection keep that
dataset's CC BY 4.0 licence and attribution; see `docs/SOURCES_AND_LICENSING.md`.
