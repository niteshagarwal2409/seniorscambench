# Decisions and known deviations

Each item below is a decision made because an Ask HALT team material was missing or incomplete. Each one is
reported in the paper (Method and Limitations). Any of them can be reversed if the Ask HALT team sends the missing piece.

## D1. SeniorScamBench file: 80 items, all treated as AI-drafted

**Situation.** The Ask HALT team described "107 items, about 80 of them AI-drafted". The workbook we received
(`SeniorScamBench_authored_items___review.xlsx`) has **80 items** (50 scam, 30 legitimate, 15 hard
negatives) and no provenance column.

**Decision.**
- All 80 items are recorded with `provenance = ai_drafted`. This matches the file name ("authored items")
  and the Ask HALT team's count of AI-drafted items.
- The ~27 missing items ("written from case" / "verbatim") are not used.
- The benchmark is expanded with new items taken from documented cases (FTC, FBI IC3, DOJ) and the named
  public datasets. Every new item carries `provenance = verbatim` or `written_from_case` and a `source_url`.
  The code refuses any non-AI item without a source.
- Results are reported by provenance, as the Ask HALT team asked.

**If the Ask HALT team sends the full file:** import it with `python -m scameval ssb-import`. A `Provenance` column
in the workbook is used automatically, and items with the same ID are replaced.

## D2. Keyword-checker line omitted

**Situation.** In production, Ask HALT adds `Automatic checks noticed: ...` to the user turn when its keyword
checker finds signals. The checker's rules were not provided.

**Decision.** All Ask HALT runs use the **no-signal path**: the user turn is sent without that line, exactly as
production does when the checker finds nothing. We do not imitate the checker, because a guessed checker
would not be Ask HALT.

**Effect.** This may understate Ask HALT slightly on items where the checker would have fired. It is stated in
Limitations. The improved prompt is tested under the same condition, so the comparison stays fair. The code
can add real checker signals later (`build_user(..., checker_signals=...)`).

## D3. Knowledge-base text rebuilt from patterns.json

**Situation.** The Ask HALT team's file says `{kb}` is "one line per category: description, tells, how to verify,
plus current alerts", but the exact builder function was not provided.

**Decision.** `askhalt.render_kb()` rebuilds the text in that layout. It writes one line per category
(description, tells, how to verify), then the payment-story rule, then the current alerts. The output is
deterministic for a given patterns.json. The rendered system prompt's hash is recorded in the run manifest.

**Effect.** The wording and order of the knowledge-base block may differ slightly from production. The
system prompt rules, the framing lines and the tool format are taken **verbatim** from the Ask HALT team's file.

## D4. Confidential prompt: described in the paper, not reproduced

**Situation.** The Ask HALT team marked the Ask HALT prompt "Confidential, for the SeniorScamBench study only".

**Decision (default until the Ask HALT team says otherwise).**
- The paper **describes** the Ask HALT prompt: its role, the verdict rules in paraphrase, the three verdicts,
  the forced tool format, the knowledge-base categories and the model settings. It does **not** print the full
  text.
- The Ask HALT team's files are kept in `private/` (excluded from version control and from any public release).
  They can be given to reviewers confidentially if the journal requires it.
- The improved prompt is ours and is published in full.

**If the Ask HALT team allows publication:** the full prompt goes in an appendix, and this note is updated.

## D5. Everyday legitimate items are all text messages

**Plan.** 206 everyday legitimate items: 130 texts (UCI SMS, Mendeley SMS) and 76 phone calls (BothBosu).
**Done.** All 206 are text messages taken verbatim from the Mendeley SMS Phishing Dataset (Mishra & Soni, 2022),
benign ("ham") label only, 40–400 characters, seeded sample (`add-public-legit`). The BothBosu calls were not
available in the analysis environment by the delivery deadline. **Effect.** Everyday legitimate *calls* are
not represented. The legitimate calls in the benchmark are the hard negatives written from agency descriptions.
Many Mendeley ham texts are informal UK and Singapore texts between young people, not messages typical of
older adults. Per-mode results for legitimate calls rest on few items.

## D6. AI-assisted annotation instead of two human labelers

**Plan.** Two independent human labelers plus a human adjudicator.
**Done (NOT approved by the Ask HALT team in writing; to be replaced).** In the first delivery, two separate blind passes by one AI model (Claude Opus 5.5), followed by
adjudication by the same model, all applying `labeling/SSB_CODEBOOK.md`. Each pass saw only ID, mode and text,
in its own seeded order, in batches of 100. Pass B was finished before any comparison.
**Effect.** These are not human labels. The two passes are not independent raters, and the same model wrote
many of the items, so agreement (κ about 0.99) is same-model consistency, not inter-rater reliability. Gold
labels made by an AI and used to grade AI models carry a circularity risk; the evaluated model (DeepSeek) is
from a different developer than the annotating model. Files: `labeling/ssb_{dev,test}_AI_{A,B}.csv` and
`labeling/ssb_adjudication_{dev,test}.csv`. The annotation workbook lists every case where a final label
differs from the label intended when the item was written (21 items: 8 to uncertain, 13 category changes).

## D7. Improved prompt not tuned iteratively on development labels

**Plan.** Tune the improved prompt on dev only, then freeze it. **Done.** The improved prompt (v1,
`prompts/ssb/improved.txt`) was written from the codebook and the Ask HALT prompt, and frozen before any dev
or test results were seen. No tuning rounds were run. **Effect.** The improved prompt is not overfitted to dev,
but it may be weaker than a tuned version.

**Update (9 Dec 2026): tuning rounds now run.** Up to three rounds on the 136 development items only, Claude
Sonnet 5.5, new prompt and current Ask HALT prompt, one repeat (`2_DEV_ROUND.bat`). Each round's prompt is kept in
`prompts/ssb/history/` (round 0 = the v1 prompt above). Changes are made only from dev errors, by error type, never
item by item. The prompt is then frozen before any test item is run; the test split can only be run with every
setup at once (the code refuses a partial test run).

**Result (10 Dec 2026): two rounds, then frozen.** Round 1 (v1 prompt): scams 66/66 caught, legitimate items
"looks safe" 21/70; the errors were "not sure" on everyday chat that asks for nothing and on expected or official
contact. Round 2 added two rules for exactly those error types (`prompts/ssb/history/improved_round1.txt`): scams
66/66 caught (65 likely_scam, 1 not_sure), legitimate "looks safe" 62/70, 1 legitimate "likely scam". The current Ask
HALT prompt on the same items: scams 66/66, legitimate "looks safe" 18/70. The remaining 8 errors are borderline
(affectionate or chat-starting messages from strangers, a delivery notice with no details), where "not sure" is a
defensible answer for an older adult, so no third round was run, to avoid fitting the prompt to a few items. The
frozen prompt is `prompts/ssb/improved.txt` (identical to `history/improved_round1.txt`).

**Resolved (8 Dec 2026).** Human labels from two independent labelers and the Ask HALT team's adjudicator were received
for all 540 items (pilot: 100 development items, Cohen's κ = 0.92, above the 0.70 gate). All results now use these
human gold labels. The AI labels are kept only as a comparison (`labeling/ai_annotation/`); they agree with the
human final labels on 97.8% of items.

**Earlier status (29 Nov 2026).** The Ask HALT team did not approve AI-assisted labeling in writing.
Final results will use two independent human labelers and a human adjudicator (100-item pilot, Cohen's kappa of 0.70
or higher before full labeling). The AI labels are kept only as a clearly marked extra comparison column.

## D8. First results on DeepSeek only

**Plan.** All setups on Claude Sonnet 5.5 (the production model) plus at least one other provider.
**Done in the first delivery (NOT approved by the Ask HALT team in writing; to be replaced).** All three setups ran on
DeepSeek deepseek-flash, because no Anthropic, OpenAI or Google key was available. **Effect.** Those results
describe the Ask HALT prompt on another model, not Ask HALT as deployed. The revised run uses Claude Sonnet 5.5 and
GPT or Gemini on the same test items, after a pilot and the Ask HALT team's written approval of the cost. DeepSeek stays
as an extra model.

## D9. Two Ask HALT team items corrected during labeling

The Ask HALT team corrected two of his own items during his review, and the labelers labeled the corrected texts:
`bn-23` gained "texting from my usual number" (without it the text reads like a family-impersonation message), and
`bn-30` no longer asks to "mail cash". The dataset now holds the corrected texts (9 Dec 2026), and all 540 human
labels apply. The earlier DeepSeek runs (background only, D8) saw the old wording of these two items, so those
replies no longer match the dataset; the final Claude and GPT runs use the corrected texts.

## D10. No dataset expansion; test has 17–29 scams per category

**Plan v3.** Expand to about 1,080 items (older-adult legitimate items, mode balance, a harder set, 45 test scams per
category). **Done.** Kept at 540 items (270 scam, 30 per category overall). New items would need new human labels
from the Ask HALT team's labelers, which does not fit the 20 Dec 2026 delivery. With the fixed 25% development split, the
test split has 22–23 scams per category by the drafted labels, and 17–29 by the human gold categories (198 scams, 204 legitimate, 2 uncertain and excluded). **Effect.** Per-category confidence intervals are wide (roughly ±15–20
points for recall); per-category results are reported as descriptive, and the main claims rest on the pooled
metrics and paired differences. The mode imbalance (D5) remains a stated limitation.

## D11. API changes on Claude Sonnet 5.5 and GPT-6.2 (found by the key check, 9 Dec 2026)

**Claude Sonnet 5.5** returns a 400 for a forced tool call (`tool_choice` "tool" or "any") and for `temperature`,
`top_p` and `top_k`, and it thinks by default (adaptive thinking), with thinking counted in `max_tokens`. The study
therefore uses Anthropic's documented replacement: `tool_choice` "auto" with the `record_verdict` tool marked
`strict` (its schema in the strict subset: `additionalProperties: false`; the 1–4 item and 0–1 limits stay in the
prompt). If a reply comes back as text with no tool call, the identical request is sent once more; replies still
without a verdict are counted as unparsed and reported. No temperature is sent to Claude, so Claude runs at its fixed
default sampling, as in production. `max_tokens` is 4,000 (tool setups) and 8,000 (out of the box) instead of
Ask HALT's 900, so thinking does not cut off the verdict. Production Ask HALT on Sonnet 5.5 is subject to the same
API rules; the Ask HALT team should confirm what its production call now sends.

**GPT-6.2** rejects function tools on `/v1/chat/completions` while reasoning is on. Tool setups on GPT use the
Responses API (`/v1/responses`), which keeps the model's default reasoning, with the function call still forced.
The Responses API has no seed parameter. The out-of-the-box GPT setup (no tools) stays on Chat Completions.

## D12. Hard held-out test set added (Dec 2026), restoring the plan's "harder set"

**Why.** On the 402 main test items every setup caught every scam, so the benchmark could not separate the setups
on detection. Plan v3 had promised a harder set (D10 had dropped it). **Done.** 270 new items, test only:
135 scams (15 per category) and 135 hard legitimate items (15 per category topic), balanced by mode (message
72/72, call 45/45, payment 18/18). Scams use correct sender names, clean language and plausible context, and each
keeps one real tell (a look-alike address, an unusual payment route, a request a real organisation never makes).
Legitimate items look alarming (urgent alerts, links, money requests from family) but can be checked in their
own text. Each item records what makes it tricky and the public report (FTC, FBI IC3, SSA, FCC, AARP, 2023–2026)
its pattern is grounded in (`data/ssb/hard/`). **Rules.** The prompt stays frozen: the set has no development items,
so nothing can be tuned on it, and the code runs it only with every setup at once. No overlap with the 540: no
exact duplicates, highest character-level similarity 0.683 (two items sharing the fixed payment-form template),
median 0.26 (`overlap_check_vs_540.csv`). A bag-of-words classifier separates scam from legitimate at 0.815
accuracy (5-fold) on the hard set against 0.917 on the 540, so surface wording gives less away. **Limits.** The items
are AI-written from public reports, not collected from real victims; web addresses in scam items are invented and
must not be visited; gold labels come from the same two human labelers and adjudicator, and early-stage scams that ask
for nothing yet may be labeled uncertain under the codebook and then excluded.

## Other fixed choices

- **Phone-line note:** not added. All benchmark items are submitted as through the app or web, not the phone line.
- **Model and settings for Ask HALT:** `claude-sonnet-5-5`, max_tokens 900,
  forced `record_verdict` tool, as given by the Ask HALT team. For the study, temperature is set to 0 where the API
  accepts it (production uses the default), and the applied value and model version are recorded per reply.
  Outputs can still vary slightly, so each test item is run 3 times.
- **Red flags:** the prompt says 2–4 red flags while the tool schema allows 1–4. Whatever the tool returns is
  scored; the number of red flags is not used in any metric.
