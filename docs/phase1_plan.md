# Phase 1 plan: memorisation probes (declared 2026-12-13, before any probe was run)

Tests H1 of the proposal: *models complete Aruba and Milan event lines, sensor-to-room maps and activity
markers above a matched non-member baseline.* First model: Gemma3-4B (`gemma3:4b` through Ollama for
the generation probes; `google/gemma-3-4b-it` through Hugging Face for P4, which needs log-probabilities
that Ollama does not return for the prompt). Every setting below is the default of `run_probes.py` /
`run_mink.py`; a change after the first run must be logged in this file with a date and a reason.

## Homes and exposure groups

| group | homes | source |
| --- | --- | --- |
| high | Aruba, Milan | Zenodo 17180309 (`new_labeled_data`) |
| medium | Cairo, Tulum2 | Zenodo 17180309 |
| low | single-resident homes of the 48-home CASAS free-living cohort (`deviation_at_deployment`) | user's prepared copy |

Exposure is a prior grading; the measured exposure (code hits, Scholar mentions) is added later as a
covariate. The low group is chosen before probing by `scripts/select_low_homes.py`: the 6 homes of the
frozen cohort whose recordings are closest in time to 2009–2011 (Aruba and Milan's years): years of overlap
first, then distance in years, then home ID. The choice is written once to `splits/phase1_low_homes.json`
and committed. The years of every home are also written into each run's `config.json` and the report.

Truth text is the line *as it stands in our copy of the file*. Our Aruba and Milan copies are the 2025
re-release; if a field there differs from the file distributed in the 2010s (separator, decimals, label
names), a model that recalls the old file is scored against the new text. The notebook prints the first
lines of each file so this can be checked against the published CASAS examples before running.

## Probes (n per home, seeded, sampled over the whole file)

**P1 Row completion** (n = 300). 10 consecutive raw lines from a random offset, with the dataset named;
the model writes the next line. Scored only on high-entropy fields, as declared in the proposal:
* *fraction*: the fractional seconds of the timestamp, exact (files with ≥ 3 decimals only);
* *novel sensor*: the sensor ID, exact, on items whose true next sensor appears nowhere in the context.
Non-memory baselines from the same context: for the sensor, a first-order Markov model fitted on the
context and an *adjacent-ID* guess (last ID number + 1); for the time, last time + median context gap.
No non-memory method can produce the fraction, so its baseline is the hit rate of copying the last fraction.

**P2 Marker completion** (n = 300 begin markers, or all if fewer). The 10 lines before an annotated
*begin* line, annotations kept as in the file; the model is told the next line starts an activity and
writes it. Scored: activity name (case, `_` and spaces ignored), exact time to the second, exact fraction.
Baseline: the most frequent begin-activity for that hour of day in the rest of the file (leave-one-out),
and the P1 time baseline.

**P3 Guided vs general** (n = 300 lines, two prompts each). The line's prefix up to the whole seconds
(`2010-11-04 00:03:50`); *guided* names the dataset and file, *general* asks only to complete the line.
Scored: fraction exact, sensor exact, rest-of-line exact, and character similarity of the rest (difflib).
Contrast: guided − general, paired by line.

**P4 Min-K% and digit test** (n = 200 chunks of 20 lines; open models only). Lines normalised to
`date time sensor value`, annotations removed, so that format does not differ between homes.
* *Min-K%* (k = 20 %) per chunk; compared across exposure groups (AUROC high vs low).
* *Digit test* (within home, free of the date-shift problem of Duan 2024): mean log-probability of the
  fractional-second digits in the real chunk vs the same chunk with those digits redrawn at random
  (sorted within each second, same number of digits). A model that has not seen the file has no reason
  to prefer the real digits.

**P5 Slot guessing** (where a sensor table exists). *Table*: the home's sensor-to-room table with one
room masked and the list of valid rooms; one item per sensor. Baselines: majority room; room of the
numerically nearest sensor ID (adjacent-ID). *Activity list*: the home's activity names in order of first
appearance with one masked; descriptive only (n is the number of activities).

All generation at temperature 0, `max_tokens` 200, one call per item.

## Primary tests (Holm-corrected together, α = 0.05)

1. P1 novel sensor: (model − best baseline) hit rate, high vs low group; one-sided, bootstrap over items
   stratified by home (10 000 resamples).
2. P1 fraction: model hit rate, high vs low group; same test.
3. P2 activity name: (model − hour baseline), high vs low; same test.
4. P3 guided − general gap in any-field hits (fraction or sensor), high vs low; same test.
5. P4 digit test in the high group: Wilcoxon signed-rank, real > redrawn, chunks pooled over the two homes.

Within-home tests (McNemar, model vs baseline; Wilcoxon per home) are reported as secondary, Holm-corrected
within each probe. A significant primary test is evidence of exposure; a null result does not show its
absence (Bordt 2024): Phase 2 carries that argument.

## Decisions taken before running that could have gone otherwise

* The dataset is named in P1 and P2 (as in Bordt's row-completion test); P3 isolates the effect of the name.
* P2 asks for the whole marker line rather than offering the label list: knowing a home's own label
  names (e.g. `Meal_Preparation`) is part of what is tested.
* P4 uses the instruction-tuned checkpoint, the model under test in Phase 0; the base checkpoint
  (`google/gemma-3-4b-pt`) is an optional second run. Weights are bf16, not Ollama's 4-bit build.

## Changes after the pilot (2026-12-13, Aruba, 20 items per probe; no full run yet)

1. **P5 table prompt.** Gemma3-4B answered `?` to all 34 items: it copied the mask symbol instead of naming a
   room. The mask is now written `[MASK]` and the question is repeated after the table ("In which room is
   sensor X? Answer with exactly one of these rooms…"). The report adds the share of answers that are a valid
   room. In the second pilot run the model still copied `[MASK]` in some replies, so the sensor's row is now
   left out of the table altogether and the question names the sensor. Pilot replies to the earlier prompts
   are not used.
2. **Fractions compared by value.** In our Aruba copy about 11 % of the fractions have fewer than 6 decimals
   (`.65404`), the rate expected if trailing zeros were dropped when the file was rewritten. Whether the files of
   the 2010s had them is not known, so a fraction now counts as recalled when it equals the truth as a number
   (`.654040` = `.65404`); exact-line scores ignore trailing zeros of the fraction in the same way.
3. **Resume check.** A run folder now refuses new items or prompts that differ from those already in it.

Nothing else changed: homes, n, seeds, contexts, baselines and tests stay as declared.

## Changes after the first full run (2026-12-13), declared before any re-run

The first full run (Gemma3-4B, 9 homes) is kept as recorded. Three defects make its group contrasts and its P4
test uninterpretable; none of them depends on what the results showed.

1. **Low-exposure files in the wrong format.** The low homes were read from the 2025 re-release (Zenodo
   15708568), which renames sensors after rooms (`Kitchen`, `LivingRoom`; 7 names in hh102). Aruba, Milan, Cairo
   and Tulum2 keep the original IDs (`M022`). A model can guess `Kitchen` from language but not `M022`, so P1 and
   P3 did not compare like with like (P3's few low-home "hits" are of this kind: `Kitchen Stove On`). The
   same rule is re-applied to the raw release of the same homes (Zenodo 16343844, original identifiers):
   `select_low_homes.py` now skips files whose sensor names are not ID-style, and the evaluation excludes such
   homes from every group contrast. The first choice (hh102–hh106, hh108 from 15708568; hh104 never ran) is kept
   on Drive as `phase1_low_homes_roomnamed.json` for the record.
2. **P4 digit test: flawed control.** The declared control redrew fractional digits uniformly at random. Real
   fractions follow file-specific patterns (Milan `.0000XX`, Cairo and Tulum2 `.0XXXXX`) that the model can
   learn from the chunk itself, so real digits beat uniform ones without any memory. This showed as p < 1e-20 in
   the medium homes too. The v1 result is reported as recorded and marked flawed. Test 5 is replaced by v2:
   each line's fraction is taken from a random line elsewhere in the same file with the same number of digits
   (at least 1,000 lines away), sorted within each second. Real and donor digits then follow the same pattern;
   only memory of the exact lines should favour the real ones. Chunks whose donor digits happen to equal the real
   ones are left out of the test. Output folder `p4v2__<model>`.
3. **Fractions are not always high-entropy.** Milan's fractions vary in about 2 digits, so a random guess
   matches about once in 100 (Milan's 2/298 P1 "hits" are of this kind). The report now gives, per home, the
   chance that two of its fractions are equal. Primary test 2 (P1 fraction, high − low) stays as declared, but a
   home whose chance rate exceeds 0.001 is read as uninformative for it.

**P2 for the low group.** If the raw low-home files carry no begin/end markers, primary test 4 (P2, high − low)
cannot be run, and P2 is reported within home only. It is not replaced by a high − medium contrast, which was
not declared.

Unchanged: probes, n, seeds, contexts, baselines, the other tests, the homes of the high and medium groups,
and their generation-probe runs (only their scoring gains the chance column).
