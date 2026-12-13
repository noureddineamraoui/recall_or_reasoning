# Phase 0 gate amendment (2026-12-13)

Declared after the first full Phase 0 run and before any Phase 1 work. Nothing in the pipeline, prompts,
windows, labels or test blocks changed. Only the gate target of one (home, pipeline) pair changed.

## What failed

Under the original gate (|our weighted F1 − published| ≤ 0.05), every run passed except **Aruba,
E-ADLLM, gemma3:4b**: ours 0.526, published 0.76.

| home | pipeline | model | ours | published | original gate |
| --- | --- | --- | --- | --- | --- |
| Aruba | E-ADLLM | gemma3:4b | 0.526 | 0.76 | FAIL |
| Aruba | ADL-LLM | gemma3:4b | 0.460 | 0.50 | PASS |
| Aruba | AL (RF, 3 seeds) | — | 0.892 ± 0.007 | 0.85 | PASS |
| Milan | E-ADLLM | gemma3:4b | 0.537 | 0.52 | PASS |
| Milan | ADL-LLM | gemma3:4b | 0.462 | 0.40 | PASS |
| Milan | AL (RF, 3 seeds) | — | 0.659 ± 0.001 | 0.67 | PASS |

## Why the published Aruba value is not a valid target

A weighted F1 is the per-class F1 averaged with the true time share of each class as weight. E-ADLLM
publishes both the per-class F1 (Table VII) and the weighted F1 of each method, so the two can be checked
against each other. `scripts/audit_published.py` asks, by linear programming, whether any vector of class
shares reproduces the reported weighted F1 values from the per-class values, allowing ±0.01 for rounding.

* **Aruba:** no share vector reproduces all five rows (gemma3:4b, gemma3:27b, gpt-4o-mini, ADL-LLM, AL)
  at once, nor the four LLM rows together. The three E-ADLLM rows fit together only if 'other' takes at
  most 23 % of test time; with the AL row added, at most 15 %. 'Other' is 33 % of the whole Aruba
  recording and 35 % of our test block. The AL row alone allows up to 63 %.
* **Milan:** all five rows fit one share vector, with 'other' between 9 % and 30 %; our block has 21 %.

So E-ADLLM's Aruba rows cannot all come from one test set scored with one metric, while its Milan rows
can. Our Milan results match all three published methods, and our Aruba AL result matches the published
AL. A pipeline error would be expected to show in those runs too.

We also scored our runs under the plausible alternative metrics (`metric_variants.csv`). None brings
the Aruba E-ADLLM run to 0.76 while keeping AL near 0.85:

| Aruba run | 1 s, 'other' included (gate) | 'other' seconds removed | per window | published |
| --- | --- | --- | --- | --- |
| E-ADLLM gemma3:4b | 0.526 | 0.922 | 0.201 | 0.76 |
| AL (seed 0) | 0.887 | 0.923 | 0.777 | 0.85 |
| ADL-LLM gemma3:4b | 0.460 | 0.832 | 0.451 | 0.50 |

## The amendment

For **(Aruba, E-ADLLM)**, for every model with a published per-class column, the gate target is the
**implied score**: E-ADLLM's own per-class F1 weighted by the true class shares of *our* test block.
Tolerance stays 0.05. For gemma3:4b the implied score is 0.566, and our 0.526 passes (−0.040).

The report (`PHASE0_REPORT.md`) shows published, implied and amended target side by side, keeps the
verdict against the published value in its own column, and says in the overall line that the GO rests
on this amendment. The implied score is also printed for every other pair, as a check.

## What we will not do

We will not tune prompts, window sizes, label mapping or the test block to approach 0.76. Fitting a
pipeline to a published test score is the kind of test-set overfitting this study measures. Any such
change is run only as a variant declared in advance and reported as one.

## Test blocks: provenance

Both blocks were chosen by the fixed rule in `splits.choose` from the labelled data alone, before any
model output was scored. The block files were written at build time (Aruba 2026-12-12 01:51, Milan
05:14), before the first run of each home, and every run's predictions fall inside them. They were
committed to the repository after the full runs; the files did not change in between.

The Milan block was chosen twice. The first block contained days with almost no sensor events, and the
Milan pilot found no windows there. The rule was then extended, for every home, to reject blocks with a day
below 20 % of the median daily event count, and Milan was rebuilt (2009-11-18 → 2009-12-09). The change
followed from missing data, not from any score. All reported Milan runs, baselines included, use the second
block only. Aruba was built before the extension; rerunning the current rule on it rejects no block and
returns the same block (2010-12-01 → 2010-12-22), so both committed blocks are what the current rule gives.
From 2026-12-13 each run also writes `block.json` (dates and checksum of its block file), and
the evaluation refuses runs whose block does not match.

## Open question to the authors

We are asking Fiori et al. for their test days and for how they handled 'other' and unannotated time in the
Aruba LLM evaluations. Their answer will be recorded here; the amendment stands either way, since the
published rows cannot all hold for one test set.
