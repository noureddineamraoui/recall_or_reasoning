# Recall or Reasoning?

Code for the study **“Recall or Reasoning? A Contamination-Controlled Evaluation of LLM Zero-Shot Activity
Recognition on Public Smart-Home Datasets”** (N. Amraoui, LIAM, University of M'Sila; in preparation).

Recent work reports that large language models recognise daily activities from ambient smart-home sensors without
training, reaching weighted F1 0.80 on CASAS Aruba. CASAS has been public for over a decade. This repository tests
how much of such scores comes from recall of the dataset, from time-of-day priors, and from reasoning over the
sensor events.

## Phases

| Phase | What | Status |
| --- | --- | --- |
| 0 | Reproduce E-ADLLM and ADL-LLM on Aruba and Milan; go/no-go gate | done: GO under a declared amendment (`docs/phase0_amendment.md`) |
| 1 | Memorisation probes (row completion, marker completion, guided vs general recall, Min-K%, slot guessing) | code ready, plan declared (`docs/phase1_plan.md`, `notebooks/02_phase1_probes.ipynb`) |
| 2 | Perturbation ladder (sensor IDs, calendar, vocabulary, counterfactual homes) and prior baselines | planned |
| 3 | Analysis: LiMem, mixed-effects model, recall / prior / reasoning decomposition | planned |

## Repository layout

```
src/recall_study/      library code
  config.py              label maps, E-ADLLM's published targets, defaults (every choice of ours is commented)
  casas.py               raw CASAS file -> clean ON/OFF events + ground-truth segments, with a parse report
  homes.py               sensor tables (type, room, item): template, typo hints, loader
  splits.py              the frozen 21-day test block per home
  windows.py             event windows (E-ADLLM) and time windows of sensor states (ADL-LLM)
  prompts.py             both pipelines' prompts, copied from the papers
  llm.py                 one OpenAI-compatible client (Ollama, vLLM, OpenAI, OpenRouter, mock) + reply parsers
  runner.py              resumable LLM runs (preds.jsonl, one line per window and repetition)
  baselines.py           supervised AL (Krishnan & Cook 2014) and the clock prior
  evaluate.py            time-based metric on 1 s intervals with persistence; majority vote over repetitions
  probes.py              Phase 1 probes P1, P2, P3, P5: items from raw lines, prompts, scoring, non-memory baselines
  mink.py                Phase 1 P4: chunks, redrawn fractional digits, Min-K% statistics
scripts/
  build_casas.py         build one home (+ meta.json, audit.md, sensor-table template)
  run_baselines.py       AL and clock prior on the test block (CPU)
  run_llm.py             an LLM pipeline on the test block; resumable; --limit-days for pilots
  evaluate_phase0.py     score all runs, write phase0_results.csv and PHASE0_REPORT.md (the gate)
  audit_published.py     check E-ADLLM's tables for consistency; score our runs under other metrics
  select_low_homes.py    choose the low-exposure homes for Phase 1 by the declared rule (once)
  run_probes.py          P1, P2, P3, P5 for one home and model (Ollama etc.); resumable
  run_mink.py            P4 with a Hugging Face model on GPU; resumable
  evaluate_phase1.py     score the probes, declared tests, PHASE1_REPORT.md
  env_report.py          record package and GPU versions
homes/                 hand-made sensor tables (<home>_sensors.csv), committed
splits/                frozen test blocks (<home>.json) and the Phase 1 low-exposure homes, committed
docs/                  declared plans and amendments, dated
notebooks/             Colab notebooks, in order
tools/make_mock_casas.py   a small dirty fake CASAS file for tests
tests/                 end-to-end tests on mock data (pytest -q)
```

## Installation

```bash
git clone https://github.com/noureddineamraoui/recall_or_reasoning.git
cd recall_or_reasoning
pip install -r requirements.txt
export PYTHONPATH=$PWD/src
pytest -q            # mock data, mock model: checks the whole pipeline in about 30 s
```

The notebooks are written for Google Colab and Google Drive; the scripts run anywhere. Open-weight models are served
by [Ollama](https://ollama.com) (as in E-ADLLM); any OpenAI-compatible server works through `--backend vllm` or
`--base-url`.

## Data

The CASAS datasets are not redistributed here. Phase 0 uses the annotated files of Aruba and Milan in their
original format (sensor IDs such as M003, temperature lines, `begin`/`end` markers), released on Zenodo as
[CASAS Smart Home dataset (aruba, cairo, milan, tulum)](https://doi.org/10.5281/zenodo.17180309),
`new_labeled_data.zip` (33 MB): `aruba.txt`, `milan.txt`. Notebook 01 downloads it.

CASAS also re-released these homes in 2025 with sensors renamed by room
([10.5281/zenodo.15708568](https://doi.org/10.5281/zenodo.15708568)). That version cannot reproduce E-ADLLM (one
name covers several sensors) but is kept for later phases: the same homes in a format published after many models'
training cutoffs. The build also reads CSV exports (layout detected and written at the top of the audit).

Floor plans for the sensor tables: `floorplans.zip` of record 15708568. The floor plans in the same downloads are needed once, to fill the sensor tables.

**Phase 0 status (2026-12-13):** GO under a declared amendment of the Aruba E-ADLLM gate, because E-ADLLM's own Aruba table is internally inconsistent. See `docs/phase0_amendment.md`.

## Quick start (Phase 0)

```bash
python scripts/build_casas.py --home aruba --raw $DATA/aruba.txt --out $OUT/aruba
# fill homes/aruba_sensors.csv from the floor plan (template: $OUT/aruba/aruba_sensors_TEMPLATE.csv)
python scripts/run_baselines.py --home aruba --data $OUT/aruba
python scripts/run_llm.py --home aruba --pipeline eadllm --backend ollama --model gemma3:4b \
    --data $OUT/aruba --limit-days 1          # pilot; drop --limit-days for the full block
python scripts/evaluate_phase0.py --outputs $OUT
python scripts/audit_published.py --outputs $OUT
```

## Choices E-ADLLM does not publish

Phase 0 has to fix what the paper leaves open. Each choice is in `config.py` and in every build's metadata:

- **Test days.** E-ADLLM used 21 contiguous days "with a representative distribution of all activities". We take
  the block whose class time shares are closest (Jensen–Shannon) to the whole recording, frozen in `splits/`.
- **Milan label mapping.** E-ADLLM's ten classes are given, not the mapping; we follow TRACE (Shi et al. 2026,
  Table 7) where it agrees, with *Master_Bedroom_Activity* → *dressing/undressing* and the medication and
  meditation activities → *other*.
- **Sensor tables.** Made by hand from the CASAS floor plans and committed in `homes/`.
- **ADL-LLM on CASAS.** 360 s windows without overlap.
- **Unparsable replies** are scored as *other* and counted in the report.

## AI assistance

Parts of this code and of the study design were developed with the assistance of Claude Opus 5.5 (Anthropic). The
author reviews the design and the code, runs the experiments and checks the results.

## Contact

Noureddine Amraoui, Laboratory of Informatics and Its Applications (LIAM), University of M'Sila, Algeria.
