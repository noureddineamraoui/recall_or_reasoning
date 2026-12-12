# Reproducing the study

All experiments run on Google Colab (`notebooks/`, in order) with outputs on Google Drive. Every LLM run is
resumable: re-running a command skips the windows already in its `preds.jsonl`.

## Phase 0: reproduction gate (`notebooks/01_phase0_reproduce.ipynb`)

| Step | Command | Output | Runtime |
| --- | --- | --- | --- |
| Build | `build_casas.py --home <h> --raw <DATA>/<h>/data --out <OUT>/<h> --splits-dir <OUT>/splits` | events, segments, meta, audit, sensor template, test block | CPU, minutes |
| Sensor tables | by hand from the floor plans -> `homes/<h>_sensors.csv`; copy `splits/<h>.json` into the repo | committed | once |
| Baselines | `run_baselines.py --home <h> --data <OUT>/<h> --split <OUT>/splits/<h>.json` | `phase0/al__rf__seed{0,1,2}`, `phase0/clock__prior` | CPU, ~10 min |
| Pilot | `run_llm.py ... --pipeline eadllm --backend ollama --model gemma3:4b --limit-days 1` | `phase0/eadllm__gemma3-4b__pilot1d` | GPU |
| Full | the same without `--limit-days`, then `gemma3:27b` (L4/A100), then `--pipeline adlllm` | `phase0/<pipeline>__<model>` | GPU, hours |
| GPT-4o-mini | `--backend openai --model gpt-4o-mini` (key as Colab secret `OPENAI_API_KEY`) | `phase0/eadllm__gpt-4o-mini` | API |
| Gate | `evaluate_phase0.py --outputs <OUT> --splits-dir <OUT>/splits` | `phase0_results.csv`, `PHASE0_REPORT.md` | CPU, minutes |

Targets (E-ADLLM, weighted F1, time-based): Gemma3-4B 0.76 / 0.52, Gemma3-27B 0.80 / 0.56, GPT-4o-mini 0.78 / 0.51,
AL 0.85 / 0.67, ADL-LLM 0.50 / 0.40 (Aruba / Milan). Gate: within 0.05 (ADL-LLM 0.10).

Order of checks: AL first (CPU). If AL misses its target, fix the data side (label map, test block, metric)
before any LLM run; the LLM gate is only meaningful once AL passes.

## Files of one LLM run (`<OUT>/<home>/phase0/<run>/`)

| File | Content |
| --- | --- |
| `config.json` | every setting of the run |
| `system_prompt.txt`, `example_user_prompt.txt` | what the model saw |
| `preds.jsonl` | one line per window and repetition: label, parse status, raw reply, seconds, tokens, prompt hash, error |

At temperature 0 identical prompts are sent once (`cached: true` on the reuses).

## Known sources of variation

- **Ollama quantisation.** `gemma3:<size>` tags are 4-bit (Q4_K_M) builds; E-ADLLM does not name the tag it used.
- **Unknown test days.** Our frozen block differs from E-ADLLM's (unpublished); the ±0.05 tolerance absorbs part of
  this. A larger gap with AL passing points at the LLM side.
- **API models** change over time: the run date is in each `preds.jsonl` file's modification time and the model
  snapshot should be pinned (e.g. `gpt-4o-mini-2024-07-18`).
