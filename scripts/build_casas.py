#!/usr/bin/env python
"""Build one CASAS home: clean events, ground-truth segments, the frozen test block, a sensor-table
template, and an audit of every cleaning step. Run once per home.

    python scripts/build_casas.py --home aruba --raw "$DATA/aruba.csv" --out "$OUT/aruba"

Writes <out>/<home>_events.parquet, <home>_segments.parquet, <home>.meta.json, <home>.audit.md,
<home>_sensors_TEMPLATE.csv and <home>_sensor_hints.csv. The test block goes to splits/<home>.json in
the repository and is never overwritten unless --force-split (commit it: it is part of the protocol).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recall_study import casas, homes, splits  # noqa: E402
from recall_study.config import (ADLLLM_STRIDE_S, CLASSES, EVENT_WINDOW_K, EVENT_WINDOW_STEP,  # noqa: E402
                                 LABEL_MAPS, TEST_DAYS)
from recall_study.windows import event_windows  # noqa: E402

import pandas as pd  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", required=True, choices=sorted(LABEL_MAPS))
    ap.add_argument("--raw", required=True, help="the CASAS annotated file: raw `data` file or a CSV export (layout detected)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits-dir", default=str(ROOT / "splits"))
    ap.add_argument("--days", type=int, default=TEST_DAYS)
    ap.add_argument("--force-split", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    h = a.home

    ev, seg, rep = casas.build(a.raw, h)
    ev.to_parquet(out / f"{h}_events.parquet", index=False)
    seg.to_parquet(out / f"{h}_segments.parquet", index=False)

    split_path = Path(a.splits_dir) / f"{h}.json"
    if split_path.exists() and not a.force_split:
        block = json.loads(split_path.read_text())
        print(f"test block: kept frozen {split_path}")
    else:
        block = splits.choose(seg, ev["ts"].max(), a.days, CLASSES[h], events=ev["ts"])
        splits.save(block, split_path)
        print(f"test block: chosen and written to {split_path} (commit this file)")
    start, end = pd.Timestamp(block["start"]), pd.Timestamp(block["end"])

    homes.write_template(ev, out / f"{h}_sensors_TEMPLATE.csv")
    homes.hints(ev).to_csv(out / f"{h}_sensor_hints.csv", index=False)

    n_ev_windows = len(event_windows(ev, start, end, EVENT_WINDOW_K, EVENT_WINDOW_STEP))
    n_time_windows = int((end - start).total_seconds() // ADLLLM_STRIDE_S)
    in_test = (ev["ts"] >= start) & (ev["ts"] < end)
    days = ev["ts"].dt.normalize()
    meta = {
        "home": h, "raw": str(a.raw),
        "first_event": str(ev["ts"].min()), "last_event": str(ev["ts"].max()),
        "n_days": int(days.nunique()), "n_events_clean": int(len(ev)), "n_events_test": int(in_test.sum()),
        "events_per_day_median": float(ev.groupby(days).size().median()),
        "sensors": sorted(ev["sensor"].unique()), "sensor_types": ev.groupby("type")["sensor"].nunique().to_dict(),
        "label_map": LABEL_MAPS[h], "classes": CLASSES[h],
        "test_block": block,
        "phase0_calls": {"eadllm_k30_s10": n_ev_windows, "adlllm_360s": n_time_windows},
        "parse_report": rep.as_dict(),
    }
    (out / f"{h}.meta.json").write_text(json.dumps(meta, indent=2, default=str))

    dur = seg.assign(end=seg["start"].shift(-1).fillna(ev["ts"].max()))
    dur = ((dur["end"] - dur["start"]).dt.total_seconds().groupby(dur["label"]).sum() / 3600).round(1)
    r = rep.as_dict()
    lines = [f"# Build audit: {h}", "",
             f"- input layout detected: {r['layout']}",
             f"- raw lines: {r['lines']:,}; unparsable: {r['bad_lines']:,}; without microseconds: {r['no_microseconds']:,}",
             f"- lines out of time order in the raw file: {r['unsorted_lines']:,} (sorted, stable)",
             f"- clean ON/OFF events: {len(ev):,} over {meta['n_days']} days "
             f"(median {meta['events_per_day_median']:.0f} per day)",
             f"- non-binary readings dropped: {r['non_binary_dropped']}",
             f"- repeated identical states dropped: {r['repeated_state_dropped']:,}",
             f"- odd raw values normalised: {dict(list(r['value_fixed'].items())[:15])}",
             f"- activity markers not in the label map: {r['marker_unknown']}",
             f"- `end` without `begin`: {r['end_without_begin']}; `begin` while open: {r['begin_while_open']}; "
             f"open at end of file: {r['unclosed_at_eof']}", "",
             "## Ground truth (hours per class, whole recording)", "",
             "| class | hours |", "| --- | --- |"] + [f"| {k} | {v} |" for k, v in dur.items()] + [
             "", "## Test block", "",
             f"- {block['start']} -> {block['end']} ({block['days']} days), rule: {block['rule']}, "
             f"JS divergence {block['js_divergence']}; blocks rejected for a day with (almost) no events: "
             f"{block.get('n_blocks_rejected_for_gap_days', 'not checked')}",
             f"- classes too rare to require in the block: {block['exempt_classes_too_rare']}",
             f"- clean events in the block: {meta['n_events_test']:,}", "",
             "## Phase 0 LLM calls per model (one repetition)", "",
             f"- E-ADLLM, k=30, step 10: {n_ev_windows:,}",
             f"- ADL-LLM, 360 s windows: {n_time_windows:,}", "",
             "## Next step",
             f"Fill `room` and `item` in `{h}_sensors_TEMPLATE.csv` from the CASAS floor plan of {h}, "
             f"save it as `homes/{h}_sensors.csv` in the repository and commit it. "
             f"`{h}_sensor_hints.csv` is a typo check only."]
    (out / f"{h}.audit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
