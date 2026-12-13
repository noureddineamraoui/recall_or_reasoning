#!/usr/bin/env python
"""Score every Phase 0 run and write the go/no-go report.

    python scripts/evaluate_phase0.py --outputs "$OUT"

Looks for <outputs>/<home>/phase0/<run>/preds.jsonl (LLM) or preds.csv (baselines), scores each on its
test block (pilot runs on their pilot days only) and writes <outputs>/phase0_results.csv and
<outputs>/PHASE0_REPORT.md. The gate: weighted F1 within 0.05 of the value E-ADLLM published for the
same home, pipeline and model (0.10 for ADL-LLM, whose CASAS settings E-ADLLM does not give).
For the (home, pipeline) pairs in config.GATE_AMENDED (Aruba E-ADLLM, amendment of 2026-12-13, see
docs/phase0_amendment.md) the target is the IMPLIED score instead: E-ADLLM's own per-class F1 weighted by
the true class shares of our test block. The original target and its verdict stay in the table.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recall_study import splits  # noqa: E402
from recall_study.config import (CLASSES, GATE_AMENDED, GATE_TOLERANCE, GATE_TOLERANCE_ADLLLM,  # noqa: E402
                                 PUBLISHED, PUBLISHED_PER_CLASS)
from recall_study.evaluate import majority, score  # noqa: E402
from recall_study.runner import load_preds  # noqa: E402

import pandas as pd  # noqa: E402


def describe(run_dir: Path):
    """-> pipeline, model, config dict."""
    cfgp = run_dir / "config.json"
    if cfgp.exists():
        c = json.loads(cfgp.read_text())
        return c["pipeline"], c["model"], c
    pipe, model = run_dir.name.split("__")[:2]
    return pipe, model, {}


def per_class_key(pipeline: str, model: str) -> str:
    """Column of E-ADLLM's per-class tables that a run is compared with."""
    return {"adlllm": "adlllm", "al": "rf"}.get(pipeline, model)


def implied(home: str, pipeline: str, model: str, share: dict):
    """E-ADLLM's per-class F1 for this run, weighted by our block's true class shares (None if no table)."""
    pub = PUBLISHED_PER_CLASS.get(home, {}).get(per_class_key(pipeline, model))
    if not pub:
        return None
    return sum(v * pub.get(c, 0.0) for c, v in share.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--splits-dir", default=str(ROOT / "splits"))
    a = ap.parse_args()
    root = Path(a.outputs)
    rows, skipped = [], []
    for run_dir in sorted(root.glob("*/phase0/*/")):
        home = run_dir.parent.parent.name
        if home not in CLASSES:
            continue
        seg = pd.read_parquet(root / home / f"{home}_segments.parquet")
        start, end = splits.load(Path(a.splits_dir) / f"{home}.json")
        pipe, model, cfg = describe(run_dir)
        if cfg.get("limit_days"):
            end = min(end, start + pd.Timedelta(days=cfg["limit_days"]))
        extra = {}
        if (run_dir / "preds.jsonl").exists():
            p = load_preds(run_dir)
            if p.empty:
                continue
            parse = p["parse"].value_counts().to_dict()
            extra = {"n_calls": int((~p["cached"]).sum()), "n_cached": int(p["cached"].sum()),
                     "parse": json.dumps(parse),
                     "unmatched_pct": round(100 * p["label"].isna().mean(), 2),
                     "sec_per_call": round(p.loc[~p["cached"], "seconds"].mean(), 2),
                     "completion_tokens_mean": round(p["completion_tokens"].dropna().mean(), 1)
                     if p["completion_tokens"].notna().any() else None}
            if p["rep"].nunique() > 1:
                p = majority(p)
                extra["mean_confidence"] = round(p["confidence"].mean(), 3)
            else:
                p = p[p["rep"] == 0]
        elif (run_dir / "preds.csv").exists():
            p = pd.read_csv(run_dir / "preds.csv"); p["t_pred"] = pd.to_datetime(p["t_pred"], format="ISO8601")
        else:
            continue
        block = splits.check(run_dir, Path(a.splits_dir) / f"{home}.json", p["t_pred"].astype(str))
        if block.startswith("MISMATCH") or "OUTSIDE" in block:
            print(f"SKIPPED {home}/{run_dir.name}: {block}", file=sys.stderr)
            skipped.append(f"{home}/{run_dir.name}: {block}")
            continue
        s = score(seg, p, start, end, CLASSES[home])
        rows.append({"home": home, "run": run_dir.name, "pipeline": pipe, "model": model,
                     "pilot_days": cfg.get("limit_days"), "n_windows": len(p), "block": block, **extra, **s})
    if not rows:
        sys.exit(f"no runs found under {root}/<home>/phase0/")
    r = pd.DataFrame(rows)
    r.to_csv(root / "phase0_results.csv", index=False)

    # gate table: AL seeds averaged; pilot runs reported but never gated
    g = r.copy()
    g["key_model"] = g["model"]
    g["pilot_days"] = pd.to_numeric(g["pilot_days"], errors="coerce").fillna(0)
    agg = (g.groupby(["home", "pipeline", "key_model", "pilot_days"])
           .agg(weighted_f1=("weighted_f1", "mean"), weighted_f1_sd=("weighted_f1", "std"),
                macro_f1=("macro_f1", "mean"), n_runs=("run", "size")).reset_index())
    full = r[r["pilot_days"].isna()]
    shares = {h: json.loads(full[full["home"] == h]["true_share"].iloc[0]) for h in full["home"].unique()}
    lines = ["# Phase 0: reproduction gate", "",
             "Weighted F1 is E-ADLLM's time-based metric (1 s intervals, persistence). Macro F1 is ours.",
             f"Gate: |ours - target| <= {GATE_TOLERANCE} ({GATE_TOLERANCE_ADLLLM} for ADL-LLM). "
             "Pilot runs are shown but not gated.",
             "*Implied* = E-ADLLM's own per-class F1 weighted by the true class shares of our test block. "
             "For the pairs marked † (amendment of 2026-12-13, docs/phase0_amendment.md) the implied score "
             "is the gate target; the original verdict is kept in the last column.", "",
             "| home | pipeline | model | runs | pilot days | weighted F1 | macro F1 | published | implied | "
             "target | diff | gate | gate vs published |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    verdicts, original_fails = [], []
    for _, x in agg.iterrows():
        home, pipe, model = x["home"], x["pipeline"], x["key_model"]
        pub = PUBLISHED.get((home, pipe, model), PUBLISHED.get((home, pipe, "*")))
        imp = implied(home, pipe, model, shares[home]) if home in shares else None
        amended = (home, pipe) in GATE_AMENDED and imp is not None
        target = imp if amended else pub
        tol = GATE_TOLERANCE_ADLLLM if pipe == "adlllm" else GATE_TOLERANCE
        pilot = x["pilot_days"] > 0

        def verdict(t):
            if t is None:
                return "no target"
            return "pilot" if pilot else ("PASS" if abs(x["weighted_f1"] - t) <= tol else "FAIL")
        gate, gate_pub = verdict(target), verdict(pub)
        if not pilot and target is not None:
            verdicts.append(gate)
            if amended and gate_pub == "FAIL":
                original_fails.append(f"{home} {pipe} {model}")
        diff = "" if target is None else f"{x['weighted_f1'] - target:+.3f}"
        sd = f" ± {x['weighted_f1_sd']:.3f}" if x["n_runs"] > 1 else ""
        lines.append(f"| {home} | {pipe} | {model} | {x['n_runs']} | {x['pilot_days'] or ''} | "
                     f"{x['weighted_f1']:.3f}{sd} | {x['macro_f1']:.3f} | {'' if pub is None else pub} | "
                     f"{'' if imp is None else f'{imp:.3f}'} | "
                     f"{'' if target is None else f'{target:.3f}'}{' †' if amended else ''} | {diff} | {gate} | "
                     f"{gate_pub if amended else ''} |")
    overall = ("GO" if verdicts and all(v == "PASS" for v in verdicts)
               else "NO-GO (see FAIL rows)" if "FAIL" in verdicts else "PENDING (no full run with a target yet)")
    if overall == "GO" and original_fails:
        overall = ("GO under the amended gate; against the published value the gate still fails for: "
                   + ", ".join(original_fails))
    blocks = r.groupby("block")["run"].count().to_dict()
    lines += ["", f"**Overall: {overall}**", "",
              "Test block of each scored run (block.json, or prediction times for runs made before it existed): "
              + "; ".join(f"{k}: {v} runs" for k, v in blocks.items()) + "."]
    if skipped:
        lines += ["", "**Not scored (test block does not match):**", ""] + [f"- {x}" for x in skipped]
    lines += ["", "## Per-class F1 against E-ADLLM's tables", ""]
    for _, x in r[r["pilot_days"].isna() & ~r["run"].str.contains(r"__seed[1-9]")].iterrows():
        pub = PUBLISHED_PER_CLASS.get(x["home"], {}).get(per_class_key(x["pipeline"], x["model"]))
        if not pub:
            continue
        ours = json.loads(x["per_class_f1"])
        lines += [f"### {x['home']} / {x['run']}", "", "| class | ours | published | true share |",
                  "| --- | --- | --- | --- |"]
        share = json.loads(x["true_share"])
        for c in sorted(set(ours) | set(pub)):
            lines.append(f"| {c} | {ours.get(c, float('nan')):.2f} | {pub.get(c, float('nan')):.2f} | "
                         f"{share.get(c, 0):.3f} |")
        lines.append("")
    llm = r[r["pipeline"].isin(["eadllm", "adlllm"])]
    if len(llm):
        lines += ["## LLM run health", "", "| home | run | calls | cached | unmatched % | parse | s/call |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for _, x in llm.iterrows():
            lines.append(f"| {x['home']} | {x['run']} | {int(x['n_calls'])} | {int(x['n_cached'])} | "
                         f"{x.get('unmatched_pct', '')} | {x.get('parse', '')} | {x.get('sec_per_call', '')} |")
    (root / "PHASE0_REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
