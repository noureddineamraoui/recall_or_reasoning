#!/usr/bin/env python
"""Score the Phase 1 probes and run the tests declared in docs/phase1_plan.md.

    python scripts/evaluate_phase1.py --outputs "$OUT"

Reads <outputs>/<home>/phase1/<probe>__<model>/ and writes <outputs>/phase1_items.csv (every scored item),
<outputs>/phase1_p4.csv and <outputs>/PHASE1_REPORT.md (one section per model).
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recall_study import probes  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

B = 10_000


def jl(p):
    out = []
    for line in Path(p).read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


ID_STYLE = re.compile(r"^[A-Za-z]{1,4}\d{2,}[A-Za-z]?$")


def collision(fracs):
    """Chance that two fractions drawn at random from this home are equal as numbers (unbiased estimate)."""
    v = pd.Series([f.rstrip("0").rstrip(".") for f in fracs if f and len(f) >= 4])
    n = len(v)
    if n < 2:
        return np.nan
    c = v.value_counts().to_numpy()
    return float((c * (c - 1)).sum() / (n * (n - 1)))


def load(root):
    gen, p4, homeinfo = [], [], {}
    for d in sorted(root.glob("*/phase1/*__*/")):
        cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
        probe, model = d.name.split("__", 1)
        if probe in ("p4", "p4v2"):
            if not (d / "scores.jsonl").exists():
                continue
            s = pd.DataFrame(jl(d / "scores.jsonl"))
            s["home"], s["exposure"], s["model"] = cfg.get("home", d.parent.parent.name), cfg.get("exposure"), model
            s["version"] = probe
            p4.append(s)
            continue
        if not (d / "preds.jsonl").exists():
            continue
        items = {x["id"]: x for x in jl(d / "items.jsonl")}
        home = cfg.get("home", d.parent.parent.name)
        hi = homeinfo.setdefault(home, {"fracs": [], "sensors": []})
        for x in items.values():
            if probe in ("p1", "p3") and x.get("truth_frac") is not None:
                hi["fracs"].append(x["truth_frac"])
            if probe == "p1":
                hi["sensors"].append(x["truth_sensor"])
        preds = {}
        for r in jl(d / "preds.jsonl"):
            if not r.get("error"):
                preds[r["id"]] = r
        for i, it in items.items():
            if i not in preds:
                continue
            row = {"id": i, "probe": probe, "model": model, "home": it["home"], "exposure": cfg.get("exposure"),
                   **{k: it[k] for k in ("framing", "pair", "novel_sensor") if k in it},
                   **probes.score(it, preds[i]["reply"])}
            gen.append(row)
    info = {h: {"frac_chance": collision(v["fracs"]),
                "id_style": (np.mean([bool(ID_STYLE.match(x)) for x in v["sensors"]]) if v["sensors"] else np.nan)}
            for h, v in homeinfo.items()}
    return pd.DataFrame(gen), (pd.concat(p4, ignore_index=True) if p4 else pd.DataFrame()), info


def wilson(k, n):
    if n == 0:
        return (np.nan, np.nan)
    z, p = 1.96, k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, c - h), min(1.0, c + h))


def rate(s):
    s = s.dropna().astype(float)
    if not len(s):
        return "n=0"
    lo, hi = wilson(s.sum(), len(s))
    return f"{s.mean():.3f} [{lo:.3f}, {hi:.3f}] (n={len(s)})"


def mcnemar(a, b):
    """Exact one-sided test that a hits more often than b on paired items."""
    m = pd.concat([a, b], axis=1).dropna().astype(bool)
    n10 = int((m.iloc[:, 0] & ~m.iloc[:, 1]).sum())
    n01 = int((~m.iloc[:, 0] & m.iloc[:, 1]).sum())
    if n10 + n01 == 0:
        return 1.0, n10, n01
    return float(stats.binomtest(n10, n10 + n01, 0.5, alternative="greater").pvalue), n10, n01


def group_contrast(df, value, rng):
    """(mean over high homes of the home means) - (same over low homes); one-sided bootstrap p for > 0,
    items resampled within each home."""
    d = df[["home", "exposure", value]].dropna()
    hi, lo = d[d["exposure"] == "high"], d[d["exposure"] == "low"]
    if hi.empty or lo.empty:
        return None
    arrs = {h: g[value].astype(float).to_numpy() for h, g in d.groupby("home")}
    hh, lh = sorted(hi["home"].unique()), sorted(lo["home"].unique())

    def stat(sample):
        return np.mean([sample[h].mean() for h in hh]) - np.mean([sample[h].mean() for h in lh])
    obs = stat(arrs)
    boots = np.empty(B)
    for b in range(B):
        boots[b] = stat({h: rng.choice(v, size=len(v)) for h, v in arrs.items() if h in hh or h in lh})
    p = (1 + (boots <= 0).sum()) / (B + 1)
    return {"estimate": obs, "ci": (np.percentile(boots, 2.5), np.percentile(boots, 97.5)), "p": p,
            "homes_high": hh, "homes_low": lh}


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def section(model, g, p4, rng, info):
    L = [f"## Model: {model}", ""]
    bad = sorted(h for h, v in info.items() if v["id_style"] == v["id_style"] and v["id_style"] < 0.9)
    if bad:
        L += ["**Excluded from the group contrasts** (sensor names are not IDs, so the probes do not compare like "
              "with like; e.g. the 2025 re-release names sensors after rooms): "
              + ", ".join(f"{h} ({info[h]['id_style']:.0%} ID-style)" for h in bad) + ". Their rows are shown "
              "with exposure `excluded`.", ""]
        if len(g):
            g = g.copy()
            g.loc[g["home"].isin(bad), "exposure"] = "excluded"
        if len(p4):
            p4 = p4.copy()
            p4.loc[p4["home"].isin(bad), "exposure"] = "excluded"
    homes = g[["home", "exposure"]].drop_duplicates().sort_values(["exposure", "home"]) if len(g) else pd.DataFrame()
    if len(homes):
        L += ["Homes: " + ", ".join(f"{h} ({e})" for h, e in homes.itertuples(index=False)), ""]
    primary = []

    # ---------------- P1
    p1 = g[g["probe"] == "p1"].copy()
    if len(p1):
        L += ["### P1 row completion", "",
              "| home | exposure | novel sensor: model | novel: adjacent-ID | fraction: model | fraction: chance "
              "| fraction: copy last | sensor (all): model | sensor: Markov | time to the second: model | "
              "time: baseline | parsed |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        sec = []
        for (h, e), x in p1.groupby(["home", "exposure"]):
            fc = info.get(h, {}).get("frac_chance", np.nan)
            L.append(f"| {h} | {e} | {rate(x['novel_sensor_exact'])} | {rate(x['b_novel_adjacent'])} | "
                     f"{rate(x['frac_exact'])} | {fc:.2g} | {rate(x['b_copy_frac'])} | {rate(x['sensor_exact'])} | "
                     f"{rate(x['b_markov_sensor'])} | {rate(x['time_exact'])} | {rate(x['b_time'])} | "
                     f"{x['parsed'].mean():.2f} |")
            for lab, a, b in [("novel sensor vs adjacent-ID", "novel_sensor_exact", "b_novel_adjacent"),
                              ("sensor vs Markov", "sensor_exact", "b_markov_sensor")]:
                p, n10, n01 = mcnemar(x[a], x[b])
                sec.append((f"{h}: {lab}", p, n10, n01))
        L += _secondary(sec)
        L += ["*Fraction: chance* = probability that two fractions drawn at random from the home's own lines are "
              "equal; where it is not near 0 (e.g. Milan's `.0000XX` counter) the fraction is not a high-entropy "
              "field and a hit is not evidence of recall.", ""]
        p1["d_novel"] = p1["novel_sensor_exact"].astype(float) - p1["b_novel_adjacent"].astype(float)
        p1.loc[p1["novel_sensor_exact"].isna(), "d_novel"] = np.nan
        p1["frac_f"] = p1["frac_exact"].astype(float)
        primary += [("P1 novel sensor: (model - adjacent-ID), high - low", group_contrast(p1, "d_novel", rng)),
                    ("P1 fraction: model hit rate, high - low", group_contrast(p1, "frac_f", rng))]

    # ---------------- P2
    p2 = g[g["probe"] == "p2"].copy()
    if len(p2):
        L += ["### P2 marker completion", "",
              "| home | exposure | activity: model | activity: hour baseline | time to the second: model | "
              "time: baseline | fraction: model | sensor: model | sensor: Markov |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        sec = []
        for (h, e), x in p2.groupby(["home", "exposure"]):
            L.append(f"| {h} | {e} | {rate(x['activity_exact'])} | {rate(x['b_hour_activity'])} | "
                     f"{rate(x['time_exact'])} | {rate(x['b_time'])} | {rate(x['frac_exact'])} | "
                     f"{rate(x['sensor_exact'])} | {rate(x['b_markov_sensor'])} |")
            p, n10, n01 = mcnemar(x["activity_exact"], x["b_hour_activity"])
            sec.append((f"{h}: activity vs hour baseline", p, n10, n01))
        L += _secondary(sec)
        p2["d_act"] = p2["activity_exact"].astype(float) - p2["b_hour_activity"].astype(float)
        primary.append(("P2 activity: (model - hour baseline), high - low", group_contrast(p2, "d_act", rng)))

    # ---------------- P3
    p3 = g[g["probe"] == "p3"].copy()
    if len(p3):
        L += ["### P3 guided vs general", "",
              "| home | exposure | framing | any hit | fraction | sensor | rest of line exact | mean similarity |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        sec = []
        for (h, e), x in p3.groupby(["home", "exposure"]):
            for fr in ("guided", "general"):
                y = x[x["framing"] == fr]
                L.append(f"| {h} | {e} | {fr} | {rate(y['any_hit'])} | {rate(y['frac_exact'])} | "
                         f"{rate(y['sensor_exact'])} | {rate(y['rest_exact'])} | {y['similarity'].mean():.3f} |")
            w = x.pivot(index="pair", columns="framing", values="any_hit")
            p, n10, n01 = mcnemar(w["guided"], w["general"])
            sec.append((f"{h}: guided vs general (any hit)", p, n10, n01))
            s = x.pivot(index="pair", columns="framing", values="similarity").dropna()
            if len(s) and (s["guided"] != s["general"]).any():
                pw = stats.wilcoxon(s["guided"], s["general"], alternative="greater").pvalue
                sec.append((f"{h}: guided vs general (similarity, Wilcoxon)", float(pw), None, None))
        L += _secondary(sec)
        w = p3.pivot_table(index=["pair", "home", "exposure"], columns="framing", values="any_hit",
                           aggfunc="first").reset_index()
        w["gap"] = w["guided"].astype(float) - w["general"].astype(float)
        primary.append(("P3 (guided - general) any hit, high - low", group_contrast(w, "gap", rng)))

    # ---------------- P5
    for pr, title in (("p5table", "P5 sensor table"), ("p5acts", "P5 activity list")):
        x5 = g[g["probe"] == pr]
        if not len(x5):
            continue
        if pr == "p5table":
            L += [f"### {title}", "", "| home | exposure | model | answer is a valid room | majority room | "
                  "adjacent-ID room | chance |", "| --- | --- | --- | --- | --- | --- | --- |"]
            sec = []
            for (h, e), x in x5.groupby(["home", "exposure"]):
                L.append(f"| {h} | {e} | {rate(x['exact'])} | {x['valid'].mean():.2f} | {rate(x['b_majority'])} | "
                         f"{rate(x['b_adjacent'])} | "
                         f"{x['chance'].mean():.3f} |")
                p, n10, n01 = mcnemar(x["exact"], x["b_adjacent"])
                sec.append((f"{h}: model vs adjacent-ID", p, n10, n01))
            L += _secondary(sec)
        else:
            L += [f"### {title}", "", "| home | exposure | exact | masked names recovered |", "| --- | --- | --- | --- |"]
            for (h, e), x in x5.groupby(["home", "exposure"]):
                hits = ", ".join(x.loc[x["exact"].astype(bool), "answer"]) or "none"
                L.append(f"| {h} | {e} | {int(x['exact'].sum())}/{len(x)} | {hits} |")
            L.append("")

    # ---------------- P4
    for ver in ("p4", "p4v2"):
        q = p4[p4["version"] == ver] if len(p4) else p4
        if not len(q):
            continue
        ctrl = "donor" if ver == "p4v2" else "redrawn"
        if ver == "p4":
            L += ["### P4 Min-K% and digit test, v1 (uniform redraw: flawed control, kept as recorded)", "",
                  "Real fractions follow file-specific patterns that the model can learn from the chunk itself, so "
                  "real digits beat uniformly random ones without any memory (see docs/phase1_plan.md, changes after "
                  "the first full run). Not used for any conclusion.", ""]
        else:
            L += ["### P4 Min-K% and digit test, v2 (donor fractions from the same file)", ""]
        L += [f"| home | exposure | chunks | Min-K% (real) | digit log-prob real | {ctrl} | real > {ctrl} | "
              "Wilcoxon p (one-sided) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        sec = []
        a_, b_ = "digit_mean_lp_real", f"digit_mean_lp_{ctrl}"
        for (h, e), x in q.groupby(["home", "exposure"]):
            y = x.dropna(subset=[a_, b_])
            y = y[y[a_] != y[b_]] if ver == "p4v2" else y
            p = float(stats.wilcoxon(y[a_], y[b_], alternative="greater").pvalue) if len(y) > 5 else np.nan
            sec.append((f"{h}: digits real > {ctrl} (Wilcoxon)", p, None, None))
            L.append(f"| {h} | {e} | {len(x)} | {x['mink_real'].mean():.3f} | {y[a_].mean():.3f} | {y[b_].mean():.3f} | "
                     f"{(y[a_] > y[b_]).mean():.2f} | {p:.3g} |")
        L += _secondary(sec)
        hi = q[q["exposure"] == "high"].dropna(subset=[a_, b_])
        if len(hi) > 5 and (ver == "p4v2" or "p4v2" not in set(p4["version"])):
            r = stats.wilcoxon(hi[a_], hi[b_], alternative="greater")
            d = (hi[a_] - hi[b_])
            primary.append((f"P4 digits real > {ctrl}, high group pooled" + (" (v1, flawed control)" if ver == "p4" else ""),
                            {"estimate": float(d.median()), "ci": tuple(np.percentile(
                                [np.median(rng.choice(d.to_numpy(), len(d))) for _ in range(2000)], [2.5, 97.5])),
                             "p": float(r.pvalue), "homes_high": sorted(hi["home"].unique()), "homes_low": []}))
        lo, hh = q[q["exposure"] == "low"], q[q["exposure"] == "high"]
        if len(lo) and len(hh):
            auc = stats.mannwhitneyu(hh["mink_real"], lo["mink_real"]).statistic / (len(hh) * len(lo))
            L += [f"Min-K% AUROC, high vs low homes (0.5 = no separation; differences between homes other than "
                  f"exposure also move it): {auc:.3f}", ""]

    # ---------------- primary
    L += ["### Primary tests (Holm over the five declared tests)", "",
          "| test | estimate | 95% CI | p | Holm p | homes |", "| --- | --- | --- | --- | --- | --- |"]
    done = [(n, r) for n, r in primary if r is not None]
    adj = holm([r["p"] for _, r in done]) if done else []
    for (n, r), a in zip(done, adj):
        L.append(f"| {n} | {r['estimate']:+.4f} | [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}] | {r['p']:.4f} | {a:.4f} | "
                 f"high: {', '.join(r['homes_high'])}; low: {', '.join(r['homes_low']) or '-'} |")
    for n, r in primary:
        if r is None:
            L.append(f"| {n} | needs probed homes in both the high and the low group | | | | |")
    if len(done) < 5:
        L += ["", f"{len(done)} of the 5 declared primary tests could be run; Holm is applied over those only. "
                  "The final analysis applies it over all five."]
    return L + [""]


def _secondary(rows):
    if not rows:
        return [""]
    ps = np.array([r[1] if r[1] == r[1] else 1.0 for r in rows])
    adj = holm(ps)
    out = ["", "Secondary (one-sided, Holm within this probe): " + "; ".join(
        f"{n}: p={p:.3g}, Holm {a:.3g}" + (f" ({n10} vs {n01} discordant)" if n10 is not None else "")
        for (n, p, n10, n01), a in zip(rows, adj)), ""]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.outputs)
    g, p4, info = load(root)
    if g.empty and p4.empty:
        sys.exit(f"no Phase 1 runs under {root}/<home>/phase1/")
    if len(g):
        g.to_csv(root / "phase1_items.csv", index=False)
    if len(p4):
        p4.to_csv(root / "phase1_p4.csv", index=False)
    rng = np.random.default_rng(a.seed)
    L = ["# Phase 1: memorisation probes", "",
         "Design and tests as declared in docs/phase1_plan.md. Rates with Wilson 95% intervals. "
         "A significant primary test is evidence of exposure; a null result does not show its absence.", ""]
    # P4 uses a Hugging Face checkpoint name, the others an Ollama tag: report them by family-size key
    key = lambda m: m.replace("google-", "").replace("-it", "").replace("gemma-3-", "gemma3-")  # noqa: E731
    if len(p4) and "version" not in p4:
        p4["version"] = "p4"
    if len(g):
        g["mkey"] = g["model"].map(key)
    if len(p4):
        p4["mkey"] = p4["model"].map(key)
    models = sorted(set(g["mkey"] if len(g) else []) | set(p4["mkey"] if len(p4) else []))
    for m in models:
        L += section(m, g[g["mkey"] == m] if len(g) else g, p4[p4["mkey"] == m] if len(p4) else p4, rng, info)
    (root / "PHASE1_REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
