"""P4: Min-K% Prob (Shi et al. 2024) and the fractional-digit test, on chunks of raw lines.

Chunks are normalised to `date time sensor value` (single spaces, annotations removed) so that file format
does not differ between homes. Each chunk also gets a twin in which the fractional-second digits are
redrawn at random (sorted within each second, same number of digits). The digit test compares the model's
log-probability of the real digits with that of the redrawn ones, within the same chunk.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd


def _line(r, frac):
    return f"{r['date']} {r['time']}{frac} {r['sensor']} {r['value']}"


def chunks(df: pd.DataFrame, home: str, n: int = 200, lines: int = 20, seed: int = 0) -> list[dict]:
    """n non-overlapping chunks of `lines` consecutive lines, spread over the file."""
    rng = np.random.default_rng([seed, 4])
    starts = np.arange(0, len(df) - lines, lines)
    if len(starts) == 0:
        return []
    starts = np.sort(rng.choice(starts, size=min(n, len(starts)), replace=False))
    out = []
    for s in starts:
        c = df.iloc[s:s + lines]
        real = c["frac"].tolist()
        red = redraw(c, rng)
        t_real, sp_real = _text(c, real)
        t_red, sp_red = _text(c, red)
        out.append({"id": f"p4_{s}", "home": home, "start_line": int(c["line_no"].iloc[0]),
                    "year": int(c["ts"].iloc[0].year), "text_real": t_real, "text_redrawn": t_red,
                    "spans_real": sp_real, "spans_redrawn": sp_red,
                    "n_frac_digits": int(sum(e - b for b, e in sp_real))})
    return out


def redraw(c: pd.DataFrame, rng) -> list[str]:
    """Random fractional parts, sorted within each whole second, same number of digits as the real ones."""
    new = list(c["frac"])
    key = (c["date"] + " " + c["time"]).tolist()
    pos = {}
    for j, k in enumerate(key):
        if len(new[j]) >= 2:
            pos.setdefault((k, len(new[j])), []).append(j)
    for (k, L), js in pos.items():
        d = L - 1
        vals = np.sort(rng.integers(0, 10 ** d, size=len(js)))
        for j, v in zip(js, vals):
            new[j] = "." + f"{int(v):0{d}d}"
    return new


def _text(c, fracs):
    lines, spans, off = [], [], 0
    for (_, r), f in zip(c.iterrows(), fracs):
        ln = _line(r, f)
        if len(f) >= 2:
            b = off + len(r["date"]) + 1 + len(r["time"]) + 1   # after the '.'
            spans.append((b, b + len(f) - 1))
        lines.append(ln)
        off += len(ln) + 1
    return "\n".join(lines), spans


def stats(token_lp: np.ndarray, token_spans: list[tuple[int, int]], text: str,
          digit_spans: list[tuple[int, int]], k: float = 0.2) -> dict:
    """token_lp[j]: log-probability of token j given the tokens before it (first token excluded);
    token_spans[j]: its character span in text."""
    lp = np.asarray(token_lp, dtype=float)
    m = max(1, int(np.ceil(k * len(lp))))
    inside = np.array([any(b <= s and e <= ee for b, ee in digit_spans) and e > s for s, e in token_spans])
    ll = float(lp.sum())
    return {"n_tokens": int(len(lp)), "mean_lp": float(lp.mean()), "mink": float(np.sort(lp)[:m].mean()),
            "zlib_ratio": float(ll / len(zlib.compress(text.encode()))),
            "n_digit_tokens": int(inside.sum()),
            "digit_mean_lp": float(lp[inside].mean()) if inside.any() else None,
            "nondigit_mean_lp": float(lp[~inside].mean()) if (~inside).any() else None}
