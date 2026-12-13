"""P4: Min-K% Prob (Shi et al. 2024) and the fractional-digit test, on chunks of raw lines.

Chunks are normalised to `date time sensor value` (single spaces, annotations removed) so that file format
does not differ between homes. Each chunk gets two twins with other fractional seconds:

* *redrawn* (v1, declared 2026-12-13): uniform random digits, sorted within each second. Flawed as a null:
  real fractions follow file-specific patterns (Milan `.0000XX`, Cairo and Tulum `.0XXXXX`) that a model
  can pick up from the chunk itself, so real digits beat uniform ones without any memory.
* *donor* (v2, amendment of 2026-12-13): each line's fraction is taken from a random line elsewhere in the
  same file with the same number of digits, then sorted within each second. Donor digits follow the file's
  own pattern; only a model that has seen these exact lines should prefer the real ones.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd


def _line(r, frac):
    return f"{r['date']} {r['time']}{frac} {r['sensor']} {r['value']}"


VERSION = "p4v2"


def chunks(df: pd.DataFrame, home: str, n: int = 200, lines: int = 20, seed: int = 0) -> list[dict]:
    """n non-overlapping chunks of `lines` consecutive lines, spread over the file."""
    rng = np.random.default_rng([seed, 4])
    drng = np.random.default_rng([seed, 44])     # separate stream: v1 texts stay as they were
    flen = df["frac"].str.len().to_numpy()
    pools = {L: np.flatnonzero(flen == L) for L in np.unique(flen) if L >= 2}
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
        don = donor(c, df, pools, int(s), lines, drng)
        t_don, sp_don = _text(c, don)
        out.append({"id": f"p4_{s}", "home": home, "start_line": int(c["line_no"].iloc[0]),
                    "year": int(c["ts"].iloc[0].year), "text_real": t_real, "text_redrawn": t_red,
                    "text_donor": t_don, "spans_real": sp_real, "spans_redrawn": sp_red, "spans_donor": sp_don,
                    "n_donor_equal_real": int(sum(a == b for a, b in zip(real, don) if len(a) >= 2)),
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


def donor(c: pd.DataFrame, df: pd.DataFrame, pools: dict, start: int, lines: int, rng) -> list[str]:
    """Fractions taken from random lines elsewhere in the file (same digit count), sorted within each second."""
    new = list(c["frac"])
    allf = df["frac"].to_numpy()
    key = (c["date"] + " " + c["time"]).tolist()
    groups = {}
    for j, f in enumerate(new):
        L = len(f)
        if L < 2:
            continue
        pool = pools[L]
        for _ in range(100):
            k = int(pool[rng.integers(len(pool))])
            if not (start - 1000 <= k < start + lines + 1000):     # far from the chunk
                break
        groups.setdefault((key[j], L), []).append((j, allf[k]))
    for (_, L), jv in groups.items():
        vals = sorted(v for _, v in jv)
        for (j, _), v in zip(jv, vals):
            new[j] = v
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
