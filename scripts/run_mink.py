#!/usr/bin/env python
"""P4: Min-K% and the fractional-digit test with an open-weight model (Hugging Face transformers, GPU).

    python scripts/run_mink.py --home aruba --raw "$DATA/aruba.txt" --exposure high --outputs "$OUT" \
        --model google/gemma-3-4b-it

Gemma checkpoints are gated: accept the licence on the model's Hugging Face page and give Colab your token
as the secret HF_TOKEN (the notebook reads it; it is never written into a cell). Writes
<outputs>/<home>/phase1/p4v2__<model>/ with chunks.jsonl (the exact texts), scores.jsonl (one line per chunk:
statistics for the real and the redrawn text) and config.json. Resumable.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from recall_study import mink, probes  # noqa: E402


def load(model_id):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if torch.cuda.is_available():
        dtype, dev = torch.bfloat16, "cuda"
    else:
        dtype, dev = torch.float32, "cpu"
        print("no GPU: running on CPU in float32 (slow)", flush=True)
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_id)
    if getattr(cfg, "vision_config", None) is not None:   # Gemma 3 4B and up are image-text checkpoints
        from transformers import Gemma3ForConditionalGeneration
        model = Gemma3ForConditionalGeneration.from_pretrained(model_id, torch_dtype=dtype, device_map=dev)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map=dev)
    model.eval()
    # sanity check: a loaded model finds plain English likely; uninitialised weights do not (~ -12 per token)
    lp, _ = token_logprobs(tok, model, "The cat sat on the mat. It was a sunny day, and the children were playing outside.")
    print(f"sanity check: mean log-probability of an English sentence = {lp.mean():.2f}", flush=True)
    if lp.mean() < -6:
        raise RuntimeError("the model gives plain English a very low probability: its weights were not loaded "
                           "correctly (check the transformers version and the warnings above)")
    return tok, model, str(dtype).replace("torch.", "")


def token_logprobs(tok, model, text):
    import torch
    enc = tok(text, return_offsets_mapping=True, return_tensors="pt")
    ids = enc["input_ids"].to(model.device)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0, :-1]
        target = ids[0, 1:, None]
        parts = []
        for i in range(0, logits.shape[0], 128):     # 128 positions at a time: the 32-bit copy of the whole
            sl = logits[i:i + 128].float()           # vocabulary x positions needed ~0.7 GB in one piece
            parts.append(torch.log_softmax(sl, dim=-1).gather(1, target[i:i + 128])[:, 0])
            del sl
        lp = torch.cat(parts).cpu().numpy()
    spans = [tuple(x) for x in enc["offset_mapping"][0, 1:].tolist()]
    if not (lp == lp).all():
        raise RuntimeError("NaN log-probabilities: the model's number format failed on this GPU")
    return lp, spans


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--exposure", required=True, choices=["high", "medium", "low"])
    ap.add_argument("--outputs", required=True)
    ap.add_argument("--model", default="google/gemma-3-4b-it")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--lines", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = probes.read_raw(a.raw)
    items = mink.chunks(df, a.home, a.n, a.lines, a.seed)
    tag = re.sub(r"[^A-Za-z0-9.]+", "-", a.model.split("/")[-1]).strip("-")
    out = Path(a.outputs) / a.home / "phase1" / f"{mink.VERSION}__{tag}"
    out.mkdir(parents=True, exist_ok=True)
    cp = out / "chunks.jsonl"
    if cp.exists():
        old = [json.loads(l) for l in cp.read_text().splitlines() if l.strip()]
        if old != json.loads(json.dumps(items)):
            sys.exit(f"{cp}: chunks differ from the earlier run; use a new --outputs folder or delete {out}")
    else:
        cp.write_text("".join(json.dumps(x) + "\n" for x in items))
    sp = out / "scores.jsonl"
    done = {json.loads(l)["id"] for l in sp.read_text().splitlines() if l.strip()} if sp.exists() else set()
    todo = [x for x in items if x["id"] not in done]
    summ = probes.summary(df)
    info = {"home": a.home, "exposure": a.exposure, "raw": str(a.raw),
            "raw_md5": hashlib.md5(Path(a.raw).read_bytes()).hexdigest(), "model": a.model, "n": a.n,
            "lines": a.lines, "seed": a.seed, "k": 0.2, "file": {k: v for k, v in summ.items() if k != "activities"}}
    print(f"{a.home}: {len(items)} chunks, {len(done)} done, {len(todo)} to score", flush=True)
    if not todo:
        (out / "config.json").write_text(json.dumps(info, indent=2))
        return
    tok, model, dtype = load(a.model)
    import transformers
    import torch
    info.update({"dtype": dtype, "transformers": transformers.__version__, "torch": torch.__version__,
                 "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})
    (out / "config.json").write_text(json.dumps(info, indent=2))
    t0 = time.time()
    with open(sp, "a") as fh:
        for j, x in enumerate(todo, 1):
            rec = {"id": x["id"], "year": x["year"]}
            for v in ("real", "redrawn", "donor"):
                lp, spans = token_logprobs(tok, model, x[f"text_{v}"])
                st = mink.stats(lp, spans, x[f"text_{v}"], [tuple(s) for s in x[f"spans_{v}"]])
                rec.update({f"{k}_{v}": val for k, val in st.items()})
            fh.write(json.dumps(rec) + "\n")
            if j % 20 == 0:
                fh.flush()
                print(f"  {j}/{len(todo)}, {(time.time() - t0) / j:.2f} s per chunk", flush=True)
    print(f"done in {time.time() - t0:.0f} s -> {sp}", flush=True)


if __name__ == "__main__":
    main()
