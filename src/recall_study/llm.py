"""One client for every backend. Ollama, vLLM, OpenAI and OpenRouter all speak the OpenAI chat API,
so only the base URL and key change. `mock` answers without a model (tests, dry runs).

E-ADLLM ran Gemma 3 through Ollama and GPT-4o-mini through the OpenAI API; `ollama` + `gemma3:<size>`
is therefore the faithful setting for Phase 0.
"""
from __future__ import annotations

import ast
import difflib
import json
import os
import re
import time
from dataclasses import dataclass

BACKENDS = {
    "ollama": ("http://localhost:11434/v1", "OLLAMA_API_KEY", "ollama"),
    "vllm": ("http://localhost:8000/v1", "VLLM_API_KEY", "EMPTY"),
    "openai": (None, "OPENAI_API_KEY", None),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", None),
}


@dataclass
class Reply:
    text: str
    seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None


class Client:
    def __init__(self, backend: str, model: str, temperature: float = 0.0, max_tokens: int = 1024,
                 base_url: str | None = None, timeout: float = 300.0, retries: int = 4):
        self.backend, self.model = backend, model
        self.temperature, self.max_tokens, self.retries = temperature, max_tokens, retries
        if backend == "mock":
            self._c = None
            return
        from openai import OpenAI
        url, env, default_key = BACKENDS[backend]
        key = os.environ.get(env, default_key)
        if not key:
            raise RuntimeError(f"backend {backend}: set the {env} environment variable")
        self._c = OpenAI(base_url=base_url or url, api_key=key, timeout=timeout, max_retries=0)

    def chat(self, system: str, user: str) -> Reply:
        t = time.time()
        if self._c is None:
            return Reply(text=_mock_answer(system, user), seconds=time.time() - t)
        err = None
        for attempt in range(self.retries + 1):
            try:
                r = self._c.chat.completions.create(
                    model=self.model, temperature=self.temperature, max_tokens=self.max_tokens,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                u = getattr(r, "usage", None)
                return Reply(text=r.choices[0].message.content or "", seconds=time.time() - t,
                             prompt_tokens=getattr(u, "prompt_tokens", None),
                             completion_tokens=getattr(u, "completion_tokens", None))
            except Exception as e:  # network, rate limit, server restart: back off and retry
                err = f"{type(e).__name__}: {e}"
                time.sleep(min(60, 2 ** attempt * 2))
        return Reply(text="", seconds=time.time() - t, error=err)


# ----------------------------------------------------------------- parsing
def _norm(s: str) -> str:
    return re.sub(r"[^a-z/ ]", "", s.lower().replace("_", " ")).strip()


def match_label(s: str, classes: list[str]) -> tuple[str | None, str]:
    """Map a free-text label to a class: exact, then fuzzy (difflib ratio >= 0.8). ADL-LLM resolves
    near-misses with embedding similarity; difflib is the dependency-free stand-in and every fuzzy
    match is flagged so its effect can be checked. The cutoff is strict (0.8): at 0.6 a stray word such as
    'reasoning' already matched 'relaxing'."""
    n = _norm(s)
    lookup = {_norm(c): c for c in classes}
    if n in lookup:
        return lookup[n], "exact"
    hit = difflib.get_close_matches(n, list(lookup), n=1, cutoff=0.8)
    if hit:
        return lookup[hit[0]], "fuzzy"
    return None, "unmatched"


def parse_eadllm(text: str, classes: list[str]) -> tuple[str | None, str]:
    """JSON {'reasoning': ..., 'activity': ...}; the last object in the reply wins."""
    for blob in reversed(re.findall(r"\{[^{}]*\}", text, flags=re.S)):
        for loader in (json.loads, ast.literal_eval):
            try:
                d = loader(blob)
                if isinstance(d, dict) and "activity" in d:
                    return match_label(str(d["activity"]), classes)
            except Exception:
                pass
    m = re.findall(r"""["']activity["']\s*:\s*["']([^"']+)["']""", text)
    if m:
        lab, how = match_label(m[-1], classes)
        return lab, how + "+regex"
    return None, "no_json"


def parse_adlllm(text: str, classes: list[str]) -> tuple[str | None, str]:
    """{'activity name'} at the end of the reply (ADL-LLM's format)."""
    m = re.findall(r"\{\s*['\"]?([^{}'\"]+?)['\"]?\s*\}", text)
    if m:
        return match_label(m[-1], classes)
    return None, "no_braces"


# ----------------------------------------------------------------- mock
def _mock_answer(system: str, user: str) -> str:
    """Rule of thumb used in tests: bedroom at night -> sleeping, kitchen -> meal, else relaxing."""
    m_ = re.search(r"(?:following activities|possible activities are):(.*?)(?:\.\s|\.$|\n)", system + "\n" + user, re.S)
    acts = re.findall(r"'([^']+)'", m_.group(1)) if m_ else []
    low = user.lower()
    hour = None
    m = re.findall(r"\d{4}-\d{2}-\d{2} (\d{2}):", user) or re.findall(r"around (\d{1,2}):\d{2} ([AP]M)", user)
    if m:
        last = m[-1]
        hour = int(last[0]) % 12 + (12 if last[1] == "PM" else 0) if isinstance(last, tuple) else int(last)
    pick = None
    for cand, cond in [("sleeping", "bedroom" in low and hour is not None and (hour >= 22 or hour < 7)),
                       ("preparing meal", "kitchen" in low), ("kitchen activity", "kitchen" in low),
                       ("relaxing", True), ("relaxing on armchair", True)]:
        if cond and cand in acts:
            pick = cand
            break
    pick = pick or (acts[0] if acts else "Other")
    if "json format" in system:
        return json.dumps({"reasoning": "mock", "activity": pick})
    return f"Reasoning: mock. {{'{pick}'}}"
