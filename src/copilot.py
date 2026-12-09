"""Layer 4c: Compliance Copilot - Gemini answers policy questions and writes an executive summary.

Controls around the LLM (this is the point of the layer, see policy s.9):
  * every prompt is PII-masked locally before it is sent (pii_guard.mask)
  * answers come only from retrieved policy text, with section citations (retrieval = local TF-IDF)
  * every call is logged to reports/genai_audit_log.jsonl (masked prompt, response, model, time)
  * the LLM never makes or changes a credit decision or a risk rating

Setup: put GEMINI_API_KEY=... in .env (free key from aistudio.google.com). Optional GEMINI_MODEL=...
Run:   .venv\\Scripts\\python src\\copilot.py "What happens if PSI goes above 0.25?"
"""
import json
import os
import re
import sys
from datetime import datetime, timezone
from functools import lru_cache

import httpx
import pandas as pd
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from model import ROOT
from pii_guard import mask

load_dotenv(ROOT / ".env")
POLICY = ROOT / "docs" / "credit_model_policy.md"
AUDIT_LOG = ROOT / "reports" / "genai_audit_log.jsonl"


class NoKeyError(RuntimeError):
    pass


# ---------- retrieval ----------
@lru_cache(maxsize=1)
def _index():
    sections = [s.strip() for s in re.split(r"^## ", POLICY.read_text(encoding="utf-8"), flags=re.M)[1:]]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)  # matches word variants: approves ~ approval
    return sections, vec, vec.fit_transform(sections)


def retrieve(question, k=3):
    sections, vec, matrix = _index()
    sims = cosine_similarity(vec.transform([question]), matrix)[0]
    return [sections[i] for i in sims.argsort()[::-1][:k] if sims[i] > 0]


# ---------- Gemini ----------
@lru_cache(maxsize=1)
def _client_and_model():
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise NoKeyError("No GEMINI_API_KEY in .env - get a free key at aistudio.google.com")
    from google import genai
    from google.genai import types
    # No SDK retries (default 5 with backoff = ~15s per busy model): _call falls back to the next model instead.
    client = genai.Client(api_key=key, http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=1), timeout=20_000))  # ms; overloaded models can hang
    # Model names change often: stable Flash models newest first, then Flash-Lite (separate free quota).
    names = [m.name.removeprefix("models/") for m in client.models.list()
             if "generateContent" in (m.supported_actions or [])]
    def newest(pattern):
        return sorted((n for n in names if re.fullmatch(pattern, n)),
                      key=lambda n: [int(x) for x in re.findall(r"\d+", n)], reverse=True)
    pinned = os.getenv("GEMINI_MODEL")
    ordered = newest(r"gemini-[\d.]+-flash") + newest(r"gemini-[\d.]+-flash-lite")
    return client, ([pinned] if pinned else []) + [n for n in ordered if n != pinned] or names[:1]


# Free tier: models get overloaded (503/504), rate-limited (429), retired (404) or hang - try the next one.
FALLBACK_CODES = {404, 408, 429, 500, 502, 503, 504}


class AllModelsBusyError(RuntimeError):
    pass


def _call(task, prompt, pii_found):
    from google.genai import errors
    client, models = _client_and_model()
    for model in models:
        try:
            text = client.models.generate_content(model=model, contents=prompt).text
            break
        except (errors.APIError, httpx.TimeoutException) as e:
            if getattr(e, "code", 408) not in FALLBACK_CODES:  # e.g. 400/403 bad key: fail loudly
                raise
    else:
        raise AllModelsBusyError("All free Gemini models are busy or rate-limited right now - try again in a minute.")
    AUDIT_LOG.parent.mkdir(exist_ok=True)
    with AUDIT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "task": task, "model": model,
                            "pii_masked": pii_found, "prompt_sent": prompt, "response": text}) + "\n")
    return text


def ask(question):
    """Answer a policy question. Returns dict with answer, masked question, sources, PII found."""
    masked_q, found = mask(question)
    sources = retrieve(re.sub(r"<[A-Z_]+>", " ", masked_q))  # mask placeholders skew the text match
    if not sources:
        return {"answer": "The policy does not cover this question.", "masked_question": masked_q,
                "pii_found": found, "sources": []}
    context = "\n\n".join("[Section {}]\n{}".format(*s.split("\n", 1)) for s in sources)
    prompt = ("You are a compliance assistant for a bank's credit-risk team. Answer ONLY from the policy "
              "sections below. Cite section numbers like (s.6). If the answer is not in them, say so. "
              "Use plain English a non-technical manager understands, under 150 words.\n\n"
              f"POLICY SECTIONS:\n{context}\n\nQUESTION: {masked_q}")
    return {"answer": _call("policy_qa", prompt, found), "masked_question": masked_q,
            "pii_found": found, "sources": [s.split("\n", 1)[0] for s in sources]}


def executive_summary():
    """Plain-English summary of the risk register for a non-technical audience."""
    reg = pd.read_csv(ROOT / "reports" / "risk_register.csv")
    table, found = mask(reg[["risk_id", "area", "rating", "status", "finding", "recommended_control"]]
                        .to_csv(index=False))
    prompt = ("You are a risk consultant writing for a bank's Chief Risk Officer, who is not technical. "
              "Using ONLY the risk register below, write: (1) a 3-sentence overall conclusion, "
              "(2) the top 3 open issues and why they matter in business terms, (3) recommended next steps "
              "with owners. Refer to risk IDs. No jargon (explain PSI, SHAP, Gini if used). Under 250 words. "
              "Do not invent numbers.\n\nRISK REGISTER (CSV):\n" + table)
    return _call("executive_summary", prompt, found)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Our model approves 45% of under-30s but 88% of over-60s. What must we do?"
    try:
        print(json.dumps(ask(q), indent=2))
    except NoKeyError as e:
        print(e, "\nRetrieved sections:", [s.split("\n", 1)[0] for s in retrieve(q)])
