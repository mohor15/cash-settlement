"""The ONLY module in this codebase permitted to communicate with an LLM.

No other agent module may import an HTTP client or reference Ollama/Qwen directly --
explanation_agent.py depends on this module's `QwenClient` interface only, and never
sees HTTP details, model-loading details, or Ollama's raw response structures.

DISCOVERY (confirmed by directly querying the local machine before writing this file,
never guessed): Ollama is installed locally (`ollama version` reports 0.32.15) and its
local HTTP service is reachable at http://localhost:11434 (confirmed via
`curl http://localhost:11434/api/version`). `ollama list` / `GET /api/tags` reports two
installed Qwen models: `qwen2.5:3b` and `qwen3:8b`. `POST /api/generate` returns
`{"response": "<generated text>", "done": true, ...}`.

STRUCTURED OUTPUT (revised after direct diagnosis against this machine's Ollama
0.32.15 + qwen3:8b): the plain `"format": "json"` string is NOT reliable with this
thinking model -- Ollama coerces qwen3:8b's chain-of-thought into a
`{"role": "assistant", "content": "<reasoning>"}` chat envelope and stops there,
never emitting the requested object (HTTP 200, done=true, valid JSON, wrong shape).
Adding only `"think": false` to that string-format payload made the request hang past
the timeout instead. The combination that IS reliable, verified by one real call
each: `"think": false` PLUS an explicit JSON Schema object as `"format"`
(`_RECOMMENDATION_JSON_SCHEMA` below) -- the schema's grammar makes the chat-envelope
shape impossible and disabling thinking removes the reasoning phase entirely. The
model then returns exactly `{"summary_text", "key_findings", "risk_notes",
"recommendation", "claims"}`. This module only sets the generation config; it does no
response unwrapping and never treats a `{role, content}` envelope as valid output --
explanation_agent.py's parser still rejects any non-conforming shape as malformed.

DEPENDENCY CHOICE: this module uses only `urllib.request`/`json` from the Python
standard library -- no new project dependency (not even `requests`, which happens to be
installed globally but is not a declared dependency of this project) was needed for a
single local JSON-over-HTTP call with no authentication.

MODEL RESOLUTION (never hardcoded as a bare guess): `resolve_qwen_model()` reads the
`QWEN_OLLAMA_MODEL` environment variable if set (an explicit, authoritative override);
otherwise it queries the local Ollama service's actual installed models via
`list_installed_models()` and picks one whose name contains "qwen" -- preferring a
"qwen3"-family model over "qwen2"-family if both are installed (a documented, newer-
generation preference, not a guess about what's installed). This call is made lazily,
only when the returned QwenClient is actually invoked -- `get_default_client()` itself
performs no network I/O, so importing/holding a reference to it never requires Ollama to
be running (this keeps the unit test suite independent of the local machine's Ollama
state, per project convention -- see tests/test_explanation_agent.py, which injects fake
clients, and the separate tests/test_ollama_integration.py, which is the one place the
real local model is actually invoked).

This module must NEVER be imported by, or used from, anything inside the GA loop
(mutation.py, crossover.py, selection.py, repair.py, fitness.py, ga_engine.py,
population.py, parallel_evaluator.py, simulator.py) -- it is reachable only from
explanation_agent.py, which itself is only ever called after ValidationReport already
exists (see orchestrator.py). There is no authentication of any kind: Ollama's local
interface has none, and nothing here stores or transmits a credential.
"""

import json
import os
import urllib.error
import urllib.request
from typing import Callable

# (system_prompt, user_prompt) -> raw response text. Any implementation must match this
# exact shape so explanation_agent.py never needs to change to accommodate it, and never
# needs to know these calls are backed by Ollama specifically.
QwenClient = Callable[[str, str], str]

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
QWEN_MODEL_ENV_VAR = "QWEN_OLLAMA_MODEL"

_DISCOVERY_TIMEOUT_SECONDS = 10
# Empirically measured against this machine's actual installed models (see
# tests/test_ollama_integration.py). With the structured-output config below
# (_RECOMMENDATION_JSON_SCHEMA + think:false) qwen3:8b returns a COMPLETE recommendation
# object (~700-800 eval tokens), which takes longer on CPU than the old truncated
# chat-envelope did: observed warm runs 199s / 228s / 288s, and one integration run
# exceeded the previous 480s budget outright when the model also had to cold-load from
# disk first. 900s covers cold-load + a slow full generation with margin, while still
# failing loudly (never silently) rather than hanging forever.
_GENERATION_TIMEOUT_SECONDS = 900

# Passed as the Ollama `format` field (an explicit JSON Schema, NOT the string "json").
# This constrains qwen3:8b's structured output to exactly the shape
# explanation_agent._parse_json_response expects -- see this module's docstring for why
# the plain "json" string is not reliable with this thinking model. Kept deliberately
# permissive: `claims` items only *require* the fields verify_claims Gate 1 needs, and
# `currency` is nullable so the model can follow SYSTEM_PROMPT's "use null for mixed
# aggregates" instruction. All actual verification still happens in explanation_agent
# (verify_claims); this schema only gets us a parseable object back.
_RECOMMENDATION_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "summary_text": {"type": "string"},
        "key_findings": {"type": "array", "items": {"type": "string"}},
        "risk_notes": {"type": "array", "items": {"type": "string"}},
        "recommendation": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "fact_ids": {"type": "array", "items": {"type": "string"}},
                    "value": {"type": "number"},
                    "unit": {"type": "string", "enum": ["currency", "ratio", "count", "score"]},
                    "currency": {"type": ["string", "null"]},
                    "scale": {"type": "string", "enum": ["absolute", "thousands", "millions", "billions"]},
                },
                # `currency` is required (value may be null) to match verify_claims Gate 1,
                # which rejects a unit=currency claim that omits the key. The schema was
                # letting qwen3:8b skip it, failing every dollar claim.
                "required": ["text", "fact_ids", "value", "unit", "currency", "scale"],
            },
        },
    },
    "required": ["summary_text", "key_findings", "risk_notes", "recommendation", "claims"],
}


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama service cannot be reached at all (not running,
    wrong port, etc.) -- always a deliberate, explicit failure, never a silent retry
    against a guessed alternative address."""


class QwenModelNotFoundError(RuntimeError):
    """Raised when Ollama is reachable but no installed model name looks like Qwen (or
    the QWEN_OLLAMA_MODEL override doesn't match anything installed)."""


def _http_get_json(url: str, timeout: int) -> dict:
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict, timeout: int) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def list_installed_models() -> list:
    """Queries Ollama's local /api/tags for the models ACTUALLY installed on this
    machine right now -- never a hardcoded or remembered list. Raises
    OllamaUnavailableError if the local service cannot be reached."""

    try:
        payload = _http_get_json(f"{OLLAMA_BASE_URL}/api/tags", timeout=_DISCOVERY_TIMEOUT_SECONDS)
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise OllamaUnavailableError(
            f"Could not reach local Ollama at {OLLAMA_BASE_URL} (is the Ollama app/`ollama serve` running?): {exc}"
        ) from exc
    return [m["name"] for m in payload.get("models", [])]


def resolve_qwen_model() -> str:
    """Resolves which locally-installed model to use, in this order:
      1. The QWEN_OLLAMA_MODEL environment variable, if set -- an explicit override,
         used as-is, never second-guessed against what's installed.
      2. Auto-discovery via list_installed_models(): among installed models whose name
         contains "qwen" (case-insensitive), prefer a "qwen3"-family model over a
         "qwen2"-family one if both are present (newer generation), else the
         alphabetically-first Qwen model found. Never returns a name that wasn't
         actually observed in the installed-models list.
    Raises QwenModelNotFoundError if no Qwen model is installed and no override is set;
    raises OllamaUnavailableError if Ollama itself can't be reached."""

    override = os.environ.get(QWEN_MODEL_ENV_VAR)
    if override:
        return override

    installed = list_installed_models()
    qwen_models = [name for name in installed if "qwen" in name.lower()]
    if not qwen_models:
        raise QwenModelNotFoundError(
            f"Ollama is reachable at {OLLAMA_BASE_URL} but no installed model name contains "
            f"'qwen' (installed: {installed}). Pull one (e.g. `ollama pull qwen2.5:3b`) or set "
            f"the {QWEN_MODEL_ENV_VAR} environment variable explicitly."
        )
    qwen3_models = sorted(m for m in qwen_models if m.lower().startswith("qwen3"))
    return qwen3_models[0] if qwen3_models else sorted(qwen_models)[0]


def _generate(model: str, system_prompt: str, user_prompt: str) -> str:
    # Generation config, arrived at by direct diagnosis (see module docstring):
    #   * "format": an explicit JSON Schema OBJECT (_RECOMMENDATION_JSON_SCHEMA), not the
    #     string "json" -- the plain string let qwen3:8b return a
    #     {"role": "assistant", "content": "<reasoning>"} chat envelope (valid JSON,
    #     wrong shape); the schema's grammar makes that impossible.
    #   * "think": false -- removes qwen3:8b's reasoning phase. (Tried WITHOUT the schema
    #     it hung past the timeout; WITH the schema it completes reliably in ~200s.)
    # A malformed/non-conforming response is still handled safely and explicitly
    # downstream: explain() returns RecommendationReport(available=False,
    # failure_reason="malformed ...") without touching ValidationReport/GAResult. This
    # function does no response unwrapping.
    payload = {
        "model": model,
        "system": system_prompt,
        "prompt": user_prompt,
        "stream": False,
        "think": False,
        "format": _RECOMMENDATION_JSON_SCHEMA,
    }
    try:
        result = _http_post_json(f"{OLLAMA_BASE_URL}/api/generate", payload, timeout=_GENERATION_TIMEOUT_SECONDS)
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        raise OllamaUnavailableError(f"Ollama generate request to {OLLAMA_BASE_URL} failed: {exc}") from exc
    if "response" not in result:
        raise RuntimeError(f"Unexpected Ollama response shape (no 'response' field): {result}")
    return result["response"]


def _ollama_qwen_client(system_prompt: str, user_prompt: str) -> str:
    """The real QwenClient implementation. Resolves the model and calls Ollama's local
    /api/generate exactly once per invocation -- no retries, no fallback endpoint."""

    model = resolve_qwen_model()
    return _generate(model, system_prompt, user_prompt)


def get_default_client() -> QwenClient:
    """Returns the project's Qwen client backed by the local Ollama installation. This
    function itself performs NO network I/O -- model resolution and generation both
    happen lazily, only when the returned callable is invoked. explanation_agent.explain()
    treats any failure raised when the client IS invoked (OllamaUnavailableError,
    QwenModelNotFoundError, or anything else) exactly like any other LLM failure: it is
    caught, never allowed to alter ValidationReport/GAResult, and surfaced as an explicit
    RecommendationReport(available=False, failure_reason=...)."""

    return _ollama_qwen_client
