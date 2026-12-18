"""Unit tests for src/agents/llm_client.py's model-resolution and request-building
logic. Every test here monkeypatches the module's HTTP helpers (`_http_get_json`/
`_http_post_json`) -- none of them make a real network call, so this file runs
identically whether or not Ollama is installed on the machine running the suite (the
ONE real call lives in tests/test_ollama_integration.py, kept separate on purpose).
"""

import os

from src.agents import llm_client


class _EnvVar:
    """Manual monkeypatch for a single environment variable: sets it on enter, restores
    the prior value (or removes it) on exit."""

    def __init__(self, name, value):
        self.name, self.value = name, value
        self._had_prior, self._prior = False, None

    def __enter__(self):
        self._had_prior = self.name in os.environ
        self._prior = os.environ.get(self.name)
        if self.value is None:
            os.environ.pop(self.name, None)
        else:
            os.environ[self.name] = self.value
        return self

    def __exit__(self, *exc):
        if self._had_prior:
            os.environ[self.name] = self._prior
        else:
            os.environ.pop(self.name, None)


class _Patched:
    def __init__(self, module, name, replacement):
        self.module, self.name, self.replacement = module, name, replacement

    def __enter__(self):
        self._original = getattr(self.module, self.name)
        setattr(self.module, self.name, self.replacement)
        return self

    def __exit__(self, *exc):
        setattr(self.module, self.name, self._original)


# --- model resolution: env var override -------------------------------------------- #


def test_env_var_override_is_used_as_is_without_querying_ollama():
    calls = {"n": 0}

    def fake_get(url, timeout):
        calls["n"] += 1
        return {"models": []}

    with _EnvVar(llm_client.QWEN_MODEL_ENV_VAR, "some-custom-qwen-tag"), \
         _Patched(llm_client, "_http_get_json", fake_get):
        model = llm_client.resolve_qwen_model()

    assert model == "some-custom-qwen-tag"
    assert calls["n"] == 0  # override short-circuits discovery entirely


# --- model resolution: auto-discovery ------------------------------------------------ #


def test_auto_discovery_prefers_qwen3_family_over_qwen2_when_both_installed():
    def fake_get(url, timeout):
        return {"models": [{"name": "qwen2.5:3b"}, {"name": "qwen3:8b"}, {"name": "llama3:8b"}]}

    with _EnvVar(llm_client.QWEN_MODEL_ENV_VAR, None), \
         _Patched(llm_client, "_http_get_json", fake_get):
        model = llm_client.resolve_qwen_model()

    assert model == "qwen3:8b"


def test_auto_discovery_falls_back_to_qwen2_when_no_qwen3_installed():
    def fake_get(url, timeout):
        return {"models": [{"name": "qwen2.5:3b"}, {"name": "llama3:8b"}]}

    with _EnvVar(llm_client.QWEN_MODEL_ENV_VAR, None), \
         _Patched(llm_client, "_http_get_json", fake_get):
        model = llm_client.resolve_qwen_model()

    assert model == "qwen2.5:3b"


def test_auto_discovery_raises_when_no_qwen_model_is_installed():
    def fake_get(url, timeout):
        return {"models": [{"name": "llama3:8b"}, {"name": "mistral:7b"}]}

    with _EnvVar(llm_client.QWEN_MODEL_ENV_VAR, None), \
         _Patched(llm_client, "_http_get_json", fake_get):
        try:
            llm_client.resolve_qwen_model()
            assert False, "expected QwenModelNotFoundError"
        except llm_client.QwenModelNotFoundError:
            pass


def test_discovery_failure_raises_ollama_unavailable_not_a_bare_exception():
    def fake_get(url, timeout):
        raise ConnectionError("connection refused")

    with _EnvVar(llm_client.QWEN_MODEL_ENV_VAR, None), \
         _Patched(llm_client, "_http_get_json", fake_get):
        try:
            llm_client.resolve_qwen_model()
            assert False, "expected OllamaUnavailableError"
        except llm_client.OllamaUnavailableError:
            pass


def test_list_installed_models_returns_names_actually_present_in_the_response():
    def fake_get(url, timeout):
        assert url == f"{llm_client.OLLAMA_BASE_URL}/api/tags"
        return {"models": [{"name": "qwen3:8b"}, {"name": "phi3:mini"}]}

    with _Patched(llm_client, "_http_get_json", fake_get):
        names = llm_client.list_installed_models()

    assert names == ["qwen3:8b", "phi3:mini"]


# --- generation request/response shape ------------------------------------------------ #


def test_generate_posts_the_expected_payload_shape_and_returns_the_response_field():
    captured = {}

    def fake_post(url, payload, timeout):
        captured["url"] = url
        captured["payload"] = payload
        return {"response": "hello from qwen", "done": True}

    with _Patched(llm_client, "_http_post_json", fake_post):
        text = llm_client._generate("qwen3:8b", "sys prompt", "user prompt")

    assert text == "hello from qwen"
    assert captured["url"] == f"{llm_client.OLLAMA_BASE_URL}/api/generate"
    assert captured["payload"] == {
        "model": "qwen3:8b", "system": "sys prompt", "prompt": "user prompt",
        "stream": False, "think": False, "format": llm_client._RECOMMENDATION_JSON_SCHEMA,
    }


def test_generate_requests_structured_json_schema_and_disables_thinking():
    """Regression for the real qwen3:8b failure: the plain string format 'json' let the
    model return a {"role","content"} chat envelope, and 'think': false alone hung. The
    fix sends an explicit JSON Schema object as `format` plus think=false."""

    captured = {}

    def fake_post(url, payload, timeout):
        captured["payload"] = payload
        return {"response": '{"summary_text": "ok", "key_findings": [], "risk_notes": [], '
                            '"recommendation": "", "claims": []}', "done": True}

    with _Patched(llm_client, "_http_post_json", fake_post):
        llm_client._generate("qwen3:8b", "sys", "user")

    fmt = captured["payload"]["format"]
    assert isinstance(fmt, dict), "format must be an explicit JSON Schema object, not the string 'json'"
    assert fmt.get("type") == "object"
    assert set(fmt["required"]) == {"summary_text", "key_findings", "risk_notes", "recommendation", "claims"}
    claim_item = fmt["properties"]["claims"]["items"]
    assert set(claim_item["properties"]) == {"text", "fact_ids", "value", "unit", "currency", "scale"}
    # currency is required (nullable) so the schema matches verify_claims Gate 1.
    assert set(claim_item["required"]) == {"text", "fact_ids", "value", "unit", "currency", "scale"}
    assert captured["payload"]["think"] is False


def test_generate_raises_ollama_unavailable_on_connection_failure():
    def fake_post(url, payload, timeout):
        raise ConnectionError("refused")

    with _Patched(llm_client, "_http_post_json", fake_post):
        try:
            llm_client._generate("qwen3:8b", "s", "u")
            assert False, "expected OllamaUnavailableError"
        except llm_client.OllamaUnavailableError:
            pass


def test_generate_raises_on_unexpected_response_shape():
    def fake_post(url, payload, timeout):
        return {"unexpected": "shape"}

    with _Patched(llm_client, "_http_post_json", fake_post):
        try:
            llm_client._generate("qwen3:8b", "s", "u")
            assert False, "expected RuntimeError"
        except RuntimeError:
            pass


# --- default client: lazy, no I/O until invoked ---------------------------------------- #


def test_get_default_client_performs_no_io_before_being_invoked():
    def fail_if_called(url, timeout):
        assert False, "_http_get_json must not be called merely by requesting the client"

    with _Patched(llm_client, "_http_get_json", fail_if_called):
        client = llm_client.get_default_client()  # must not raise or make any call

    assert callable(client)


def test_default_client_end_to_end_with_a_fully_mocked_ollama():
    def fake_get(url, timeout):
        return {"models": [{"name": "qwen3:8b"}]}

    def fake_post(url, payload, timeout):
        assert payload["model"] == "qwen3:8b"
        return {"response": '{"summary_text": "ok"}', "done": True}

    with _EnvVar(llm_client.QWEN_MODEL_ENV_VAR, None), \
         _Patched(llm_client, "_http_get_json", fake_get), \
         _Patched(llm_client, "_http_post_json", fake_post):
        client = llm_client.get_default_client()
        result = client("sys", "user")

    assert result == '{"summary_text": "ok"}'
