import json

import httpx
import pytest

from any_llm.any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.exceptions import AuthenticationError, ModelNotFoundError
from any_llm.providers.registry import get_registry_config, get_registry_provider_class

RapidmlxProvider = get_registry_provider_class("rapidmlx")


def test_provider_metadata() -> None:
    provider = RapidmlxProvider()
    assert provider.PROVIDER_NAME == "rapidmlx"
    assert provider.API_BASE == "http://127.0.0.1:8000/v1"
    assert provider.ENV_API_KEY_NAME == "RAPIDMLX_API_KEY"
    assert provider.ENV_API_BASE_NAME == "RAPIDMLX_API_BASE"
    assert provider.PROVIDER_DOCUMENTATION_URL == "https://github.com/raullenchai/Rapid-MLX"


def test_provider_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # `rapid-mlx serve` accepts keyless requests unless it was started with --api-key,
    # so an unset key must not raise MissingApiKeyError (the vLLM/llama.cpp convention).
    monkeypatch.delenv("RAPIDMLX_API_KEY", raising=False)
    provider = RapidmlxProvider()
    assert provider._verify_and_set_api_key(None) == "no-key-required"
    assert provider.client.api_key == "no-key-required"


def test_provider_with_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # A server exposed beyond localhost is started with --api-key; that key must be sent.
    monkeypatch.delenv("RAPIDMLX_API_KEY", raising=False)
    provider = RapidmlxProvider(api_key="test-api-key")
    assert provider._verify_and_set_api_key("test-api-key") == "test-api-key"
    assert provider.client.api_key == "test-api-key"


def test_api_key_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAPIDMLX_API_KEY", "env-key")
    provider = RapidmlxProvider()
    assert provider._verify_and_set_api_key(None) == "env-key"
    assert provider.client.api_key == "env-key"


def test_explicit_api_key_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAPIDMLX_API_KEY", "env-key")
    provider = RapidmlxProvider(api_key="explicit-key")
    assert provider._verify_and_set_api_key("explicit-key") == "explicit-key"


def test_api_base_default_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAPIDMLX_API_BASE", raising=False)
    provider = RapidmlxProvider()
    assert provider._resolve_api_base(None) is None
    assert str(provider.client.base_url).rstrip("/") == "http://127.0.0.1:8000/v1"


def test_api_base_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Without --port the server binds the first free port in 8000-8009, so the
    # base has to be overridable without touching the row.
    monkeypatch.setenv("RAPIDMLX_API_BASE", "http://127.0.0.1:8003/v1")
    provider = RapidmlxProvider()
    assert provider._resolve_api_base(None) == "http://127.0.0.1:8003/v1"
    assert str(provider.client.base_url).rstrip("/") == "http://127.0.0.1:8003/v1"


def test_explicit_api_base_takes_precedence_over_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAPIDMLX_API_BASE", "http://127.0.0.1:8003/v1")
    provider = RapidmlxProvider(api_base="http://rapid.internal:9000/v1")
    assert provider._resolve_api_base("http://rapid.internal:9000/v1") == "http://rapid.internal:9000/v1"
    assert str(provider.client.base_url).rstrip("/") == "http://rapid.internal:9000/v1"


def test_capability_flags() -> None:
    # The conservative gateway baseline: what an OpenAI-compatible row claims by default.
    assert RapidmlxProvider.SUPPORTS_COMPLETION
    assert RapidmlxProvider.SUPPORTS_COMPLETION_STREAMING
    assert RapidmlxProvider.SUPPORTS_LIST_MODELS
    # Rapid-MLX exposes /v1/responses and reasoning models, but neither flag is set
    # until a live run has exercised them.
    assert not RapidmlxProvider.SUPPORTS_RESPONSES
    assert not RapidmlxProvider.SUPPORTS_COMPLETION_REASONING
    assert not RapidmlxProvider.SUPPORTS_COMPLETION_IMAGE
    assert not RapidmlxProvider.SUPPORTS_COMPLETION_PDF
    assert not RapidmlxProvider.SUPPORTS_EMBEDDING
    assert not RapidmlxProvider.SUPPORTS_MODERATION
    assert not RapidmlxProvider.SUPPORTS_BATCH
    assert not RapidmlxProvider.SUPPORTS_IMAGE_GENERATION
    assert not RapidmlxProvider.SUPPORTS_RERANK
    assert not RapidmlxProvider.SUPPORTS_DECIDE


def test_registered_in_registry_and_loader() -> None:
    assert get_registry_config("rapidmlx") is not None
    assert AnyLLM.get_provider_class("rapidmlx") is RapidmlxProvider
    assert "rapidmlx" in AnyLLM.get_supported_providers()
    assert "rapidmlx" in AnyLLM.get_registry_provider_names()
    # A community row has no LLMProvider member; the name still resolves through the enum type.
    assert LLMProvider("rapidmlx") == "rapidmlx"
    assert "rapidmlx" not in {member.value for member in LLMProvider}


def test_create_resolves_without_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAPIDMLX_API_KEY", raising=False)
    provider = AnyLLM.create("rapidmlx")
    assert provider.PROVIDER_NAME == "rapidmlx"
    assert provider.client.api_key == "no-key-required"


@pytest.mark.asyncio
async def test_completion_routes_to_chat_completions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAPIDMLX_API_KEY", raising=False)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-rapid",
                "object": "chat.completion",
                "created": 1767225600,
                "model": "qwen3.5-4b-4bit",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = RapidmlxProvider(http_client=http_client)
    try:
        completion = await provider.acompletion(
            model="qwen3.5-4b-4bit", messages=[{"role": "user", "content": "Say hi"}]
        )
    finally:
        await http_client.aclose()

    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer no-key-required"
    body = json.loads(requests[0].content)
    assert body["model"] == "qwen3.5-4b-4bit"
    assert body["messages"] == [{"role": "user", "content": "Say hi"}]
    assert completion.choices[0].message.content == "Hi"


@pytest.mark.asyncio
async def test_streaming_yields_deltas_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RAPIDMLX_API_KEY", raising=False)
    requests: list[httpx.Request] = []
    chunks = [
        {"delta": {"role": "assistant", "content": "One"}, "finish_reason": None},
        {"delta": {"content": ", two"}, "finish_reason": None},
        {"delta": {"content": ", three"}, "finish_reason": "stop"},
    ]
    sse = b"".join(
        b"data: "
        + json.dumps(
            {
                "id": "chatcmpl-rapid",
                "object": "chat.completion.chunk",
                "created": 1767225600,
                "model": "qwen3.5-4b-4bit",
                "choices": [{"index": 0, **chunk}],
            }
        ).encode()
        + b"\n\n"
        for chunk in chunks
    ) + b"data: [DONE]\n\n"

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse)

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = RapidmlxProvider(http_client=http_client)
    try:
        stream = await provider.acompletion(
            model="qwen3.5-4b-4bit", messages=[{"role": "user", "content": "Count to 3"}], stream=True
        )
        text = [chunk.choices[0].delta.content async for chunk in stream if chunk.choices]
    finally:
        await http_client.aclose()

    assert requests[0].url.path == "/v1/chat/completions"
    assert json.loads(requests[0].content)["stream"] is True
    assert "".join(part or "" for part in text) == "One, two, three"


@pytest.mark.asyncio
async def test_list_models_reads_the_served_model_names() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"id": "qwen3.5-4b-4bit", "object": "model", "created": 1767225600, "owned_by": "rapidmlx"},
                ],
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = RapidmlxProvider(http_client=http_client)
    try:
        models = await provider.alist_models()
    finally:
        await http_client.aclose()

    assert [model.id for model in models] == ["qwen3.5-4b-4bit"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (401, AuthenticationError),
        (404, ModelNotFoundError),
    ],
)
async def test_http_failures_classify_like_other_openai_compatible_rows(
    status: int, expected: type[Exception]
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": f"status {status}", "type": "error"}})

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = RapidmlxProvider(http_client=http_client, unified_exceptions=True)
    try:
        with pytest.raises(expected):
            await provider.acompletion(model="qwen3.5-4b-4bit", messages=[{"role": "user", "content": "hi"}])
    finally:
        await http_client.aclose()
