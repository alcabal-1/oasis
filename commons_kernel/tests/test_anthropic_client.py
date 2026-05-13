"""Tests for AnthropicModelClient.

Mock-based — no real API calls. Validates that:
  - request is constructed with the expected parameters
  - env-var ANTHROPIC_API_KEY is honored
  - missing API key raises a helpful error
  - response text extraction handles the canonical and dict shapes
  - SDK exceptions surface as ModelClientError
"""

from typing import Any, List
from unittest.mock import MagicMock, patch

import pytest

from commons_kernel.harness import ModelClientError
from commons_kernel.harness.anthropic_client import (
    DEFAULT_MODEL,
    AnthropicModelClient,
    _extract_text,
)


class _FakeBlock:
    def __init__(self, text: str) -> None:
        self.text = text


class _FakeResponse:
    def __init__(self, content_blocks: List[Any]) -> None:
        self.content = content_blocks


# ---------- text extraction --------------------------------------------------


def test_extract_text_canonical_shape() -> None:
    response = _FakeResponse([_FakeBlock("hello world")])
    assert _extract_text(response) == "hello world"


def test_extract_text_skips_empty_blocks() -> None:
    response = _FakeResponse([_FakeBlock(""), _FakeBlock("real text")])
    assert _extract_text(response) == "real text"


def test_extract_text_dict_shape_fallback() -> None:
    response = {"content": [{"text": "dict-shaped"}]}
    assert _extract_text(response) == "dict-shaped"


def test_extract_text_raises_on_empty_response() -> None:
    response = _FakeResponse([])
    with pytest.raises(ModelClientError, match="Could not extract"):
        _extract_text(response)


# ---------- request construction --------------------------------------------


def _build_client_with_mock_sdk() -> tuple[AnthropicModelClient, MagicMock]:
    client = AnthropicModelClient(api_key="test-key-not-real")
    mock_sdk = MagicMock()
    mock_response = _FakeResponse([_FakeBlock("response body")])
    mock_sdk.messages.create.return_value = mock_response
    client._client = mock_sdk  # bypass lazy SDK init
    return client, mock_sdk


def test_complete_passes_through_system_and_user() -> None:
    client, sdk = _build_client_with_mock_sdk()
    result = client.complete(system="SYS", user="USR")
    assert result == "response body"
    call_kwargs = sdk.messages.create.call_args.kwargs
    assert call_kwargs["system"] == "SYS"
    assert call_kwargs["messages"] == [{"role": "user", "content": "USR"}]


def test_complete_passes_through_temperature_and_max_tokens() -> None:
    client, sdk = _build_client_with_mock_sdk()
    client.complete(system="x", user="y", temperature=0.3, max_tokens=1024)
    call_kwargs = sdk.messages.create.call_args.kwargs
    assert call_kwargs["temperature"] == 0.3
    assert call_kwargs["max_tokens"] == 1024


def test_complete_uses_configured_model() -> None:
    client = AnthropicModelClient(model="claude-haiku-4-5-20251001", api_key="k")
    sdk = MagicMock()
    sdk.messages.create.return_value = _FakeResponse([_FakeBlock("ok")])
    client._client = sdk
    client.complete(system="x", user="y")
    assert sdk.messages.create.call_args.kwargs["model"] == "claude-haiku-4-5-20251001"


def test_default_model_is_sonnet_unless_env_overrides(monkeypatch) -> None:
    monkeypatch.delenv("COMMONS_KERNEL_MODEL", raising=False)
    client = AnthropicModelClient(api_key="k")
    assert client.model == DEFAULT_MODEL == "claude-sonnet-4-6"


def test_env_var_overrides_default_model(monkeypatch) -> None:
    monkeypatch.setenv("COMMONS_KERNEL_MODEL", "claude-opus-4-7")
    client = AnthropicModelClient(api_key="k")
    assert client.model == "claude-opus-4-7"


# ---------- env / SDK init --------------------------------------------------


def test_missing_api_key_raises(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = AnthropicModelClient()
    # Force SDK init path
    with pytest.raises(ModelClientError, match="ANTHROPIC_API_KEY not set"):
        # Patch the import so we don't actually depend on anthropic for this test
        with patch.dict("sys.modules", {"anthropic": MagicMock()}):
            client._get_client()


def test_env_var_api_key_is_used(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    client = AnthropicModelClient()
    mock_anthropic = MagicMock()
    mock_anthropic.Anthropic = MagicMock(return_value="constructed-client")
    with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
        result = client._get_client()
        assert result == "constructed-client"
        mock_anthropic.Anthropic.assert_called_once_with(api_key="env-key")


def test_explicit_api_key_overrides_env(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    client = AnthropicModelClient(api_key="explicit-key")
    mock_anthropic = MagicMock()
    with patch.dict("sys.modules", {"anthropic": mock_anthropic}):
        client._get_client()
        mock_anthropic.Anthropic.assert_called_once_with(api_key="explicit-key")


# ---------- error wrapping --------------------------------------------------


def test_sdk_exceptions_surface_as_model_client_error() -> None:
    client, sdk = _build_client_with_mock_sdk()
    sdk.messages.create.side_effect = RuntimeError("rate limited")
    with pytest.raises(ModelClientError, match="rate limited"):
        client.complete(system="x", user="y")


def test_missing_anthropic_package_raises_helpful_error(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    client = AnthropicModelClient()
    # Simulate the SDK being missing
    with patch.dict("sys.modules", {"anthropic": None}):
        with pytest.raises(ModelClientError, match="anthropic SDK not installed"):
            client._get_client()
