"""Commons Kernel — AnthropicModelClient (production LLMRunner adapter).

Thin adapter from the Kernel's ModelClient Protocol onto Anthropic's
Messages API. Lazy-imports `anthropic` so sessions that don't need an
LLM don't take the dep.

Default model: claude-sonnet-4-6 (good reasoning, modest cost). Override
via constructor or env var COMMONS_KERNEL_MODEL. Reads ANTHROPIC_API_KEY
from env unless explicitly passed.

Usage:
    from commons_kernel.harness import LLMRunner
    from commons_kernel.harness.anthropic_client import AnthropicModelClient

    runner = LLMRunner(client=AnthropicModelClient())
    # ... pass runner to run_comparative()

Cost discipline: this module does NOT cap calls or estimate cost; the
operator is expected to choose runs_per_species and species lineup
deliberately. The Kernel reports every call's input/output via the
provenance hash, so you can audit after the fact.

License: AGPL-3.0
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

from commons_kernel.harness.model_client import ModelClientError


DEFAULT_MODEL = "claude-sonnet-4-6"
DEFAULT_TIMEOUT_SECONDS = 120.0


@dataclass
class AnthropicModelClient:
    """Anthropic Messages API adapter implementing ModelClient Protocol.

    Construction does NOT make a network call; the SDK client is built
    lazily on first complete() call.
    """

    model: str = field(
        default_factory=lambda: os.environ.get(
            "COMMONS_KERNEL_MODEL", DEFAULT_MODEL
        )
    )
    api_key: Optional[str] = None
    timeout: float = DEFAULT_TIMEOUT_SECONDS
    _client: Any = None  # lazily-constructed anthropic.Anthropic

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        seed: Optional[int] = None,
    ) -> str:
        client = self._get_client()
        try:
            response = client.messages.create(
                model=self.model,
                system=system,
                messages=[{"role": "user", "content": user}],
                max_tokens=max_tokens,
                temperature=temperature,
                timeout=self.timeout,
            )
        except Exception as exc:
            raise ModelClientError(
                f"AnthropicModelClient call failed: {type(exc).__name__}: {exc}"
            ) from exc

        return _extract_text(response)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import anthropic  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ModelClientError(
                "anthropic SDK not installed. Install via "
                "commons_kernel/requirements-dev.txt: "
                "`pip install -r commons_kernel/requirements-dev.txt`"
            ) from exc

        api_key = self.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ModelClientError(
                "ANTHROPIC_API_KEY not set and no api_key passed to "
                "AnthropicModelClient. Set the env var or pass api_key= "
                "to the constructor."
            )

        self._client = anthropic.Anthropic(api_key=api_key)
        return self._client


def _extract_text(response: Any) -> str:
    """Pull the text out of an Anthropic Messages API response, robust to
    minor SDK shape changes — falls through several access patterns."""
    # The canonical shape: response.content is a list of content blocks;
    # the first text block has a .text attribute.
    try:
        for block in response.content:
            text = getattr(block, "text", None)
            if text:
                return text
    except AttributeError:
        pass

    # Fallback: dict-shaped response
    try:
        content = response["content"]
        for block in content:
            text = block.get("text")
            if text:
                return text
    except (KeyError, TypeError, AttributeError):
        pass

    raise ModelClientError(
        f"Could not extract text from Anthropic response: {response!r}"
    )
