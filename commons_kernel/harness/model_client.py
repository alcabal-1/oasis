"""Commons Kernel — provider-agnostic LLM ModelClient Protocol.

The Kernel's reasoning layer should not depend on any specific LLM SDK.
This module defines a minimal `complete(system, user, **params) -> str`
Protocol so the LLMRunner can plug into:

  - CAMEL-AI's BaseModelBackend (OpenAI / Qwen / DeepSeek / VLLM)
  - An Anthropic SDK adapter
  - A local-inference adapter
  - A MockModelClient for tests (this file)

Tests use MockModelClient (deterministic, no API calls, no cost).
Production wiring is a separate concern — chosen by the operator and
implemented as a thin adapter against this Protocol.

License: AGPL-3.0
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol


class ModelClient(Protocol):
    """Minimal LLM completion contract.

    Implementations MUST be side-effect-free aside from the API call,
    and MUST raise rather than silently return an empty string on
    failure. The Kernel does not assume streaming, tool-use, or
    multi-turn — one system + one user → one response string.
    """

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        seed: Optional[int] = None,
    ) -> str: ...


class ModelClientError(RuntimeError):
    """Raised when a model client fails to produce a parseable response."""


# ----- Mock client for tests ------------------------------------------------


@dataclass
class _Call:
    system: str
    user: str
    temperature: float
    max_tokens: int
    seed: Optional[int]


@dataclass
class MockModelClient:
    """Deterministic test double. Either returns canned responses from a
    `responses` queue, or invokes a `handler(system, user, **params) -> str`
    callable to compute a response based on inputs.

    Records every call in `calls` for assertions.
    """

    responses: List[str] = field(default_factory=list)
    handler: Optional[Callable[..., str]] = None
    calls: List[_Call] = field(default_factory=list)
    _response_index: int = 0

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        seed: Optional[int] = None,
    ) -> str:
        self.calls.append(
            _Call(
                system=system,
                user=user,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
            )
        )
        if self.handler is not None:
            return self.handler(
                system=system,
                user=user,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
            )
        if self._response_index < len(self.responses):
            response = self.responses[self._response_index]
            self._response_index += 1
            return response
        raise ModelClientError(
            "MockModelClient ran out of canned responses; "
            "either supply more responses= or use handler="
        )


def mock_json_response(
    assumptions: List[str],
    tradeoffs: List[str],
    moves: List[str],
    run_signature: str = "stub-run",
) -> str:
    """Build a valid JSON response string in the LLMRunner's expected schema.

    Test helper — keeps test files focused on what's being tested rather
    than on hand-crafting JSON strings.
    """
    payload: Dict[str, Any] = {
        "assumptions_surfaced": assumptions,
        "tradeoffs_seen": tradeoffs,
        "recommended_moves": moves,
        "run_signature": run_signature,
    }
    return json.dumps(payload)
