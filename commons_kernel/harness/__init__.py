"""Commons Kernel — Comparative Harness (SPEC §3.2)."""

from commons_kernel.harness.harness import (
    FRAMING_DELIBERATION,
    ISOLATION_STRICT,
    KERNEL_VERSION,
    ComparativeRun,
    HarnessContractError,
    Provenance,
    Question,
    RunParameters,
    RunResult,
    SpeciesOutput,
    SpeciesRunner,
    StubRunner,
    run_comparative,
)
from commons_kernel.harness.llm_runner import (
    LLMRunner,
    build_system_prompt,
    build_user_prompt,
)
from commons_kernel.harness.model_client import (
    MockModelClient,
    ModelClient,
    ModelClientError,
    mock_json_response,
)

__all__ = [
    "FRAMING_DELIBERATION",
    "ISOLATION_STRICT",
    "KERNEL_VERSION",
    "ComparativeRun",
    "HarnessContractError",
    "LLMRunner",
    "MockModelClient",
    "ModelClient",
    "ModelClientError",
    "Provenance",
    "Question",
    "RunParameters",
    "RunResult",
    "SpeciesOutput",
    "SpeciesRunner",
    "StubRunner",
    "build_system_prompt",
    "build_user_prompt",
    "mock_json_response",
    "run_comparative",
]
