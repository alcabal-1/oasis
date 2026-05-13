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
from commons_kernel.harness.role_ensemble_runner import (
    MODE_INDEPENDENT,
    RoleEnsembleRunner,
    build_role_system_prompt,
    build_role_user_prompt,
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
    "MODE_INDEPENDENT",
    "MockModelClient",
    "ModelClient",
    "ModelClientError",
    "Provenance",
    "Question",
    "RoleEnsembleRunner",
    "RunParameters",
    "RunResult",
    "SpeciesOutput",
    "SpeciesRunner",
    "StubRunner",
    "build_role_system_prompt",
    "build_role_user_prompt",
    "build_system_prompt",
    "build_user_prompt",
    "mock_json_response",
    "run_comparative",
]
