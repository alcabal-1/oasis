"""Commons Kernel — Deliberation Report (SPEC §3.3)."""

from commons_kernel.report.forbidden_shapes import (
    ForbiddenShapeError,
    assert_no_forbidden_shapes,
    check_forbidden_shapes,
)
from commons_kernel.report.renderer import (
    DELIBERATION_PROMPTS,
    CrossSpeciesLayer,
    DeliberationReport,
    PerSpeciesSection,
    SpeciesLineupEntry,
    render_markdown,
    render_report,
)

__all__ = [
    "DELIBERATION_PROMPTS",
    "CrossSpeciesLayer",
    "DeliberationReport",
    "ForbiddenShapeError",
    "PerSpeciesSection",
    "SpeciesLineupEntry",
    "assert_no_forbidden_shapes",
    "check_forbidden_shapes",
    "render_markdown",
    "render_report",
]
