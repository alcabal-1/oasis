"""Commons Kernel — Deliberation Report (SPEC §3.3)."""

from commons_kernel.report.forbidden_shapes import (
    ForbiddenShapeError,
    assert_no_forbidden_shapes,
    check_forbidden_shapes,
)

__all__ = [
    "ForbiddenShapeError",
    "assert_no_forbidden_shapes",
    "check_forbidden_shapes",
]
