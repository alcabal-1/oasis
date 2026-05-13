"""Commons Kernel — Deliberation Report forbidden-shape guards (SPEC §3.3).

Doctrine enforcer for report output. The Report is deliberation material,
not a forecast — so the renderer's own output is checked against a fixed
set of forbidden shapes before it can be returned to a human reader:

  - Aggregate "winner" / ranked-first language across species
  - Probability claims of the form "47% chance of X" or "X% probability"
  - Confidence intervals framed as certainty ("we are confident", "guaranteed")
  - Forecast certainty language ("will happen", "definitely")

This module exposes one public function — check_forbidden_shapes(text) —
that returns a list of human-readable violation messages. Empty list means
the text passes. The renderer calls this on its own output and raises if
any violation is found. No discretion.

License: AGPL-3.0
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Pattern


@dataclass(frozen=True)
class _Forbidden:
    name: str
    pattern: Pattern[str]
    explanation: str


# Word-boundary regex helpers
_WORD = r"\b"


# Aggregate winner / ranking across species
_WINNER_PATTERNS = [
    _Forbidden(
        name="aggregate-winner",
        pattern=re.compile(
            rf"{_WORD}(the\s+)?(overall\s+)?winner(\s+is|\s+species)?{_WORD}",
            re.IGNORECASE,
        ),
        explanation=(
            "aggregate winner language across species is forbidden "
            "(SPEC §3.3 — no ranked list)"
        ),
    ),
    _Forbidden(
        name="best-species",
        pattern=re.compile(
            rf"{_WORD}best\s+species{_WORD}|{_WORD}top\s+species{_WORD}",
            re.IGNORECASE,
        ),
        explanation=(
            "ranking species against each other is forbidden "
            "(SPEC §3.3 — synthesis surfaces agreement/divergence, not ranking)"
        ),
    ),
    _Forbidden(
        name="ranked-first",
        pattern=re.compile(
            rf"{_WORD}ranked\s+(first|second|third|\#?\d+){_WORD}|"
            rf"{_WORD}(rank|score|grade)\s*[:=]\s*\d",
            re.IGNORECASE,
        ),
        explanation=(
            "rank/score assignment across species is forbidden "
            "(SPEC §3.3 — no aggregate scoring)"
        ),
    ),
    _Forbidden(
        name="aggregate-score",
        pattern=re.compile(
            rf"{_WORD}aggregate\s+score{_WORD}|"
            rf"{_WORD}composite\s+score{_WORD}|"
            rf"{_WORD}overall\s+score{_WORD}",
            re.IGNORECASE,
        ),
        explanation=(
            "aggregate/composite/overall score language is forbidden "
            "(SPEC §3.3 — outputs are deliberation material, not metrics)"
        ),
    ),
]


# Probability claims and forecast certainty
_PROBABILITY_PATTERNS = [
    _Forbidden(
        name="percent-chance",
        pattern=re.compile(
            r"\d+(\.\d+)?\s*%\s*(chance|probability|likelihood|odds)",
            re.IGNORECASE,
        ),
        explanation=(
            "probability claims like 'N% chance of X' are forbidden "
            "(SPEC §3.3 — Commons Kernel is not a prediction engine)"
        ),
    ),
    _Forbidden(
        name="probability-of",
        pattern=re.compile(
            r"(probability|likelihood|chance|odds)\s+(of|that)[^.\n]{1,40}"
            r"(is|are|=|:)\s*\d+(\.\d+)?\s*%?",
            re.IGNORECASE,
        ),
        explanation=(
            "probability/likelihood with a numeric value is forbidden "
            "(SPEC §3.3 — no probability claims posing as certainty)"
        ),
    ),
    _Forbidden(
        name="confidence-interval-as-certainty",
        pattern=re.compile(
            r"\b\d+(\.\d+)?\s*%\s*confiden(ce|t)\b|"
            r"\bwith\s+\d+(\.\d+)?\s*%\s*confiden",
            re.IGNORECASE,
        ),
        explanation=(
            "confidence intervals framed as certainty are forbidden "
            "(SPEC §3.3 — variance must be reported as variance, not certainty)"
        ),
    ),
    _Forbidden(
        name="forecast-certainty",
        pattern=re.compile(
            r"\bwe\s+(are\s+)?confident\s+(that|in)\b|"
            r"\b(is|are)\s+guaranteed\s+to\b|"
            r"\bwill\s+(definitely|certainly|surely)\b|"
            r"\bdefinitely\s+will\b",
            re.IGNORECASE,
        ),
        explanation=(
            "certainty language about future outcomes is forbidden "
            "(SPEC §3.3 — outputs are deliberation, not prediction)"
        ),
    ),
]


_ALL_FORBIDDEN: List[_Forbidden] = _WINNER_PATTERNS + _PROBABILITY_PATTERNS


def check_forbidden_shapes(text: str) -> List[str]:
    """Return a list of forbidden-shape violation messages found in text.

    Empty list means the text passes all guards. Each returned string
    names the violation and quotes the offending span so the report
    author (or renderer) can fix it.
    """
    violations: List[str] = []
    for forbidden in _ALL_FORBIDDEN:
        for match in forbidden.pattern.finditer(text):
            span = match.group(0).strip()
            violations.append(
                f"[{forbidden.name}] {forbidden.explanation} — "
                f"found: {span!r}"
            )
    return violations


def assert_no_forbidden_shapes(text: str) -> None:
    """Raise ForbiddenShapeError if text contains any forbidden shape.

    Used by the renderer to self-police its own output before returning
    it to a human reader.
    """
    violations = check_forbidden_shapes(text)
    if violations:
        raise ForbiddenShapeError(
            "report output contains forbidden shapes (SPEC §3.3):\n  "
            + "\n  ".join(violations)
        )


class ForbiddenShapeError(ValueError):
    """Raised when report output contains a SPEC §3.3 forbidden shape."""
