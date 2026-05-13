"""Commons Kernel — first billed Bayview demo run (L1 LLMRunner via API).

Usage:
    # Option 1: put ANTHROPIC_API_KEY in .env at the fork root (see .env.example)
    .venv/bin/python commons_kernel/scripts/run_bayview_demo.py

    # Option 2: export it in your shell instead — shell wins over .env
    export ANTHROPIC_API_KEY=sk-ant-...
    .venv/bin/python commons_kernel/scripts/run_bayview_demo.py

Optional env overrides (in .env or shell):
    COMMONS_KERNEL_MODEL=claude-sonnet-4-6     # default; haiku/opus also valid
    COMMONS_KERNEL_RUNS=3                       # runs_per_species
    COMMONS_KERNEL_SEED=42                      # reproducibility seed

What it does:
    - Loads bayview-connect-v0 and tenant-organizing-v0 from commons_kernel/species/
    - Loads the Bayview evidence packet from commons_kernel/evidence/
    - Runs the Comparative Harness with LLMRunner + AnthropicModelClient
    - Renders the Deliberation Report to commons_kernel/outputs/<timestamp>.md
    - Prints a one-screen summary

Cost: ~$0.10-0.30 at Sonnet for 2 species × 3 runs (6 LLM calls).
Operator is responsible for the API spend; the Kernel reports the
provenance hash so every billed run is auditable.

License: AGPL-3.0
"""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Make sure the repo root is on sys.path so `import commons_kernel.*` works
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

# Load .env at the fork root if present. Shell-exported vars take precedence
# (load_dotenv's default override=False), so an ANTHROPIC_API_KEY already
# in the shell wins over whatever is in .env.
try:
    from dotenv import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    # python-dotenv isn't installed — that's fine if the env var is already
    # exported in the shell. Falls through to the existence check below.
    pass

from commons_kernel.adapter import load_species
from commons_kernel.evidence import load_evidence_packet_by_id
from commons_kernel.harness import (
    ComparativeRun,
    LLMRunner,
    Question,
    RunParameters,
    run_comparative,
)
from commons_kernel.harness.anthropic_client import AnthropicModelClient
from commons_kernel.report import render_markdown, render_report


BAYVIEW_QUESTION = (
    "What patterns most sustain 3rd Street small businesses, resident "
    "participation, and housing stability over the next five years?"
)

SPECIES_DIR = REPO_ROOT / "commons_kernel" / "species"
EVIDENCE_DIR = REPO_ROOT / "commons_kernel" / "evidence"
OUTPUTS_DIR = REPO_ROOT / "commons_kernel" / "outputs"


def main() -> int:
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key or key.strip().endswith("REPLACE-ME"):
        print(
            "ERROR: ANTHROPIC_API_KEY is not set (or is still the .env "
            "placeholder).\n"
            "Either:\n"
            "  - Edit .env at the fork root and replace sk-ant-REPLACE-ME "
            "with your real key, or\n"
            "  - export ANTHROPIC_API_KEY=sk-ant-... in your shell\n"
            "Top up at: https://console.anthropic.com/settings/billing",
            file=sys.stderr,
        )
        return 1

    runs = int(os.environ.get("COMMONS_KERNEL_RUNS", "3"))
    seed = int(os.environ.get("COMMONS_KERNEL_SEED", "42"))
    model = os.environ.get("COMMONS_KERNEL_MODEL", "claude-sonnet-4-6")

    print("=" * 72)
    print("Commons Kernel — Bayview Comparative Run")
    print("=" * 72)
    print(f"Question: {BAYVIEW_QUESTION}")
    print(f"Model: {model}")
    print(f"Runs per species: {runs}")
    print(f"Seed: {seed}")
    print()

    print("Loading species...")
    bayview = load_species(SPECIES_DIR / "bayview-connect-v0.species.yaml")
    tenant = load_species(SPECIES_DIR / "tenant-organizing-v0.species.yaml")
    print(f"  - {bayview.species_id} v{bayview.version}")
    if bayview.corpus:
        print(
            f"    corpus: {len(bayview.corpus.documents)} docs, "
            f"{bayview.corpus.total_chars} chars"
        )
    print(f"  - {tenant.species_id} v{tenant.version}")

    print()
    print("Loading evidence packet...")
    packet = load_evidence_packet_by_id("bayview-3rd-street-5yr", EVIDENCE_DIR)
    print(
        f"  - {packet.question_id}: {len(packet.items)} items "
        f"(curator: {packet.curator})"
    )

    print()
    print("Building Comparative Run...")
    comparative_run = ComparativeRun(
        question=Question(text=BAYVIEW_QUESTION, time_horizon="5 years"),
        species=[bayview, tenant],
        shared_inputs={"corridor": "3rd-street-bayview-sf"},
        parameters=RunParameters(runs_per_species=runs, seed=seed),
        evidence_packet=packet,
    )

    expected_calls = len(comparative_run.species) * runs
    print(
        f"  - {len(comparative_run.species)} species × {runs} runs = "
        f"{expected_calls} LLM calls"
    )
    print(
        f"  - Rough cost estimate at Sonnet: "
        f"${expected_calls * 0.02:.2f}-${expected_calls * 0.05:.2f}"
    )

    print()
    print(f"Running through LLMRunner ({model})...")
    print("(this will make real billed API calls)")
    print()

    client = AnthropicModelClient(model=model)
    runner = LLMRunner(client=client)

    start = time.monotonic()
    try:
        result = run_comparative(
            comparative_run,
            runner=runner,
            substrate_version=f"oasis@{_git_short()}",
        )
    except Exception as exc:
        print(f"ERROR during run: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    elapsed = time.monotonic() - start
    print(f"  - completed in {elapsed:.1f}s")
    print()

    print("Rendering Deliberation Report...")
    report = render_report(comparative_run, result)
    md = render_markdown(report)

    OUTPUTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    out_path = OUTPUTS_DIR / f"bayview-{timestamp}.md"
    out_path.write_text(md, encoding="utf-8")

    print(f"  - written to: {out_path.relative_to(REPO_ROOT)}")
    print(f"  - inputs hash: {result.provenance.inputs_hash[:16]}...")
    for output in result.species_outputs:
        print(
            f"  - {output.species_id}: "
            f"{len(output.assumptions_surfaced)} assumptions, "
            f"{len(output.tradeoffs_seen)} tradeoffs, "
            f"{len(output.recommended_moves)} moves"
        )

    print()
    print("=" * 72)
    print(f"Done. Report saved to: {out_path}")
    print("=" * 72)
    return 0


def _git_short() -> str:
    try:
        import subprocess

        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
