"""Public perimeter barrel for assayer.lenses specialist agents and 4-lens orchestrator."""

from assayer.lenses.orchestrator import run_adversarial_review
from assayer.lenses.prompts import (
    build_lens_system_prompt,
    collect_snapshot_review_context,
)
from assayer.lenses.specialists import (
    LensCandidateFinding,
    LensModelResolver,
    LensReviewOutput,
    build_lens_agent,
)

__all__ = [
    "LensCandidateFinding",
    "LensModelResolver",
    "LensReviewOutput",
    "build_lens_agent",
    "build_lens_system_prompt",
    "collect_snapshot_review_context",
    "run_adversarial_review",
]
