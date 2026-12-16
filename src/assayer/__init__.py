"""Assayer: Witness-gated adversarial code review and envelope falsification agent."""

from typing import Final

from assayer.domain import (
    ALL_REVIEW_LENSES,
    WITNESS_SENTINEL_EXIT_CODE,
    WITNESS_STDOUT_MARKER,
    AdversarialReviewReport,
    CounterexampleProbe,
    DomainInvariantSpec,
    FindingSeverity,
    ModelFamily,
    ProbeExpectation,
    ProbeLanguage,
    ReviewDecision,
    ReviewerSuiteConfig,
    ReviewLensKind,
    VerifiedReviewFinding,
    WholeClassClosureSpec,
    WitnessExecutionReceipt,
    WitnessVerdict,
    clamp_probe_timeout_sec,
    classify_model_family,
    classify_sentinel_exit_match,
    compute_confidence_bps,
    resolve_review_decision_code,
)

__version__: Final[str] = "0.1.0"

__all__ = [
    "ALL_REVIEW_LENSES",
    "WITNESS_SENTINEL_EXIT_CODE",
    "WITNESS_STDOUT_MARKER",
    "AdversarialReviewReport",
    "CounterexampleProbe",
    "DomainInvariantSpec",
    "FindingSeverity",
    "ModelFamily",
    "ProbeExpectation",
    "ProbeLanguage",
    "ReviewDecision",
    "ReviewLensKind",
    "ReviewerSuiteConfig",
    "VerifiedReviewFinding",
    "WholeClassClosureSpec",
    "WitnessExecutionReceipt",
    "WitnessVerdict",
    "__version__",
    "clamp_probe_timeout_sec",
    "classify_model_family",
    "classify_sentinel_exit_match",
    "compute_confidence_bps",
    "resolve_review_decision_code",
]
