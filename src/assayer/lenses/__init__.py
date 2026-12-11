"""Public perimeter barrel for assayer.lenses specialist agents and 4-lens orchestrator."""

from assayer.lenses.agy_model import (
    AGY_PROVIDER_PREFIX,
    AgyRunnerFn,
    AgyTurnResult,
    build_antigravity_model,
    parse_antigravity_model_id,
)
from assayer.lenses.orchestrator import run_adversarial_review
from assayer.lenses.prompts import (
    build_lens_system_prompt,
    collect_snapshot_review_context,
)
from assayer.lenses.providers import (
    DEFAULT_AUTHOR_MODEL,
    DEFAULT_REVIEWER_MODEL,
    LensRuntimeContext,
    VaultSecretFetcherFn,
    discover_provider_secret_uri,
    resolve_provider_secret,
    resolve_runtime_lens_model,
)
from assayer.lenses.specialists import (
    LensCandidateFinding,
    LensModelResolver,
    LensReviewOutput,
    build_lens_agent,
)

__all__ = [
    "AGY_PROVIDER_PREFIX",
    "DEFAULT_AUTHOR_MODEL",
    "DEFAULT_REVIEWER_MODEL",
    "AgyRunnerFn",
    "AgyTurnResult",
    "LensCandidateFinding",
    "LensModelResolver",
    "LensReviewOutput",
    "LensRuntimeContext",
    "VaultSecretFetcherFn",
    "build_antigravity_model",
    "build_lens_agent",
    "build_lens_system_prompt",
    "collect_snapshot_review_context",
    "discover_provider_secret_uri",
    "parse_antigravity_model_id",
    "resolve_provider_secret",
    "resolve_runtime_lens_model",
    "run_adversarial_review",
]
