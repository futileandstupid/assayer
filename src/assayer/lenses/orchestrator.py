"""Parallel 4-lens adversarial review orchestrator with probe pruning and deduplication."""

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Final

from pydantic import validate_call

from assayer.domain import (
    ALL_REVIEW_LENSES,
    CALL_CONFIG,
    MAX_CONFIDENCE_BPS,
    AdversarialReviewReport,
    ClampedTimeoutSec,
    FindingSeverity,
    IdentifierStr,
    ProbeLanguage,
    ReviewerSuiteConfig,
    ReviewLensKind,
    VerifiedReviewFinding,
    WitnessExecutionReceipt,
    WitnessVerdict,
    clamp_probe_timeout_sec,
    compute_sha256_hex,
)
from assayer.lenses.prompts import collect_snapshot_review_context
from assayer.lenses.providers import LensRuntimeContext, resolve_runtime_lens_model
from assayer.lenses.specialists import (
    LensCandidateFinding,
    LensModelResolver,
    LensReviewOutput,
    build_lens_agent,
)
from assayer.sandbox import (
    ProbeExecutorFn,
    execute_counterexample_probe,
    materialize_ephemeral_snapshot,
    verify_target_immutability,
)

_UNPROBED_HYPOTHESIS_CONFIDENCE_BPS: Final[int] = 2500
_SEVERITY_RANK: Final[Mapping[FindingSeverity, int]] = MappingProxyType(
    {
        FindingSeverity.CRITICAL: 4,
        FindingSeverity.HIGH: 3,
        FindingSeverity.MEDIUM: 2,
        FindingSeverity.LOW: 1,
    }
)


async def _invoke_lens_specialist(
    lens: ReviewLensKind,
    suite_config: ReviewerSuiteConfig,
    context_prompt: str,
    model_resolver: LensModelResolver | None,
    runtime_ctx: LensRuntimeContext,
) -> LensReviewOutput:
    model_id = suite_config.model_for_lens(lens)
    effective_model = (
        model_resolver(lens, model_id)
        if model_resolver is not None
        else resolve_runtime_lens_model(lens, model_id, context=runtime_ctx)
    )
    agent = build_lens_agent(lens, effective_model)
    async with asyncio.timeout(runtime_ctx.timeout_sec):
        run_result = await agent.run(context_prompt)
    return run_result.output


def _build_unprobed_receipt(candidate: LensCandidateFinding) -> WitnessExecutionReceipt:
    probe_id = f"unprobed-{candidate.finding_id}"[:256]
    digest = compute_sha256_hex(f"{probe_id}|unverified_hypothesis|{candidate.rel_path}")
    return WitnessExecutionReceipt(
        probe_id=probe_id,
        verdict=WitnessVerdict.UNVERIFIED_HYPOTHESIS,
        language=ProbeLanguage.PYTHON,
        exit_code=None,
        timed_out=False,
        duration_ms=0,
        stdout_preview="",
        stderr_preview="No executable CounterexampleProbe attached by specialist lens.",
        output_truncated=False,
        environment_scrubbed=True,
        receipt_digest=digest,
    )


def _evaluate_single_candidate(
    base_snapshot_root: Path,
    lens: ReviewLensKind,
    candidate: LensCandidateFinding,
    probe_executor: ProbeExecutorFn | None,
) -> VerifiedReviewFinding:
    if candidate.probe is None:
        receipt = _build_unprobed_receipt(candidate)
        confidence_bps = _UNPROBED_HYPOTHESIS_CONFIDENCE_BPS
    else:
        with materialize_ephemeral_snapshot(base_snapshot_root) as probe_snapshot:
            receipt = execute_counterexample_probe(
                probe_snapshot.snapshot_root,
                candidate.probe,
                executor=probe_executor,
            )
        confidence_bps = (
            MAX_CONFIDENCE_BPS
            if receipt.verdict
            in {
                WitnessVerdict.VERIFIED_COUNTEREXAMPLE,
                WitnessVerdict.VERIFIED_CLAIM_MISMATCH,
            }
            else _UNPROBED_HYPOTHESIS_CONFIDENCE_BPS
        )
    return VerifiedReviewFinding(
        finding_id=candidate.finding_id,
        lens=lens,
        severity=candidate.severity,
        rel_path=candidate.rel_path,
        line=candidate.line,
        symbol=candidate.symbol,
        title=candidate.title,
        summary=candidate.summary,
        confidence_bps=confidence_bps,
        witness_receipt=receipt,
        closure_spec=candidate.closure_spec,
    )


def _finding_priority(item: VerifiedReviewFinding) -> tuple[int, int]:
    return (_SEVERITY_RANK[item.severity], item.confidence_bps)


def _deduplicate_key(item: VerifiedReviewFinding) -> tuple[str, str, str]:
    attack_class = (
        item.closure_spec.attack_equivalence_class
        if item.closure_spec is not None
        else item.finding_id
    )
    return (item.rel_path, item.symbol, attack_class)


def _evaluate_and_deduplicate_candidates(
    base_snapshot_root: Path,
    outputs: Sequence[LensReviewOutput],
    probe_executor: ProbeExecutorFn | None,
) -> tuple[list[VerifiedReviewFinding], int]:
    deduped_verified: dict[tuple[str, str, str], VerifiedReviewFinding] = {}
    quarantined: list[VerifiedReviewFinding] = []
    discarded_false_positives = 0

    for lens_out in outputs:
        for candidate in lens_out.candidates:
            evaluated = _evaluate_single_candidate(
                base_snapshot_root,
                lens_out.lens,
                candidate,
                probe_executor,
            )
            verdict = evaluated.witness_receipt.verdict
            if verdict == WitnessVerdict.FALSIFIED_FALSE_POSITIVE:
                discarded_false_positives += 1
                continue
            if verdict == WitnessVerdict.UNVERIFIED_HYPOTHESIS:
                quarantined.append(evaluated)
                continue
            key = _deduplicate_key(evaluated)
            incumbent = deduped_verified.get(key)
            if incumbent is None or _finding_priority(evaluated) > _finding_priority(incumbent):
                deduped_verified[key] = evaluated

    combined = [*deduped_verified.values(), *quarantined]
    return combined, discarded_false_positives


@validate_call(config=CALL_CONFIG, validate_return=True)
async def run_adversarial_review(
    target_root: Path,
    *,
    target_label: IdentifierStr = "workspace",
    suite_config: ReviewerSuiteConfig | None = None,
    model_resolver: LensModelResolver | None = None,
    probe_executor: ProbeExecutorFn | None = None,
    review_timeout_sec: ClampedTimeoutSec = 120,
) -> AdversarialReviewReport:
    """Fan out all 4 lenses via TaskGroup, execute probes in isolated snapshots, and seal report."""
    effective_suite = suite_config if suite_config is not None else ReviewerSuiteConfig()
    deadline_sec = clamp_probe_timeout_sec(review_timeout_sec)
    runtime_ctx = LensRuntimeContext(
        suite_config=effective_suite,
        workspace_root=target_root.resolve(),
        timeout_sec=deadline_sec,
    )

    with materialize_ephemeral_snapshot(target_root) as outer_snapshot:
        context_prompt = collect_snapshot_review_context(outer_snapshot.snapshot_root)
        lens_tasks: dict[ReviewLensKind, asyncio.Task[LensReviewOutput]] = {}
        async with asyncio.timeout(deadline_sec):
            async with asyncio.TaskGroup() as task_group:
                for lens in ALL_REVIEW_LENSES:
                    lens_tasks[lens] = task_group.create_task(
                        _invoke_lens_specialist(
                            lens,
                            effective_suite,
                            context_prompt,
                            model_resolver,
                            runtime_ctx,
                        )
                    )
        outputs = tuple(lens_tasks[lens].result() for lens in ALL_REVIEW_LENSES)
        evaluated_findings, discarded_count = _evaluate_and_deduplicate_candidates(
            outer_snapshot.snapshot_root,
            outputs,
            probe_executor,
        )
        pre_digest = outer_snapshot.baseline_digest

    post_digest = verify_target_immutability(target_root, pre_digest)
    return AdversarialReviewReport.from_findings(
        target_label=target_label,
        pre_review_digest=pre_digest,
        post_review_digest=post_digest,
        findings=evaluated_findings,
        lenses_executed=ALL_REVIEW_LENSES,
        extra_discarded_false_positives=discarded_count,
    )
