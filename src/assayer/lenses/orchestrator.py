"""Parallel 4-lens adversarial review orchestrator with replay, sharding, and deduplication."""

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
    CounterexampleProbe,
    FindingSeverity,
    IdentifierStr,
    ProbeLanguage,
    ReviewerSuiteConfig,
    ReviewLensKind,
    Sha256DigestStr,
    VerifiedReviewFinding,
    WitnessExecutionReceipt,
    WitnessVerdict,
    compute_sha256_hex,
)
from assayer.lenses.prompts import (
    CompartmentReviewContext,
    collect_compartment_review_contexts,
    collect_snapshot_review_context,
)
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
    resolve_target_venv_python,
    verify_target_immutability,
)

_UNPROBED_HYPOTHESIS_CONFIDENCE_BPS: Final[int] = 2500
_DEFAULT_REVIEW_TIMEOUT_SEC: Final[int] = 120
_LINE_DEDUP_BUCKET_SPAN: Final[int] = 25
_SEVERITY_RANK: Final[Mapping[FindingSeverity, int]] = MappingProxyType(
    {
        FindingSeverity.CRITICAL: 4,
        FindingSeverity.HIGH: 3,
        FindingSeverity.MEDIUM: 2,
        FindingSeverity.LOW: 1,
    }
)
_VERIFIED_VERDICTS: Final[frozenset[WitnessVerdict]] = frozenset(
    {
        WitnessVerdict.VERIFIED_COUNTEREXAMPLE,
        WitnessVerdict.VERIFIED_CLAIM_MISMATCH,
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
    target_venv_python: Path,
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
                target_venv_python=target_venv_python,
                executor=probe_executor,
            )
        confidence_bps = (
            MAX_CONFIDENCE_BPS
            if receipt.verdict in _VERIFIED_VERDICTS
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
        probe=candidate.probe,
    )


def _finding_sort_key(item: VerifiedReviewFinding) -> tuple[int, int, str, int, str, str]:
    return (
        -_SEVERITY_RANK[item.severity],
        -item.confidence_bps,
        item.rel_path,
        item.line,
        item.symbol,
        item.finding_id,
    )


def _deduplicate_key(item: VerifiedReviewFinding) -> tuple[str, str, str]:
    leaf_symbol = item.symbol.strip().rsplit(".", maxsplit=1)[-1]
    normalized_invariant_id = (
        item.closure_spec.target_invariant.invariant_id.strip().upper()
        if item.closure_spec is not None
        else f"line_bucket:{item.line // _LINE_DEDUP_BUCKET_SPAN}"
    )
    return (item.rel_path, leaf_symbol, normalized_invariant_id)


def _replay_baseline_witnesses(
    base_snapshot_root: Path,
    baseline_report: AdversarialReviewReport | None,
    target_venv_python: Path,
    probe_executor: ProbeExecutorFn | None,
) -> tuple[list[VerifiedReviewFinding], tuple[CounterexampleProbe, ...]]:
    if baseline_report is None:
        return [], ()
    fallback_probes = {probe.probe_id: probe for probe in baseline_report.replayed_probes}
    still_reproducing: list[VerifiedReviewFinding] = []
    replayed: list[CounterexampleProbe] = []

    for prior_finding in baseline_report.verified_findings:
        probe = prior_finding.probe or fallback_probes.get(prior_finding.witness_receipt.probe_id)
        if probe is None:
            continue
        replayed.append(probe)
        with materialize_ephemeral_snapshot(base_snapshot_root) as probe_snapshot:
            receipt = execute_counterexample_probe(
                probe_snapshot.snapshot_root,
                probe,
                target_venv_python=target_venv_python,
                executor=probe_executor,
            )
        if receipt.verdict in _VERIFIED_VERDICTS:
            still_reproducing.append(
                prior_finding.model_copy(
                    update={
                        "witness_receipt": receipt,
                        "confidence_bps": MAX_CONFIDENCE_BPS,
                        "probe": probe,
                    }
                )
            )
    return still_reproducing, tuple(replayed)


def _is_compartment_unchanged(
    shard: CompartmentReviewContext,
    current_digests: Mapping[str, Sha256DigestStr],
    baseline_digests: Mapping[str, Sha256DigestStr],
) -> bool:
    if baseline_digests.get(shard.compartment_id) != shard.digest:
        return False
    return all(
        baseline_digests.get(dep) == current_digests.get(dep)
        for dep in shard.imported_compartments
    )


def _select_impacted_prompts(
    snapshot_root: Path,
    shards: Sequence[CompartmentReviewContext],
    current_digests: Mapping[str, Sha256DigestStr],
    baseline_report: AdversarialReviewReport | None,
    *,
    include_harness: bool,
) -> tuple[str, ...]:
    if not shards:
        return (collect_snapshot_review_context(snapshot_root, include_harness=include_harness),)
    if baseline_report is None or not baseline_report.compartment_digests:
        return tuple(shard.context_prompt for shard in shards)
    impacted = [
        shard.context_prompt
        for shard in shards
        if not _is_compartment_unchanged(
            shard,
            current_digests,
            baseline_report.compartment_digests,
        )
    ]
    return tuple(impacted)


async def _fanout_lenses_over_prompts(
    prompts: Sequence[str],
    suite_config: ReviewerSuiteConfig,
    model_resolver: LensModelResolver | None,
    runtime_ctx: LensRuntimeContext,
    deadline_sec: int,
) -> tuple[LensReviewOutput, ...]:
    if not prompts:
        return ()
    scheduled: list[asyncio.Task[LensReviewOutput]] = []
    async with asyncio.timeout(deadline_sec), asyncio.TaskGroup() as task_group:
        for prompt_text in prompts:
            for lens in ALL_REVIEW_LENSES:
                scheduled.append(
                    task_group.create_task(
                        _invoke_lens_specialist(
                            lens,
                            suite_config,
                            prompt_text,
                            model_resolver,
                            runtime_ctx,
                        )
                    )
                )
    return tuple(task.result() for task in scheduled)


def _record_deduped_verified(
    deduped_verified: dict[tuple[str, str, str], VerifiedReviewFinding],
    item: VerifiedReviewFinding,
) -> None:
    key = _deduplicate_key(item)
    incumbent = deduped_verified.get(key)
    if incumbent is None or _finding_sort_key(item) < _finding_sort_key(incumbent):
        deduped_verified[key] = item


def _evaluate_and_deduplicate_candidates(
    base_snapshot_root: Path,
    replayed_verified: Sequence[VerifiedReviewFinding],
    outputs: Sequence[LensReviewOutput],
    target_venv_python: Path,
    probe_executor: ProbeExecutorFn | None = None,
) -> tuple[list[VerifiedReviewFinding], int]:
    deduped_verified: dict[tuple[str, str, str], VerifiedReviewFinding] = {}
    for replayed_item in replayed_verified:
        _record_deduped_verified(deduped_verified, replayed_item)

    quarantined: list[VerifiedReviewFinding] = []
    discarded_false_positives = 0

    for lens_out in outputs:
        for candidate in lens_out.candidates:
            evaluated = _evaluate_single_candidate(
                base_snapshot_root,
                lens_out.lens,
                candidate,
                target_venv_python,
                probe_executor,
            )
            verdict = evaluated.witness_receipt.verdict
            if verdict == WitnessVerdict.FALSIFIED_FALSE_POSITIVE:
                discarded_false_positives += 1
            elif verdict == WitnessVerdict.UNVERIFIED_HYPOTHESIS:
                quarantined.append(evaluated)
            else:
                _record_deduped_verified(deduped_verified, evaluated)

    sorted_verified = sorted(deduped_verified.values(), key=_finding_sort_key)
    sorted_quarantined = sorted(quarantined, key=_finding_sort_key)
    return [*sorted_verified, *sorted_quarantined], discarded_false_positives


@validate_call(config=CALL_CONFIG, validate_return=True)
async def run_adversarial_review(
    target_root: Path,
    *,
    target_label: IdentifierStr = "workspace",
    suite_config: ReviewerSuiteConfig | None = None,
    model_resolver: LensModelResolver | None = None,
    baseline_report: AdversarialReviewReport | None = None,
    include_harness: bool = False,
) -> AdversarialReviewReport:
    """Replay baseline witnesses, shard impacted compartments across 4 lenses, and seal report."""
    effective_suite = suite_config if suite_config is not None else ReviewerSuiteConfig()
    deadline_sec = _DEFAULT_REVIEW_TIMEOUT_SEC
    resolved_target = target_root.resolve()
    target_venv_py = resolve_target_venv_python(resolved_target)
    runtime_ctx = LensRuntimeContext(
        suite_config=effective_suite,
        workspace_root=resolved_target,
        timeout_sec=deadline_sec,
    )

    with materialize_ephemeral_snapshot(target_root) as outer_snapshot:
        snap_root = outer_snapshot.snapshot_root
        replayed_findings, replayed_probes = _replay_baseline_witnesses(
            snap_root,
            baseline_report,
            target_venv_py,
            None,
        )
        shards = collect_compartment_review_contexts(snap_root, include_harness=include_harness)
        current_digests = {shard.compartment_id: shard.digest for shard in shards}
        impacted_prompts = _select_impacted_prompts(
            snap_root,
            shards,
            current_digests,
            baseline_report,
            include_harness=include_harness,
        )
        outputs = await _fanout_lenses_over_prompts(
            impacted_prompts,
            effective_suite,
            model_resolver,
            runtime_ctx,
            deadline_sec,
        )
        evaluated_findings, discarded_count = _evaluate_and_deduplicate_candidates(
            snap_root,
            replayed_findings,
            outputs,
            target_venv_py,
        )
        pre_digest = outer_snapshot.baseline_digest

    post_digest = verify_target_immutability(target_root, pre_digest)
    base_report = AdversarialReviewReport.from_findings(
        target_label=target_label,
        pre_review_digest=pre_digest,
        post_review_digest=post_digest,
        findings=evaluated_findings,
        lenses_executed=ALL_REVIEW_LENSES,
        extra_discarded_false_positives=discarded_count,
    )
    return base_report.with_baseline_metadata(
        compartment_digests=current_digests,
        replayed_probes=replayed_probes,
    )
