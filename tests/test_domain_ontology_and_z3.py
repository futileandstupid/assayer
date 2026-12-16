"""Property-based and boundary falsification suite for Permit 1 (assayer.domain)."""

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from assayer.domain import (
    DECISION_CODE_APPROVE,
    DECISION_CODE_COMMENT,
    DECISION_CODE_REQUEST_CHANGES,
    AdversarialReviewReport,
    BudgetExceededError,
    ContainedPath,
    CounterexampleProbe,
    DomainInvariantSpec,
    FindingSeverity,
    LoopBudget,
    ModelFamily,
    ProbeExpectation,
    ProbeLanguage,
    ReviewDecision,
    ReviewerSuiteConfig,
    ReviewLensKind,
    SecretUriRef,
    VerifiedReviewFinding,
    WholeClassClosureSpec,
    WitnessExecutionReceipt,
    WitnessVerdict,
    clamp_probe_timeout_sec,
    classify_model_family,
    compute_confidence_bps,
    parse_secret_uri,
    read_bounded_text,
    resolve_review_decision_code,
)

SAMPLE_DIGEST = "sha256:" + ("a" * 64)
OTHER_DIGEST = "sha256:" + ("b" * 64)


def _sample_closure(inv_id: str = "INV-101") -> WholeClassClosureSpec:
    return WholeClassClosureSpec(
        attack_equivalence_class="denylist_wrapper_bypass",
        existing_gate_blind_spot="Static command prefix check ignores env wrapper vectors.",
        target_invariant=DomainInvariantSpec(
            invariant_id=inv_id,
            statement="Command classifier rejects all wrapper binaries outside positive allowlist.",
            verification_symbol="test_wrapper_binaries_rejected",
        ),
        recommended_custom_code_id="CUST-SEC-001",
    )


def _sample_receipt(verdict: WitnessVerdict, probe_id: str = "prb-01") -> WitnessExecutionReceipt:
    return WitnessExecutionReceipt(
        probe_id=probe_id,
        verdict=verdict,
        language=ProbeLanguage.PYTHON,
        exit_code=0 if verdict != WitnessVerdict.FALSIFIED_FALSE_POSITIVE else 1,
        timed_out=False,
        duration_ms=12,
        stdout_preview="counterexample reproduced",
        stderr_preview="",
        receipt_digest=SAMPLE_DIGEST,
    )


@given(
    raw_timeout=st.integers(min_value=-50_000, max_value=50_000),
    reproduced=st.integers(min_value=0, max_value=5_000),
    executed=st.integers(min_value=0, max_value=5_000),
    crit=st.integers(min_value=0, max_value=20),
    high=st.integers(min_value=0, max_value=20),
    med_low=st.integers(min_value=0, max_value=20),
)
def test_z3_kernel_timeout_confidence_and_veto_bounds(
    raw_timeout: int,
    reproduced: int,
    executed: int,
    crit: int,
    high: int,
    med_low: int,
) -> None:
    """INV-001: Timeout clamps to [1, 120], confidence to [0, 10000], CRITICAL/HIGH hard-vetoes."""
    clamped = clamp_probe_timeout_sec(raw_timeout)
    assert 1 <= clamped <= 120
    if 1 <= raw_timeout <= 120:
        assert clamped == raw_timeout

    bps = compute_confidence_bps(reproduced, executed)
    assert 0 <= bps <= 10_000
    if executed == 0 or reproduced == 0:
        assert bps == 0
    if executed > 0 and reproduced >= executed:
        assert bps == 10_000

    code = resolve_review_decision_code(crit, high, med_low, 0)
    if crit > 0 or high > 0:
        assert code == DECISION_CODE_REQUEST_CHANGES
    elif med_low > 0:
        assert code == DECISION_CODE_COMMENT
    else:
        assert code == DECISION_CODE_APPROVE


@given(
    fp_count=st.integers(min_value=0, max_value=8),
    unverified_count=st.integers(min_value=0, max_value=8),
    medium_verified_count=st.integers(min_value=0, max_value=5),
)
def test_property_false_positives_and_unverified_never_block(
    fp_count: int,
    unverified_count: int,
    medium_verified_count: int,
) -> None:
    """INV-002: False positives are discarded, unverified quarantined, missing closure rejected."""
    candidates: list[VerifiedReviewFinding] = []
    for idx in range(fp_count):
        candidates.append(
            VerifiedReviewFinding(
                finding_id=f"fp-{idx}",
                lens=ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM,
                severity=FindingSeverity.CRITICAL,
                rel_path="src/pkg/gate.py",
                line=10,
                symbol="check_gate",
                title="Falsified hypothesis",
                summary="Did not reproduce in ephemeral snapshot.",
                confidence_bps=0,
                witness_receipt=_sample_receipt(WitnessVerdict.FALSIFIED_FALSE_POSITIVE),
                closure_spec=None,
            )
        )
    for idx in range(unverified_count):
        candidates.append(
            VerifiedReviewFinding(
                finding_id=f"unv-{idx}",
                lens=ReviewLensKind.FAULT_AND_FALLBACK_ENVELOPE,
                severity=FindingSeverity.HIGH,
                rel_path="src/pkg/runner.py",
                line=22,
                symbol="run_job",
                title="Unverified timeout concern",
                summary="Could not execute external runtime binary.",
                confidence_bps=2500,
                witness_receipt=_sample_receipt(WitnessVerdict.UNVERIFIED_HYPOTHESIS),
                closure_spec=None,
            )
        )
    for idx in range(medium_verified_count):
        candidates.append(
            VerifiedReviewFinding(
                finding_id=f"med-{idx}",
                lens=ReviewLensKind.CLAIM_AND_ORACLE_INTEGRITY,
                severity=FindingSeverity.MEDIUM,
                rel_path="README.md",
                line=5,
                symbol="README",
                title="Verified documentation drift",
                summary="CLI flag documented in README does not exist in parser.",
                confidence_bps=10_000,
                witness_receipt=_sample_receipt(WitnessVerdict.VERIFIED_CLAIM_MISMATCH),
                closure_spec=_sample_closure(f"INV-20{idx}"),
            )
        )

    report = AdversarialReviewReport.from_findings(
        target_label="demo/repo",
        pre_review_digest=SAMPLE_DIGEST,
        post_review_digest=SAMPLE_DIGEST,
        findings=tuple(candidates),
    )
    assert report.discarded_false_positive_count == fp_count
    assert len(report.quarantined_hypotheses) == unverified_count
    assert len(report.verified_findings) == medium_verified_count
    assert report.blocking_finding_count == 0
    assert report.decision != ReviewDecision.REQUEST_CHANGES


def test_blocking_finding_without_closure_spec_and_digest_drift_rejected() -> None:
    """INV-002: Verified findings missing WholeClassClosureSpec or mutated target digests fail."""
    with pytest.raises(ValidationError):
        VerifiedReviewFinding(
            finding_id="blk-missing-closure",
            lens=ReviewLensKind.SEMANTIC_AND_SOLVER_DIVERGENCE,
            severity=FindingSeverity.CRITICAL,
            rel_path="src/pkg/math.py",
            line=14,
            symbol="mod_bucket",
            title="Signed modulo divergence",
            summary="Negative dividend diverges between Z3 Euclidean mod and Python %.",
            confidence_bps=10_000,
            witness_receipt=_sample_receipt(WitnessVerdict.VERIFIED_COUNTEREXAMPLE),
            closure_spec=None,
        )

    valid_blocking = VerifiedReviewFinding(
        finding_id="blk-valid",
        lens=ReviewLensKind.SEMANTIC_AND_SOLVER_DIVERGENCE,
        severity=FindingSeverity.HIGH,
        rel_path="src/pkg/math.py",
        line=14,
        symbol="mod_bucket",
        title="Signed modulo divergence",
        summary="Negative dividend diverges between Z3 Euclidean mod and Python %.",
        confidence_bps=10_000,
        witness_receipt=_sample_receipt(WitnessVerdict.VERIFIED_COUNTEREXAMPLE),
        closure_spec=_sample_closure("INV-301"),
    )
    report = AdversarialReviewReport.from_findings(
        target_label="demo/repo",
        pre_review_digest=SAMPLE_DIGEST,
        post_review_digest=SAMPLE_DIGEST,
        findings=(valid_blocking,),
    )
    assert report.blocking_finding_count == 1
    assert report.decision == ReviewDecision.REQUEST_CHANGES
    assert "INV-301" in report.to_markdown()

    with pytest.raises(ValidationError):
        AdversarialReviewReport.from_findings(
            target_label="demo/repo",
            pre_review_digest=SAMPLE_DIGEST,
            post_review_digest=OTHER_DIGEST,
            findings=(valid_blocking,),
        )


def test_cross_family_routing_rejects_same_family_when_enforced() -> None:
    """INV-003: Epistemic family separation across antigravity, anthropic, google, and openai."""
    assert hasattr(classify_model_family, "raw_function")
    assert classify_model_family("anthropic:claude-opus-4-6") == ModelFamily.ANTHROPIC
    assert classify_model_family("google:gemini-3.8-pro") == ModelFamily.GOOGLE
    assert classify_model_family("openai:gpt-5.4") == ModelFamily.OPENAI
    assert classify_model_family("antigravity:claude-sonnet-4-6") == ModelFamily.ANTHROPIC
    assert classify_model_family("antigravity:gemini-4-carbon") == ModelFamily.GOOGLE
    assert classify_model_family("antigravity:o3-pro") == ModelFamily.OPENAI
    assert classify_model_family("antigravity:agy-default") == ModelFamily.ANTIGRAVITY

    same_family_pairs = (
        ("google:gemini-3.8-pro", "google:gemini-3.8-flash"),
        ("anthropic:claude-opus-4-6", "antigravity:claude-sonnet-4-6"),
        ("openai:gpt-5.4", "antigravity:o4-mini"),
        ("antigravity:agy-pro", "antigravity:agy-flash"),
    )
    for author_id, reviewer_id in same_family_pairs:
        with pytest.raises(ValidationError):
            ReviewerSuiteConfig(
                author_model=author_id,
                default_reviewer_model=reviewer_id,
                require_distinct_author_family=True,
            )

    with pytest.raises(ValidationError):
        ReviewerSuiteConfig(
            author_model="google:gemini-3.8-pro",
            default_reviewer_model="anthropic:claude-sonnet-4-6",
            lens_models={ReviewLensKind.CLAIM_AND_ORACLE_INTEGRITY: "antigravity:gemini-3.8-flash"},
            require_distinct_author_family=True,
        )

    valid_cfg = ReviewerSuiteConfig(
        author_model="google:gemini-3.8-pro",
        default_reviewer_model="anthropic:claude-sonnet-4-6",
        lens_models={ReviewLensKind.FAULT_AND_FALLBACK_ENVELOPE: "openai:gpt-5.4"},
        require_distinct_author_family=True,
        credential_uris={
            ModelFamily.ANTHROPIC: "env://ANTHROPIC_API_KEY",
            ModelFamily.OPENAI: "op://eng/openai/api_key",
        },
    )
    assert (
        valid_cfg.model_for_lens(ReviewLensKind.FAULT_AND_FALLBACK_ENVELOPE) == "openai:gpt-5.4"
    )
    assert (
        valid_cfg.model_for_lens(ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM)
        == "anthropic:claude-sonnet-4-6"
    )


def test_contained_path_loop_budget_probe_and_secret_uri_guards(tmp_path: Path) -> None:
    """Verify ContainedPath traversal rejection, LoopBudget ceiling, and closed SecretUriRef."""
    sample_file = ContainedPath.from_parts(tmp_path, "nested/sample.txt")
    sample_file.resolved_path.parent.mkdir(parents=True, exist_ok=True)
    sample_file.resolved_path.write_text("hello assayer", encoding="utf-8")
    assert read_bounded_text(sample_file, max_bytes=64) == "hello assayer"

    with pytest.raises(BudgetExceededError):
        read_bounded_text(sample_file, max_bytes=4)

    with pytest.raises(ValueError, match="escapes root"):
        ContainedPath.from_parts(tmp_path, "../escape.txt")

    budget = LoopBudget(max_steps=2)
    budget.tick()
    budget.tick()
    with pytest.raises(BudgetExceededError):
        budget.tick()

    parsed_pass: SecretUriRef = parse_secret_uri("pass://security/reviewer/token")
    assert parsed_pass.scheme == "pass"
    for invalid_uri in ("raw_unschemed_value", "http://example.com/tok", "env://123BAD"):
        with pytest.raises(ValueError):
            parse_secret_uri(invalid_uri)

    probe = CounterexampleProbe(
        probe_id="prb-check",
        language=ProbeLanguage.PYTHON,
        probe_rel_path=".assayer_probes/repro.py",
        probe_source="import sys\nsys.exit(0)\n",
        expectation=ProbeExpectation.EXPECT_EXIT_ZERO,
    )
    assert probe.timeout_sec == 15
    with pytest.raises(ValidationError):
        CounterexampleProbe(
            probe_id="prb-bad",
            language=ProbeLanguage.PYTHON,
            probe_rel_path="../outside.py",
            probe_source="import sys\n",
        )


@given(
    exit_code=st.integers(min_value=-256, max_value=1024),
    timed_out=st.booleans(),
    has_marker=st.booleans(),
    has_crash=st.booleans(),
)
def test_z3_sentinel_exit_match_and_probe_default_expectation(
    exit_code: int,
    timed_out: bool,
    has_marker: bool,
    has_crash: bool,
) -> None:
    """INV-DET-002 & INV-DET-003: Z3 sentinel exit match, default sentinel, and replay fields."""
    import assayer.domain as domain_mod

    sentinel_code = domain_mod.WITNESS_SENTINEL_EXIT_CODE
    sentinel_marker = domain_mod.WITNESS_STDOUT_MARKER
    classify_fn = domain_mod.classify_sentinel_exit_match
    sentinel_expectation = ProbeExpectation.EXPECT_WITNESS_SENTINEL

    assert sentinel_code == 42
    assert sentinel_marker == "ASSAYER_WITNESS_VERIFIED"
    assert sentinel_expectation == "expect_witness_sentinel"

    matched = classify_fn(exit_code, timed_out, has_marker, has_crash)
    expected = (not timed_out) and (not has_crash) and has_marker and (exit_code == 42)
    assert matched is expected

    default_probe = CounterexampleProbe(
        probe_id="prb-default-sentinel",
        language=ProbeLanguage.PYTHON,
        probe_rel_path=".assayer_probes/sentinel.py",
        probe_source="print('ASSAYER_WITNESS_VERIFIED')\nraise SystemExit(42)\n",
    )
    assert default_probe.expectation == sentinel_expectation

    finding = VerifiedReviewFinding(
        finding_id="fnd-with-probe",
        lens=ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM,
        severity=FindingSeverity.CRITICAL,
        rel_path="src/pkg/gate.py",
        line=12,
        symbol="check_gate",
        title="Sentinel bypass reproduced",
        summary="Sentinel probe reproduced gate bypass.",
        confidence_bps=10_000,
        witness_receipt=_sample_receipt(
            WitnessVerdict.VERIFIED_COUNTEREXAMPLE,
            "prb-default-sentinel",
        ),
        closure_spec=_sample_closure("INV-901"),
        probe=default_probe,
    )
    report = AdversarialReviewReport.from_findings(
        target_label="demo/repo",
        pre_review_digest=SAMPLE_DIGEST,
        post_review_digest=SAMPLE_DIGEST,
        findings=(finding,),
    ).with_baseline_metadata(
        compartment_digests={"pkg": SAMPLE_DIGEST},
        replayed_probes=(default_probe,),
    )
    roundtripped = AdversarialReviewReport.model_validate_json(report.model_dump_json())
    assert roundtripped.compartment_digests == {"pkg": SAMPLE_DIGEST}
    assert roundtripped.replayed_probes == (default_probe,)
    assert roundtripped.verified_findings[0].probe == default_probe

