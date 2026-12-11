"""Parallel 4-lens fan-out, witness pruning, and deduplication suite for Permit 2."""

import asyncio
import json
import os
from pathlib import Path

import pytest
from pydantic import SecretStr
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.models.test import TestModel

from assayer.domain import (
    ALL_REVIEW_LENSES,
    ClampedTimeoutSec,
    CounterexampleProbe,
    DomainInvariantSpec,
    FindingSeverity,
    IdentifierStr,
    ModelFamily,
    ProbeExpectation,
    ProbeLanguage,
    ReviewDecision,
    ReviewerSuiteConfig,
    ReviewLensKind,
    SecretUriRef,
    SourceCodeText,
    WholeClassClosureSpec,
    WitnessVerdict,
)
from assayer.lenses import (
    DEFAULT_AUTHOR_MODEL,
    DEFAULT_REVIEWER_MODEL,
    AgyTurnResult,
    LensCandidateFinding,
    LensReviewOutput,
    LensRuntimeContext,
    build_antigravity_model,
    build_lens_agent,
    build_lens_system_prompt,
    discover_provider_secret_uri,
    parse_antigravity_model_id,
    resolve_runtime_lens_model,
    run_adversarial_review,
)


def _closure(attack_class: str, inv_id: str) -> WholeClassClosureSpec:
    return WholeClassClosureSpec(
        attack_equivalence_class=attack_class,
        existing_gate_blind_spot="Gate checks surface syntax without runtime witness.",
        target_invariant=DomainInvariantSpec(
            invariant_id=inv_id,
            statement="Enforce whole-class invariant across all parser and runtime aliases.",
            verification_symbol=f"test_{inv_id.lower().replace('-', '_')}",
        ),
    )


def _build_fixture_lens_outputs() -> dict[ReviewLensKind, LensReviewOutput]:
    real_gate_finding = LensCandidateFinding(
        finding_id="fnd-gate-real",
        severity=FindingSeverity.CRITICAL,
        rel_path="src/demo/gate.py",
        line=8,
        symbol="allow_cmd",
        title="Env prefix bypasses allowlist",
        summary="Prefixing command with FOO=1 bypasses verb check.",
        closure_spec=_closure("env_prefix_allowlist_bypass", "INV-401"),
        probe=CounterexampleProbe(
            probe_id="prb-gate-real",
            language=ProbeLanguage.PYTHON,
            probe_rel_path=".assayer_probes/repro_gate.py",
            probe_source=(
                "from pathlib import Path\n"
                "txt = Path('src/demo/gate.py').read_text(encoding='utf-8')\n"
                "raise SystemExit(0 if 'startswith' in txt else 1)\n"
            ),
            expectation=ProbeExpectation.EXPECT_EXIT_ZERO,
        ),
    )
    hallucinated_finding = LensCandidateFinding(
        finding_id="fnd-gate-hallucinated",
        severity=FindingSeverity.CRITICAL,
        rel_path="src/demo/gate.py",
        line=12,
        symbol="allow_cmd",
        title="Hallucinated NUL overflow",
        summary="Claimed bug that does not reproduce under witness execution.",
        closure_spec=_closure("nul_overflow", "INV-402"),
        probe=CounterexampleProbe(
            probe_id="prb-gate-false",
            language=ProbeLanguage.PYTHON,
            probe_rel_path=".assayer_probes/false_pos.py",
            probe_source="raise SystemExit(1)\n",
            expectation=ProbeExpectation.EXPECT_EXIT_ZERO,
        ),
    )
    duplicate_lower_severity = LensCandidateFinding(
        finding_id="fnd-sem-dup",
        severity=FindingSeverity.HIGH,
        rel_path="src/demo/gate.py",
        line=9,
        symbol="allow_cmd",
        title="Overlapping env prefix divergence",
        summary="Same equivalence class found independently by semantic lens.",
        closure_spec=_closure("env_prefix_allowlist_bypass", "INV-403"),
        probe=CounterexampleProbe(
            probe_id="prb-sem-dup",
            language=ProbeLanguage.PYTHON,
            probe_rel_path=".assayer_probes/repro_dup.py",
            probe_source="raise SystemExit(0)\n",
            expectation=ProbeExpectation.EXPECT_EXIT_ZERO,
        ),
    )
    unprobed_hypothesis = LensCandidateFinding(
        finding_id="fnd-fault-unprobed",
        severity=FindingSeverity.HIGH,
        rel_path="src/demo/gate.py",
        line=15,
        symbol="allow_cmd",
        title="Unverified remote timeout concern",
        summary="Advisory hypothesis without local executable probe.",
        closure_spec=_closure("unbounded_remote_wait", "INV-404"),
        probe=None,
    )
    claim_mismatch = LensCandidateFinding(
        finding_id="fnd-claim-doc",
        severity=FindingSeverity.MEDIUM,
        rel_path="README.md",
        line=3,
        symbol="README",
        title="README claims strict mode flag not implemented",
        summary="README documents --strict-enclave which is absent from code.",
        closure_spec=_closure("doc_cli_flag_drift", "INV-405"),
        probe=CounterexampleProbe(
            probe_id="prb-claim-doc",
            language=ProbeLanguage.PYTHON,
            probe_rel_path=".assayer_probes/check_readme.py",
            probe_source=(
                "from pathlib import Path\n"
                "readme = Path('README.md').read_text(encoding='utf-8')\n"
                "code = Path('src/demo/gate.py').read_text(encoding='utf-8')\n"
                "ok = '--strict-enclave' in readme and 'strict_enclave' not in code\n"
                "raise SystemExit(0 if ok else 1)\n"
            ),
            expectation=ProbeExpectation.EXPECT_EXIT_ZERO,
            claim_mismatch_probe=True,
        ),
    )
    return {
        ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM: LensReviewOutput(
            lens=ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM,
            candidates=(real_gate_finding, hallucinated_finding),
        ),
        ReviewLensKind.SEMANTIC_AND_SOLVER_DIVERGENCE: LensReviewOutput(
            lens=ReviewLensKind.SEMANTIC_AND_SOLVER_DIVERGENCE,
            candidates=(duplicate_lower_severity,),
        ),
        ReviewLensKind.FAULT_AND_FALLBACK_ENVELOPE: LensReviewOutput(
            lens=ReviewLensKind.FAULT_AND_FALLBACK_ENVELOPE,
            candidates=(unprobed_hypothesis,),
        ),
        ReviewLensKind.CLAIM_AND_ORACLE_INTEGRITY: LensReviewOutput(
            lens=ReviewLensKind.CLAIM_AND_ORACLE_INTEGRITY,
            candidates=(claim_mismatch,),
        ),
    }


def test_four_lens_fanout_prunes_hallucinated_findings(tmp_path: Path) -> None:
    """INV-006: TaskGroup fans out 4 lenses, prunes false positives, and deduplicates overlaps."""
    gate_py = tmp_path / "src" / "demo" / "gate.py"
    gate_py.parent.mkdir(parents=True, exist_ok=True)
    gate_py.write_text(
        "def allow_cmd(cmd: str) -> bool:\n    return cmd.startswith('pytest')\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        "# Demo\nSupports `--strict-enclave` isolation.\n",
        encoding="utf-8",
    )

    outputs = _build_fixture_lens_outputs()
    invoked_lenses: list[ReviewLensKind] = []

    def _resolve_test_model(lens: ReviewLensKind, model_id: str) -> TestModel:
        assert model_id == "anthropic:claude-sonnet-4-6"
        invoked_lenses.append(lens)
        return TestModel(
            call_tools=[],
            custom_output_args=outputs[lens].model_dump(mode="json"),
        )

    suite_cfg = ReviewerSuiteConfig(
        author_model="google:gemini-3.8-pro",
        default_reviewer_model="anthropic:claude-sonnet-4-6",
        require_distinct_author_family=True,
    )
    report = asyncio.run(
        run_adversarial_review(
            tmp_path,
            target_label="futileandstupid/demo",
            suite_config=suite_cfg,
            model_resolver=_resolve_test_model,
        )
    )

    assert set(invoked_lenses) == set(ALL_REVIEW_LENSES)
    assert report.pre_review_digest == report.post_review_digest
    assert report.discarded_false_positive_count == 1
    assert len(report.quarantined_hypotheses) == 1
    assert (
        report.quarantined_hypotheses[0].witness_receipt.verdict
        == WitnessVerdict.UNVERIFIED_HYPOTHESIS
    )
    assert len(report.verified_findings) == 2
    assert report.blocking_finding_count == 1
    assert report.decision == ReviewDecision.REQUEST_CHANGES

    by_id = {f.finding_id: f for f in report.verified_findings}
    assert "fnd-gate-real" in by_id
    assert "fnd-sem-dup" not in by_id
    assert "fnd-claim-doc" in by_id
    assert (
        by_id["fnd-claim-doc"].witness_receipt.verdict == WitnessVerdict.VERIFIED_CLAIM_MISMATCH
    )


def test_build_lens_agent_and_prompts_cover_all_orthogonal_lenses() -> None:
    """Verify build_lens_agent binds distinct orthogonal prompts across all 4 ReviewLensKinds."""
    prompts = {build_lens_system_prompt(lens) for lens in ALL_REVIEW_LENSES}
    assert len(prompts) == 4
    sample_output = LensReviewOutput(
        lens=ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM,
        candidates=(),
    )
    agent = build_lens_agent(
        ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM,
        TestModel(call_tools=[], custom_output_args=sample_output.model_dump(mode="json")),
    )
    run_res = asyncio.run(agent.run("Inspect empty fixture repository."))
    assert run_res.output.lens == ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM
    assert run_res.output.candidates == ()


def test_antigravity_cli_model_and_proton_pass_config_resolution(tmp_path: Path) -> None:
    """Verify zero-credential antigravity:* agy adapter and pass:// jezz config.toml resolution."""
    assert DEFAULT_AUTHOR_MODEL == "google:gemini-3.8-flash"
    assert DEFAULT_REVIEWER_MODEL == "antigravity:claude-sonnet-5-5-medium"
    assert (
        parse_antigravity_model_id("antigravity:claude-sonnet-5-5-medium")
        == "claude-sonnet-5-5-medium"
    )
    for bad_model in ("antigravity:--flag-inject", "antigravity:bad space"):
        with pytest.raises(UserError):
            parse_antigravity_model_id(bad_model)

    expected_out = LensReviewOutput(
        lens=ReviewLensKind.SEMANTIC_AND_SOLVER_DIVERGENCE,
        candidates=(),
    )
    recorded_calls: list[tuple[str, int]] = []
    response_json = json.dumps(expected_out.model_dump(mode="json"))

    async def _fake_runner(
        agy_model: IdentifierStr,
        prompt: SourceCodeText,
        timeout_sec: ClampedTimeoutSec = 120,
    ) -> AgyTurnResult:
        assert "FINAL_OUTPUT_TOOL" in prompt
        recorded_calls.append((agy_model, timeout_sec))
        return AgyTurnResult(
            conversation_id="conv-test-01",
            response_text=response_json,
            input_tokens=320,
            output_tokens=64,
            cache_read_tokens=128,
        )

    agy_ctx = LensRuntimeContext(agy_runner=_fake_runner, timeout_sec=45)
    resolved_agy = resolve_runtime_lens_model(
        ReviewLensKind.SEMANTIC_AND_SOLVER_DIVERGENCE,
        "antigravity:claude-sonnet-5-5-medium",
        context=agy_ctx,
    )
    assert isinstance(resolved_agy, Model)
    assert resolved_agy.system == "antigravity"
    agy_agent = build_lens_agent(ReviewLensKind.SEMANTIC_AND_SOLVER_DIVERGENCE, resolved_agy)
    agy_res = asyncio.run(agy_agent.run("Audit arithmetic contracts."))
    assert agy_res.output.lens == ReviewLensKind.SEMANTIC_AND_SOLVER_DIVERGENCE
    assert recorded_calls == [("claude-sonnet-5-5-medium", 45)]

    fake_ant = build_antigravity_model(
        "antigravity:gpt-oss-120b-medium",
        runner=_fake_runner,
        timeout_sec=30,
    )
    assert fake_ant.model_name == "gpt-oss-120b-medium"

    user_cfg = tmp_path / "jezz_user_config.toml"
    user_cfg.write_text(
        "[secrets]\ntimeout_sec = 15.0\n\n[secrets.providers]\n"
        'google = "pass://AI-Keys/Gemini Developer API/API Key"\n',
        encoding="utf-8",
    )
    discovered_uri = discover_provider_secret_uri(
        ModelFamily.GOOGLE,
        workspace_root=tmp_path,
        user_config_path=user_cfg,
        env_lookup={},
    )
    assert discovered_uri == "pass://AI-Keys/Gemini Developer API/API Key"

    fetched_uris: list[str] = []

    def _fake_vault_fetcher(ref: SecretUriRef) -> SecretStr:
        fetched_uris.append(ref.uri)
        return SecretStr("in_memory_gemini_secret_value")

    prior_gemini_env = os.environ.get("GEMINI_API_KEY")
    google_ctx = LensRuntimeContext(
        workspace_root=tmp_path,
        user_config_path=user_cfg,
        env_lookup={},
        vault_fetcher=_fake_vault_fetcher,
    )
    resolved_google = resolve_runtime_lens_model(
        ReviewLensKind.CLAIM_AND_ORACLE_INTEGRITY,
        "google:gemini-3.8-flash",
        context=google_ctx,
    )
    assert isinstance(resolved_google, Model)
    assert fetched_uris == ["pass://AI-Keys/Gemini Developer API/API Key"]
    assert os.environ.get("GEMINI_API_KEY") == prior_gemini_env
