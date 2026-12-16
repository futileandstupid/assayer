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
        symbol="gate.allow_cmd",
        title="Overlapping env prefix divergence",
        summary="Same target invariant found independently with distinct free-prose class.",
        closure_spec=_closure("distinct_prose_env_prefix_divergence", "INV-401"),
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


def _populate_sharded_context_fixture(tmp_path: Path) -> tuple[str, ...]:
    big_filler = "X" * 24_000
    generated_rels = (
        "blueprint.json",
        "dossier.json",
        "uv.lock",
        "package-lock.json",
        "pnpm-lock.yaml",
        "Cargo.lock",
        "go.sum",
        "mandates/MND-001.json",
    )
    for generated_rel in generated_rels:
        target = tmp_path / generated_rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            f'{{"generated": "{generated_rel}", "pad": "{big_filler}"}}\n',
            encoding="utf-8",
        )

    harness_skill = tmp_path / ".agents" / "plugins" / "jezz" / "skills" / "pce" / "SKILL.md"
    harness_skill.parent.mkdir(parents=True, exist_ok=True)
    harness_skill.write_text("HARNESS_SKILL_SENTINEL_TOKEN\n", encoding="utf-8")

    domain_py = tmp_path / "src" / "demo_pkg" / "domain" / "core.py"
    domain_py.parent.mkdir(parents=True, exist_ok=True)
    domain_py.write_text("DOMAIN_VALUE = 1\n", encoding="utf-8")

    gateway_py = tmp_path / "src" / "demo_pkg" / "gateway" / "z_trailing.py"
    gateway_py.parent.mkdir(parents=True, exist_ok=True)
    gateway_py.write_text(
        "from demo_pkg.domain import DOMAIN_VALUE\n\n"
        "def run_gateway() -> int:\n    return DOMAIN_VALUE\n",
        encoding="utf-8",
    )

    (tmp_path / "README.md").write_text("# Demo Readme\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("# Agents Rules\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo-pkg"\n', encoding="utf-8")
    test_file = tmp_path / "tests" / "test_gateway.py"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text("def test_gw() -> None:\n    assert True\n", encoding="utf-8")
    return generated_rels


def test_generated_artifact_exclusion_and_compartment_sharded_context(tmp_path: Path) -> None:
    """INV-DET-001: Exclude machine/harness bloat, prioritize src/**, and shard by compartment."""
    import assayer.lenses.prompts as prompts_mod

    excluded_names = _populate_sharded_context_fixture(tmp_path)
    default_ctx = prompts_mod.collect_snapshot_review_context(tmp_path, max_total_chars=60_000)
    for excluded_name in excluded_names:
        assert f"`{excluded_name}`" not in default_ctx
    assert "HARNESS_SKILL_SENTINEL_TOKEN" not in default_ctx
    assert "src/demo_pkg/gateway/z_trailing.py" in default_ctx
    assert default_ctx.index("src/demo_pkg/domain/core.py") < default_ctx.index("### `README.md`")
    assert default_ctx.index("### `README.md`") < default_ctx.index("### `tests/test_gateway.py`")

    harness_ctx = prompts_mod.collect_snapshot_review_context(
        tmp_path,
        max_total_chars=60_000,
        include_harness=True,
    )
    assert "HARNESS_SKILL_SENTINEL_TOKEN" in harness_ctx
    assert "`blueprint.json`" not in harness_ctx

    shards = prompts_mod.collect_compartment_review_contexts(tmp_path)
    by_comp = {shard.compartment_id: shard for shard in shards}
    assert set(by_comp) == {"demo_pkg/domain", "demo_pkg/gateway"}
    assert "src/demo_pkg/gateway/z_trailing.py" in by_comp["demo_pkg/gateway"].context_prompt
    assert by_comp["demo_pkg/gateway"].imported_compartments == ("demo_pkg/domain",)
    assert by_comp["demo_pkg/domain"].digest.startswith("sha256:")


def test_pinned_zero_temperature_and_static_ast_attack_surface_ledger(tmp_path: Path) -> None:
    """INV-DET-004: ModelSettings(temperature=0.0), sentinel prompts, and sorted AST ledger."""
    import assayer.lenses.prompts as prompts_mod

    build_ledger_fn = prompts_mod.build_static_attack_surface_ledger
    sample_output = LensReviewOutput(
        lens=ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM,
        candidates=(),
    )
    for lens in ALL_REVIEW_LENSES:
        prompt_txt = build_lens_system_prompt(lens)
        assert "ASSAYER_WITNESS_VERIFIED" in prompt_txt
        assert "42" in prompt_txt
        agent = build_lens_agent(
            lens,
            TestModel(call_tools=[], custom_output_args=sample_output.model_dump(mode="json")),
        )
        assert isinstance(agent.model_settings, dict)
        assert agent.model_settings.get("temperature") == 0.0

    src_cli = tmp_path / "src" / "pkg" / "cli.py"
    src_cli.parent.mkdir(parents=True, exist_ok=True)
    src_cli.write_text(
        "import argparse\n"
        "import icontract\n"
        "import re\n\n"
        "TOKEN_RE = re.compile(r'^tok_[0-9]+$')\n"
        "CMD_ALLOWLIST = frozenset({'pytest', 'ruff'})\n"
        "SIGNING_KEYS = ('k1',)\n"
        "BOT_TOKENS = ('t1',)\n\n"
        "@icontract.require(lambda x: x >= 0)\n"
        "def proved_fn(x: int) -> int:\n"
        "    return x\n\n"
        "def unproved_boundary(argv: list[str]) -> int:\n"
        "    parser = argparse.ArgumentParser()\n"
        "    sub = parser.add_subparsers(dest='cmd')\n"
        "    rev = sub.add_parser('review')\n"
        "    rev.add_argument('--baseline-report')\n"
        "    try:\n"
        "        parser.parse_args(argv)\n"
        "    except (OSError, ValueError):\n"
        "        return 1\n"
        "    return 0\n",
        encoding="utf-8",
    )

    ledger_a = build_ledger_fn(tmp_path)
    ledger_b = build_ledger_fn(tmp_path)
    assert ledger_a == ledger_b
    assert "unproved_boundary" in ledger_a
    assert "proved_fn" not in ledger_a
    assert "review" in ledger_a
    assert "--baseline-report" in ledger_a
    assert "OSError" in ledger_a and "ValueError" in ledger_a
    for const_name in ("TOKEN_RE", "CMD_ALLOWLIST", "SIGNING_KEYS", "BOT_TOKENS"):
        assert const_name in ledger_a
    full_ctx = prompts_mod.collect_snapshot_review_context(tmp_path)
    expected_prefix = "# Assayer Snapshot Review Context\n## Static AST Attack-Surface Ledger"
    assert full_ctx.startswith(expected_prefix)


def _make_sentinel_finding(
    finding_id: str,
    target_loc: tuple[str, str, int],
    inv_id: str,
    expected_substr: str,
    *,
    severity: FindingSeverity = FindingSeverity.CRITICAL,
    attack_class: str = "generic_class",
) -> LensCandidateFinding:
    rel_path, symbol, line = target_loc
    return LensCandidateFinding(
        finding_id=finding_id,
        severity=severity,
        rel_path=rel_path,
        line=line,
        symbol=symbol,
        title=f"Finding {finding_id}",
        summary=f"Sentinel witness for {rel_path}.",
        closure_spec=_closure(attack_class, inv_id),
        probe=CounterexampleProbe(
            probe_id=f"prb-{finding_id}",
            language=ProbeLanguage.PYTHON,
            probe_rel_path=f".assayer_probes/{finding_id}.py",
            probe_source=(
                "from pathlib import Path\n"
                f"txt = Path({rel_path!r}).read_text(encoding='utf-8')\n"
                f"if {expected_substr!r} in txt:\n"
                "    print('ASSAYER_WITNESS_VERIFIED')\n"
                "    raise SystemExit(42)\n"
                "raise SystemExit(0)\n"
            ),
        ),
    )


def test_baseline_witness_replay_and_compartment_digest_diff_scoping(tmp_path: Path) -> None:
    """INV-DET-003: Zero-LLM witness replay plus mutated + 1-hop caller compartment scoping."""
    dom_file = tmp_path / "src" / "app" / "domain" / "math_mod.py"
    gw_file = tmp_path / "src" / "app" / "gateway" / "cli_mod.py"
    sb_file = tmp_path / "src" / "app" / "sandbox" / "iso_mod.py"
    for fp in (dom_file, gw_file, sb_file):
        fp.parent.mkdir(parents=True, exist_ok=True)
    dom_file.write_text("BUG_DOMAIN = True\n", encoding="utf-8")
    gw_file.write_text(
        "from app.domain.math_mod import BUG_DOMAIN\nUSE = BUG_DOMAIN\n",
        encoding="utf-8",
    )
    sb_file.write_text("BUG_SANDBOX = True\n", encoding="utf-8")

    dom_fnd = _make_sentinel_finding(
        "fnd-dom",
        ("src/app/domain/math_mod.py", "BUG_DOMAIN", 1),
        "INV-501",
        "BUG_DOMAIN = True",
    )
    sb_fnd = _make_sentinel_finding(
        "fnd-sb",
        ("src/app/sandbox/iso_mod.py", "BUG_SANDBOX", 1),
        "INV-502",
        "BUG_SANDBOX = True",
    )
    suite_cfg = ReviewerSuiteConfig(
        author_model="google:gemini-3.8-pro",
        default_reviewer_model="anthropic:claude-sonnet-4-6",
        require_distinct_author_family=True,
    )
    run1_calls = 0

    def _run1_resolver(lens: ReviewLensKind, _model_id: str) -> TestModel:
        nonlocal run1_calls
        run1_calls += 1
        cands = (dom_fnd, sb_fnd) if lens == ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM else ()
        out = LensReviewOutput(lens=lens, candidates=cands)
        return TestModel(call_tools=[], custom_output_args=out.model_dump(mode="json"))

    report1 = asyncio.run(
        run_adversarial_review(tmp_path, suite_config=suite_cfg, model_resolver=_run1_resolver)
    )
    assert set(report1.compartment_digests) == {"app/domain", "app/gateway", "app/sandbox"}
    assert {f.finding_id for f in report1.verified_findings} == {"fnd-dom", "fnd-sb"}

    def _forbid_llm(_lens: ReviewLensKind, _model_id: str) -> TestModel:
        msg = "LLM must not be invoked when compartment digests match baseline"
        raise AssertionError(msg)

    report2 = asyncio.run(
        run_adversarial_review(
            tmp_path,
            suite_config=suite_cfg,
            model_resolver=_forbid_llm,
            baseline_report=report1,
        )
    )
    assert {f.finding_id for f in report2.verified_findings} == {"fnd-dom", "fnd-sb"}
    assert len(report2.replayed_probes) == 2

    sb_file.write_text("BUG_SANDBOX = False\n", encoding="utf-8")
    run3_calls = 0

    def _empty_resolver(lens: ReviewLensKind, _model_id: str) -> TestModel:
        nonlocal run3_calls
        run3_calls += 1
        out = LensReviewOutput(lens=lens, candidates=())
        return TestModel(call_tools=[], custom_output_args=out.model_dump(mode="json"))

    report3 = asyncio.run(
        run_adversarial_review(
            tmp_path,
            suite_config=suite_cfg,
            model_resolver=_empty_resolver,
            baseline_report=report1,
        )
    )
    assert run3_calls == 4
    assert {f.finding_id for f in report3.verified_findings} == {"fnd-dom"}

    dom_file.write_text("BUG_DOMAIN = True\nEXTRA = 2\n", encoding="utf-8")
    run4_calls = 0

    def _run4_resolver(lens: ReviewLensKind, _model_id: str) -> TestModel:
        nonlocal run4_calls
        run4_calls += 1
        out = LensReviewOutput(lens=lens, candidates=())
        return TestModel(call_tools=[], custom_output_args=out.model_dump(mode="json"))

    report4 = asyncio.run(
        run_adversarial_review(
            tmp_path,
            suite_config=suite_cfg,
            model_resolver=_run4_resolver,
            baseline_report=report3,
        )
    )
    assert run4_calls == 8
    assert {f.finding_id for f in report4.verified_findings} == {"fnd-dom"}


def test_canonical_finding_deduplication_and_deterministic_sort_order(tmp_path: Path) -> None:
    """INV-DET-005: Canonical (rel_path, leaf_symbol, invariant_id) dedup & deterministic order."""
    mod_file = tmp_path / "src" / "pkg" / "gate.py"
    mod_file.parent.mkdir(parents=True, exist_ok=True)
    mod_file.write_text("MARKER_OK = 1\n", encoding="utf-8")

    dup_high = _make_sentinel_finding(
        "fnd-dup-high",
        ("src/pkg/gate.py", "GateClass.allow_cmd", 14),
        "INV-det-77",
        "MARKER_OK = 1",
        severity=FindingSeverity.HIGH,
        attack_class="prose_variant_alpha",
    )
    dup_crit = _make_sentinel_finding(
        "fnd-dup-crit",
        ("src/pkg/gate.py", "allow_cmd", 10),
        "INV-DET-77",
        "MARKER_OK = 1",
        severity=FindingSeverity.CRITICAL,
        attack_class="completely_different_prose_beta",
    )
    low_item = _make_sentinel_finding(
        "fnd-low",
        ("src/pkg/gate.py", "helper_a", 3),
        "INV-DET-88",
        "MARKER_OK = 1",
        severity=FindingSeverity.LOW,
    )
    high_item = _make_sentinel_finding(
        "fnd-high-other",
        ("src/pkg/gate.py", "helper_b", 30),
        "INV-DET-89",
        "MARKER_OK = 1",
        severity=FindingSeverity.HIGH,
    )
    suite_cfg = ReviewerSuiteConfig(
        author_model="google:gemini-3.8-pro",
        default_reviewer_model="anthropic:claude-sonnet-4-6",
        require_distinct_author_family=True,
    )

    def _run_with_order(candidates: tuple[LensCandidateFinding, ...]) -> tuple[str, ...]:
        def _resolver(lens: ReviewLensKind, _model_id: str) -> TestModel:
            cands = candidates if lens == ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM else ()
            out = LensReviewOutput(lens=lens, candidates=cands)
            return TestModel(call_tools=[], custom_output_args=out.model_dump(mode="json"))

        rep = asyncio.run(
            run_adversarial_review(tmp_path, suite_config=suite_cfg, model_resolver=_resolver)
        )
        return tuple(f.finding_id for f in rep.verified_findings)

    forward_ids = _run_with_order((low_item, dup_high, high_item, dup_crit))
    reverse_ids = _run_with_order((dup_crit, high_item, dup_high, low_item))
    assert forward_ids == ("fnd-dup-crit", "fnd-high-other", "fnd-low")
    assert reverse_ids == forward_ids

