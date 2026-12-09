"""Gateway verification suite for GitHub PR REST v3, CLI, stdio MCP, plugin, and sealer."""

import asyncio
import io
import json
from pathlib import Path

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import SecretStr, ValidationError

from assayer.domain import (
    AdversarialReviewReport,
    ContainedPath,
    DomainInvariantSpec,
    FindingSeverity,
    ProbeLanguage,
    ReviewDecision,
    ReviewLensKind,
    SecretUriRef,
    VerifiedReviewFinding,
    WholeClassClosureSpec,
    WitnessExecutionReceipt,
    WitnessVerdict,
    read_bounded_text,
)
from assayer.gateway import (
    GitHubPrReviewRequest,
    build_assayer_mcp_server,
    install_assayer_plugin,
    publish_github_pr_review,
    resolve_secret_uri_value,
    run_assayer_cli,
    seal_assayer_workspace,
)

SAMPLE_SHA = "sha256:" + ("c" * 64)


def _build_blocking_report() -> AdversarialReviewReport:
    receipt = WitnessExecutionReceipt(
        probe_id="prb-gw-01",
        verdict=WitnessVerdict.VERIFIED_COUNTEREXAMPLE,
        language=ProbeLanguage.PYTHON,
        exit_code=0,
        timed_out=False,
        duration_ms=9,
        stdout_preview="reproduced allowlist bypass",
        stderr_preview="",
        receipt_digest=SAMPLE_SHA,
    )
    closure = WholeClassClosureSpec(
        attack_equivalence_class="wrapper_allowlist_bypass",
        existing_gate_blind_spot="Gate checks argv[0] prefix without unwrapping env binaries.",
        target_invariant=DomainInvariantSpec(
            invariant_id="INV-701",
            statement="Reject all wrapper and interpreter indirect execution vectors.",
            verification_symbol="test_reject_wrapper_vectors",
        ),
    )
    finding = VerifiedReviewFinding(
        finding_id="fnd-gw-01",
        lens=ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM,
        severity=FindingSeverity.CRITICAL,
        rel_path="src/pkg/gate.py",
        line=19,
        symbol="check_command",
        title="Wrapper binary bypasses prefix gate",
        summary="Prefixing command with env bypasses denylist prefix inspection.",
        confidence_bps=10_000,
        witness_receipt=receipt,
        closure_spec=closure,
    )
    return AdversarialReviewReport.from_findings(
        target_label="futileandstupid/demo",
        pre_review_digest=SAMPLE_SHA,
        post_review_digest=SAMPLE_SHA,
        findings=(finding,),
    )


def _assert_invalid_pr_requests_rejected() -> None:
    for kwargs in (
        {
            "repo_slug": "futileandstupid/demo",
            "pull_number": 42,
            "commit_sha": "deadbeef1234",
            "bot_token_uri": "env://ASSAYER_BOT_TOKEN",
            "pr_author_login": "SameActor",
            "bot_login": "sameactor",
        },
        {
            "repo_slug": "futileandstupid/demo",
            "pull_number": 42,
            "commit_sha": "deadbeef1234",
            "bot_token_uri": "env://ASSAYER_BOT_TOKEN",
            "pr_author_login": "author-user",
            "bot_login": "assayer-bot",
            "api_base_url": "http://api.github.com",
        },
        {
            "repo_slug": "futileandstupid/demo",
            "pull_number": 42,
            "commit_sha": "deadbeef1234",
            "bot_token_uri": "file:///bad/secret",
            "pr_author_login": "author-user",
            "bot_login": "assayer-bot",
        },
    ):
        with pytest.raises(ValidationError):
            GitHubPrReviewRequest.model_validate(kwargs)


def test_github_pr_adapter_dry_run_vs_apply_and_https_rest() -> None:
    """INV-007: Dry-run emits 0 HTTP calls; apply=True posts HTTPS REST v3 with URI secrets."""
    report = _build_blocking_report()
    _assert_invalid_pr_requests_rejected()

    request_count = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        assert req.method == "POST"
        assert (
            str(req.url)
            == "https://api.github.com/repos/futileandstupid/demo/pulls/42/reviews"
        )
        assert req.headers["Authorization"] == "Bearer resolved_bot_credential"
        assert req.headers["X-GitHub-Api-Version"] == "2022-11-28"
        payload = json.loads(req.content.decode("utf-8"))
        assert payload["event"] == "REQUEST_CHANGES"
        assert payload["commit_id"] == "deadbeef1234"
        assert "INV-701" in payload["body"]
        return httpx.Response(
            200,
            json={"id": 9042, "state": "CHANGES_REQUESTED", "html_url": "https://github.com"},
        )

    mock_transport = httpx.MockTransport(_handler)
    pr_req = GitHubPrReviewRequest(
        repo_slug="futileandstupid/demo",
        pull_number=42,
        commit_sha="deadbeef1234",
        bot_token_uri="env://ASSAYER_BOT_TOKEN",
        pr_author_login="author-user",
        bot_login="assayer-bot",
    )

    dry_receipt = publish_github_pr_review(report, pr_req, apply=False, transport=mock_transport)
    assert request_count == 0
    assert dry_receipt.applied is False
    assert dry_receipt.http_status is None
    assert dry_receipt.review_id is None
    assert dry_receipt.event == ReviewDecision.REQUEST_CHANGES

    live_receipt = publish_github_pr_review(
        report,
        pr_req,
        apply=True,
        transport=mock_transport,
        env_lookup={"ASSAYER_BOT_TOKEN": "resolved_bot_credential"},
    )
    assert request_count == 1
    assert live_receipt.applied is True
    assert live_receipt.http_status == 200
    assert live_receipt.review_id == 9042

    def _vault_fetch(ref: SecretUriRef) -> SecretStr:
        assert ref.scheme == "op"
        return SecretStr("vault_resolved_credential")

    vault_secret = resolve_secret_uri_value(
        "op://security/assayer/bot_token",
        vault_resolver=_vault_fetch,
    )
    assert vault_secret.get_secret_value() == "vault_resolved_credential"


def _verify_mcp_server_jail(mcp_ws: Path) -> set[str]:
    server = build_assayer_mcp_server(mcp_ws)
    tools = asyncio.run(server.list_tools())
    for tool in tools:
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
    digest_res = asyncio.run(server.call_tool("assayer_compute_digest", {"subpath": "."}))
    assert not getattr(digest_res, "is_error", False)
    with pytest.raises(ToolError):
        asyncio.run(server.call_tool("assayer_compute_digest", {"subpath": "../plugin_ws"}))
    return {tool.name for tool in tools}


def _invoke_cli_json(argv: tuple[str, ...], cwd: Path) -> dict[str, object]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    exit_code = run_assayer_cli(argv, stdout=out_buf, stderr=err_buf, cwd=cwd)
    assert exit_code == 0
    assert err_buf.getvalue() == ""
    parsed: dict[str, object] = json.loads(out_buf.getvalue())
    return parsed


def test_cli_mcp_and_portable_plugin_roundtrip(tmp_path: Path) -> None:
    """INV-008: CLI, workspace-jailed MCP server, plugin bundle, and sealer emit 0 host paths."""
    plugin_target = tmp_path / "plugin_ws"
    plugin_target.mkdir()
    install_receipt = install_assayer_plugin(plugin_target)
    assert len(install_receipt.written_rel_paths) == 3

    for rel_path in install_receipt.written_rel_paths:
        rendered = (plugin_target / rel_path).read_text(encoding="utf-8")
        assert str(plugin_target) not in rendered
        assert str(tmp_path) not in rendered

    with pytest.raises(FileExistsError):
        install_assayer_plugin(plugin_target, overwrite=False)
    overwrite_receipt = install_assayer_plugin(plugin_target, overwrite=True)
    assert overwrite_receipt.bundle_digest == install_receipt.bundle_digest

    mcp_ws = tmp_path / "mcp_ws"
    mcp_ws.mkdir()
    (mcp_ws / "sample.py").write_text("VALUE = 42\n", encoding="utf-8")
    (mcp_ws / "blueprint.json").write_text('{"schema_version": "1.3"}\n', encoding="utf-8")
    (mcp_ws / "dossier.json").write_text('{"dossier_id": "DOS-01"}\n', encoding="utf-8")

    tool_names = _verify_mcp_server_jail(mcp_ws)
    assert tool_names == {
        "assayer_compute_digest",
        "assayer_validate_routing",
        "assayer_run_probe",
        "assayer_review_workspace",
    }

    seal_direct = seal_assayer_workspace(mcp_ws)
    cli_seal = _invoke_cli_json(("seal", "--root", "."), mcp_ws)
    assert cli_seal["composite_seal_digest"] == seal_direct.composite_seal_digest

    (mcp_ws / "report.json").write_text(
        _build_blocking_report().model_dump_json(indent=2),
        encoding="utf-8",
    )
    pr_payload = _invoke_cli_json(
        (
            "pr",
            "--report",
            "report.json",
            "--repo",
            "futileandstupid/demo",
            "--pr",
            "11",
            "--sha",
            "abcdef123456",
            "--author",
            "alice",
            "--bot",
            "assayer-bot",
        ),
        mcp_ws,
    )
    assert pr_payload["applied"] is False
    assert pr_payload["event"] == "REQUEST_CHANGES"


def test_blueprint_excludes_residual_starter_rooms() -> None:
    """INV-009: Workspace excludes src/ledger_starter and blueprint.json has 5 assayer rooms."""
    repo_root = Path(__file__).resolve().parents[1]
    starter_dir = ContainedPath.from_parts(repo_root, "src/ledger_starter")
    blueprint_file = ContainedPath.from_parts(repo_root, "blueprint.json")
    raw_blueprint: dict[str, object] = json.loads(read_bounded_text(blueprint_file))
    raw_rooms = raw_blueprint["rooms"]
    assert isinstance(raw_rooms, list)
    room_ids: set[str] = set()
    for entry in raw_rooms:
        assert isinstance(entry, dict)
        room_id = entry["room_id"]
        assert isinstance(room_id, str)
        room_ids.add(room_id)
    assert not starter_dir.resolved_path.exists()
    assert room_ids == {
        "assayer",
        "assayer/domain",
        "assayer/gateway",
        "assayer/lenses",
        "assayer/sandbox",
    }
