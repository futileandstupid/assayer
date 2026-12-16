"""Workspace-jailed stdio Model Context Protocol (MCP) server for Assayer (INV-008)."""

import asyncio
from pathlib import Path
from typing import Annotated, Final

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field, ValidationError, validate_call

from assayer.domain import (
    ALL_REVIEW_LENSES,
    CALL_CONFIG,
    STRICT_FROZEN_CONFIG,
    AdversarialReviewReport,
    ContainedPath,
    CounterexampleProbe,
    IdentifierStr,
    InstanceGuard,
    ModelFamily,
    ProbeExpectation,
    ProbeLanguage,
    ReviewerSuiteConfig,
    SourceCodeText,
    WitnessExecutionReceipt,
    classify_model_family,
)
from assayer.lenses import (
    DEFAULT_AUTHOR_MODEL,
    DEFAULT_REVIEWER_MODEL,
    run_adversarial_review,
)
from assayer.sandbox import (
    TargetTreeDigest,
    compute_target_tree_digest,
    execute_counterexample_probe,
    materialize_ephemeral_snapshot,
    resolve_target_venv_python,
    verify_target_immutability,
)

SERVER_NAME: Final[str] = "assayer"
SERVER_VERSION: Final[str] = "0.1.0"

_READ_ONLY_TOOL_ANNOTATIONS: Final[ToolAnnotations] = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
_SERVER_INSTRUCTIONS: Final[str] = (
    "Assayer workspace-jailed adversarial review MCP server. Provides read-only SHA-256 "
    "working-tree/Git-index digest attestation, cross-family model routing validation, "
    "ephemeral-snapshot counterexample probe execution, and 4-lens witness-gated review "
    "without mutating the target checkout."
)

type GuardedMcpServer = Annotated[MCPServer[object], InstanceGuard(MCPServer)]


class RoutingValidationResult(BaseModel):
    """Typed MCP response summarizing validated cross-family reviewer model assignments."""

    model_config = STRICT_FROZEN_CONFIG

    author_family: ModelFamily | None = None
    distinct_family_enforced: bool
    lens_models: Annotated[dict[IdentifierStr, IdentifierStr], Field(max_length=4)]


def _resolve_jailed_dir(anchor_root: Path, subpath: str) -> Path:
    try:
        contained = ContainedPath.from_parts(anchor_root, subpath)
    except (ValidationError, ValueError) as exc:
        raise ToolError(str(exc)) from exc
    if not contained.resolved_path.is_dir():
        msg = f"Target subpath '{subpath}' is not an existing directory."
        raise ToolError(msg)
    return contained.resolved_path


def _register_digest_tool(server: MCPServer[object], anchor_root: Path) -> None:
    def _compute_digest(subpath: IdentifierStr = ".") -> TargetTreeDigest:
        jailed_dir = _resolve_jailed_dir(anchor_root, subpath)
        return compute_target_tree_digest(jailed_dir)

    server.add_tool(
        _compute_digest,
        name="assayer_compute_digest",
        title="Compute Target Tree & Git Index Digest",
        description="Compute SHA-256 immutability digest for a jailed workspace directory.",
        annotations=_READ_ONLY_TOOL_ANNOTATIONS,
        structured_output=True,
    )


def _register_routing_tool(server: MCPServer[object]) -> None:
    def _validate_routing(
        author_model: IdentifierStr = DEFAULT_AUTHOR_MODEL,
        default_reviewer_model: IdentifierStr = DEFAULT_REVIEWER_MODEL,
        require_distinct_author_family: bool = True,
    ) -> RoutingValidationResult:
        try:
            cfg = ReviewerSuiteConfig(
                author_model=author_model,
                default_reviewer_model=default_reviewer_model,
                require_distinct_author_family=require_distinct_author_family,
            )
        except (ValidationError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        author_fam = (
            classify_model_family(cfg.author_model) if cfg.author_model is not None else None
        )
        assignments = {lens.value: cfg.model_for_lens(lens) for lens in ALL_REVIEW_LENSES}
        return RoutingValidationResult(
            author_family=author_fam,
            distinct_family_enforced=cfg.require_distinct_author_family,
            lens_models=assignments,
        )

    server.add_tool(
        _validate_routing,
        name="assayer_validate_routing",
        title="Validate Cross-Family Reviewer Routing",
        description="Verify epistemic model-family separation across all four review lenses.",
        annotations=_READ_ONLY_TOOL_ANNOTATIONS,
        structured_output=True,
    )


def _register_probe_tool(server: MCPServer[object], anchor_root: Path) -> None:
    def _run_probe(
        probe_id: IdentifierStr,
        language: IdentifierStr,
        probe_rel_path: IdentifierStr,
        probe_source: SourceCodeText,
        expectation: IdentifierStr = "expect_witness_sentinel",
        claim_mismatch_probe: bool = False,
    ) -> WitnessExecutionReceipt:
        try:
            probe = CounterexampleProbe(
                probe_id=probe_id,
                language=ProbeLanguage(language),
                probe_rel_path=probe_rel_path,
                probe_source=probe_source,
                expectation=ProbeExpectation(expectation),
                claim_mismatch_probe=claim_mismatch_probe,
            )
        except (ValidationError, ValueError) as exc:
            raise ToolError(str(exc)) from exc
        venv_py = resolve_target_venv_python(anchor_root)
        with materialize_ephemeral_snapshot(anchor_root) as snapshot:
            receipt = execute_counterexample_probe(
                snapshot.snapshot_root,
                probe,
                target_venv_python=venv_py,
            )
            baseline = snapshot.baseline_digest
        verify_target_immutability(anchor_root, baseline)
        return receipt

    server.add_tool(
        _run_probe,
        name="assayer_run_probe",
        title="Execute Ephemeral Counterexample Probe",
        description="Run a polyglot probe inside a detached snapshot and verify zero mutation.",
        annotations=_READ_ONLY_TOOL_ANNOTATIONS,
        structured_output=True,
    )


def _register_review_tool(server: MCPServer[object], anchor_root: Path) -> None:
    async def _review_workspace(
        subpath: IdentifierStr = ".",
        target_label: IdentifierStr = "workspace",
        author_model: IdentifierStr = DEFAULT_AUTHOR_MODEL,
        default_reviewer_model: IdentifierStr = DEFAULT_REVIEWER_MODEL,
        require_distinct_author_family: bool = True,
        include_harness: bool = False,
    ) -> AdversarialReviewReport:
        jailed_dir = _resolve_jailed_dir(anchor_root, subpath)
        try:
            cfg = ReviewerSuiteConfig(
                author_model=author_model,
                default_reviewer_model=default_reviewer_model,
                require_distinct_author_family=require_distinct_author_family,
            )
            return await run_adversarial_review(
                jailed_dir,
                target_label=target_label,
                suite_config=cfg,
                include_harness=include_harness,
            )
        except (OSError, RuntimeError, TimeoutError, ValidationError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    server.add_tool(
        _review_workspace,
        name="assayer_review_workspace",
        title="Execute 4-Lens Witness-Gated Adversarial Review",
        description="Fan out all four adversarial lenses and prune non-reproducing hypotheses.",
        annotations=_READ_ONLY_TOOL_ANNOTATIONS,
        structured_output=True,
    )


@validate_call(config=CALL_CONFIG, validate_return=True)
def build_assayer_mcp_server(workspace_root: Path) -> GuardedMcpServer:
    """Construct a workspace-jailed stdio MCPServer exposing 4 read-only Assayer tools."""
    anchor_root = workspace_root.resolve()
    if not anchor_root.exists() or not anchor_root.is_dir():
        msg = f"Workspace root '{anchor_root}' does not exist or is not a directory."
        raise ValueError(msg)
    server: MCPServer[object] = MCPServer(
        name=SERVER_NAME,
        title="Assayer Witness-Gated Adversarial Review Gate",
        instructions=_SERVER_INSTRUCTIONS,
        version=SERVER_VERSION,
        log_level="WARNING",
    )
    _register_digest_tool(server, anchor_root)
    _register_routing_tool(server)
    _register_probe_tool(server, anchor_root)
    _register_review_tool(server, anchor_root)
    return server


@validate_call(config=CALL_CONFIG, validate_return=True)
def run_assayer_stdio_mcp(workspace_root: Path) -> None:
    """Run the workspace-jailed Assayer MCP server over stdio JSON-RPC."""
    server = build_assayer_mcp_server(workspace_root)
    asyncio.run(server.run_stdio_async())
