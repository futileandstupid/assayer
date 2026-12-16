"""Stream-injected command-line entrypoint for Assayer review, PR, MCP, plugin, and seal."""

import argparse
import asyncio
from collections.abc import Callable, Mapping, Sequence
from io import TextIOBase
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final, TextIO

from pydantic import Field, ValidationError, validate_call

from assayer.domain import (
    CALL_CONFIG,
    AdversarialReviewReport,
    ContainedPath,
    IdentifierStr,
    InstanceGuard,
    ReviewDecision,
    ReviewerSuiteConfig,
    read_bounded_text,
)
from assayer.gateway.github_pr import GitHubPrReviewRequest, publish_github_pr_review
from assayer.gateway.mcp_server import run_assayer_stdio_mcp
from assayer.gateway.plugin_bundle import install_assayer_plugin
from assayer.gateway.sealer import seal_assayer_workspace
from assayer.lenses import (
    DEFAULT_AUTHOR_MODEL,
    DEFAULT_REVIEWER_MODEL,
    LensModelResolver,
    run_adversarial_review,
)
from assayer.sandbox import compute_target_tree_digest

type CliArgvSeq = Annotated[Sequence[IdentifierStr], Field(max_length=64)]
type GuardedTextStream = Annotated[TextIO, InstanceGuard(TextIOBase)]


def _resolve_root_arg(base_dir: Path, raw_root: str) -> Path:
    if not raw_root or raw_root == ".":
        return base_dir
    return base_dir.joinpath(raw_root).resolve()


def _configure_review_parser(review_p: argparse.ArgumentParser) -> None:
    review_p.add_argument("--root", default=".", help="Target repository directory.")
    review_p.add_argument("--label", default="workspace", help="Logical target label.")
    review_p.add_argument(
        "--author-model",
        default=DEFAULT_AUTHOR_MODEL,
        help="Author model identifier for cross-family separation.",
    )
    review_p.add_argument(
        "--reviewer-model",
        default=DEFAULT_REVIEWER_MODEL,
        help="Default reviewer model identifier.",
    )
    review_p.add_argument(
        "--format",
        dest="output_format",
        choices=("json", "markdown"),
        default="json",
        help="Report projection format.",
    )
    review_p.add_argument(
        "--baseline-report",
        default=None,
        help="Relative path to baseline AdversarialReviewReport JSON for witness replay.",
    )
    review_p.add_argument(
        "--write-report",
        default=None,
        help="Relative path under working directory to write JSON review report.",
    )
    review_p.add_argument(
        "--include-harness",
        action="store_true",
        default=False,
        help="Include upstream .agents/plugins/jezz harness files in prompt assembly.",
    )


def _configure_pr_parser(pr_p: argparse.ArgumentParser) -> None:
    pr_p.add_argument("--report", required=True, help="Relative path to report JSON file.")
    pr_p.add_argument("--repo", required=True, help="Target GitHub 'owner/repo' slug.")
    pr_p.add_argument("--pr", dest="pull_number", type=int, required=True, help="PR number.")
    pr_p.add_argument("--sha", dest="commit_sha", required=True, help="Reviewed commit SHA.")
    pr_p.add_argument("--author", dest="pr_author", required=True, help="PR author login.")
    pr_p.add_argument("--bot", dest="bot_login", required=True, help="Bot reviewer login.")
    pr_p.add_argument(
        "--token-uri",
        default="env://ASSAYER_GITHUB_BOT_TOKEN",
        help="Bot token URI (env://, pass://, op://, keychain://).",
    )
    pr_p.add_argument(
        "--apply",
        action="store_true",
        default=False,
        help="Execute live HTTPS POST (defaults to dry-run).",
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="assayer",
        description="Assayer witness-gated adversarial code review CLI.",
        exit_on_error=False,
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)
    _configure_review_parser(
        sub.add_parser("review", help="Run 4-lens witness-gated adversarial review.")
    )
    _configure_pr_parser(
        sub.add_parser("pr", help="Plan or publish HTTPS REST v3 GitHub PR review.")
    )

    mcp_p = sub.add_parser("mcp", help="Run workspace-jailed stdio MCP server.")
    mcp_p.add_argument("--root", default=".", help="Workspace jail root directory.")

    plug_p = sub.add_parser("init-plugin", help="Generate portable Antigravity plugin bundle.")
    plug_p.add_argument("--root", default=".", help="Target workspace root directory.")
    plug_p.add_argument("--overwrite", action="store_true", default=False)

    seal_p = sub.add_parser("seal", help="Compute composite workspace/blueprint/dossier seal.")
    seal_p.add_argument("--root", default=".", help="Target workspace root directory.")
    seal_p.add_argument("--blueprint", default="blueprint.json")
    seal_p.add_argument("--dossier", default="dossier.json")

    dig_p = sub.add_parser("digest", help="Compute SHA-256 working-tree and Git-index digest.")
    dig_p.add_argument("--root", default=".", help="Target workspace root directory.")
    return parser


def _load_optional_baseline_report(
    base_dir: Path,
    raw_relpath: object,
) -> AdversarialReviewReport | None:
    if raw_relpath is None:
        return None
    baseline_path = ContainedPath.from_parts(base_dir, str(raw_relpath))
    return AdversarialReviewReport.model_validate_json(read_bounded_text(baseline_path))


def _resolve_optional_write_report(base_dir: Path, raw_relpath: object) -> ContainedPath | None:
    if raw_relpath is None:
        return None
    return ContainedPath.from_parts(base_dir, str(raw_relpath))


def _handle_review_cmd(
    ns: argparse.Namespace,
    stdout: TextIO,
    base_dir: Path,
    model_resolver: LensModelResolver | None = None,
) -> int:
    target = _resolve_root_arg(base_dir, str(ns.root))
    baseline = _load_optional_baseline_report(base_dir, ns.baseline_report)
    write_target = _resolve_optional_write_report(base_dir, ns.write_report)
    suite = ReviewerSuiteConfig(
        author_model=str(ns.author_model),
        default_reviewer_model=str(ns.reviewer_model),
        require_distinct_author_family=True,
    )
    report = asyncio.run(
        run_adversarial_review(
            target,
            target_label=str(ns.label),
            suite_config=suite,
            model_resolver=model_resolver,
            baseline_report=baseline,
            include_harness=bool(ns.include_harness),
        )
    )
    json_payload = report.model_dump_json(indent=2)
    if write_target is not None:
        write_target.resolved_path.parent.mkdir(parents=True, exist_ok=True)
        write_target.resolved_path.write_text(json_payload + "\n", encoding="utf-8")
    rendered = json_payload if str(ns.output_format) == "json" else report.to_markdown()
    stdout.write(rendered + "\n")
    return 1 if report.decision == ReviewDecision.REQUEST_CHANGES else 0


def _handle_pr_cmd(ns: argparse.Namespace, stdout: TextIO, base_dir: Path) -> int:
    report_path = ContainedPath.from_parts(base_dir, str(ns.report))
    report = AdversarialReviewReport.model_validate_json(read_bounded_text(report_path))
    req = GitHubPrReviewRequest(
        repo_slug=str(ns.repo),
        pull_number=int(ns.pull_number),
        commit_sha=str(ns.commit_sha),
        bot_token_uri=str(ns.token_uri),
        pr_author_login=str(ns.pr_author),
        bot_login=str(ns.bot_login),
    )
    receipt = publish_github_pr_review(report, req, apply=bool(ns.apply))
    stdout.write(receipt.model_dump_json(indent=2) + "\n")
    return 0


def _handle_mcp_cmd(ns: argparse.Namespace, stdout: TextIO, base_dir: Path) -> int:
    _ = stdout
    run_assayer_stdio_mcp(_resolve_root_arg(base_dir, str(ns.root)))
    return 0


def _handle_init_plugin_cmd(ns: argparse.Namespace, stdout: TextIO, base_dir: Path) -> int:
    target = _resolve_root_arg(base_dir, str(ns.root))
    receipt = install_assayer_plugin(target, overwrite=bool(ns.overwrite))
    stdout.write(receipt.model_dump_json(indent=2) + "\n")
    return 0


def _handle_seal_cmd(ns: argparse.Namespace, stdout: TextIO, base_dir: Path) -> int:
    target = _resolve_root_arg(base_dir, str(ns.root))
    receipt = seal_assayer_workspace(
        target,
        blueprint_relpath=str(ns.blueprint),
        dossier_relpath=str(ns.dossier),
    )
    stdout.write(receipt.model_dump_json(indent=2) + "\n")
    return 0


def _handle_digest_cmd(ns: argparse.Namespace, stdout: TextIO, base_dir: Path) -> int:
    target = _resolve_root_arg(base_dir, str(ns.root))
    digest = compute_target_tree_digest(target)
    stdout.write(digest.model_dump_json(indent=2) + "\n")
    return 0


_CLI_DISPATCH: Final[Mapping[str, Callable[[argparse.Namespace, TextIO, Path], int]]] = (
    MappingProxyType(
        {
            "digest": _handle_digest_cmd,
            "init-plugin": _handle_init_plugin_cmd,
            "mcp": _handle_mcp_cmd,
            "pr": _handle_pr_cmd,
            "review": _handle_review_cmd,
            "seal": _handle_seal_cmd,
        }
    )
)


@validate_call(config=CALL_CONFIG, validate_return=True)
def run_assayer_cli(
    argv: CliArgvSeq,
    *,
    stdout: GuardedTextStream,
    stderr: GuardedTextStream,
    cwd: Path | None = None,
    model_resolver: LensModelResolver | None = None,
) -> int:
    """Parse argv, execute requested Assayer subcommand, and write structured output to streams."""
    base_dir = cwd.resolve() if cwd is not None else Path.cwd().resolve()
    parser = _build_cli_parser()
    try:
        parsed_ns = parser.parse_args(list(argv))
    except SystemExit as exc:
        return 0 if exc.code in (0, None) else 2
    except argparse.ArgumentError as exc:
        stderr.write(f"assayer argument error: {exc}\n")
        return 2

    subcommand = str(parsed_ns.subcommand)
    handler = _CLI_DISPATCH.get(subcommand)
    if handler is None:
        stderr.write(f"assayer error: unknown subcommand '{parsed_ns.subcommand}'.\n")
        return 2
    try:
        if subcommand == "review":
            return _handle_review_cmd(parsed_ns, stdout, base_dir, model_resolver)
        return handler(parsed_ns, stdout, base_dir)
    except (
        FileExistsError,
        FileNotFoundError,
        OSError,
        RuntimeError,
        ValidationError,
        ValueError,
    ) as exc:
        stderr.write(f"assayer error: {exc}\n")
        return 1
