"""Portable Antigravity plugin bundle generator with dynamic relative path anchoring."""

from pathlib import Path
from typing import Annotated, Final

from pydantic import BaseModel, Field, validate_call

from assayer.domain import (
    CALL_CONFIG,
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    ContainedPath,
    IdentifierStr,
    SafeRelPathStr,
    Sha256DigestStr,
    ShortText,
    compute_sha256_hex,
)

PLUGIN_NAME: Final[str] = "assayer"
ASSAYER_REPOSITORY_URL: Final[str] = "https://github.com/futileandstupid/assayer"

_PLUGIN_JSON_REL: Final[str] = ".agents/plugins/assayer/plugin.json"
_MCP_CONFIG_REL: Final[str] = ".agents/plugins/assayer/mcp_config.json"
_SKILL_MD_REL: Final[str] = ".agents/plugins/assayer/skills/assayer-review/SKILL.md"

_PORTABLE_MCP_SHELL_BOOT: Final[str] = (
    'REPO_ROOT="$(CDPATH= cd -- "${PLUGIN_ROOT:-.}/../../.." && pwd)"; '
    'ASSAYER_BIN="$REPO_ROOT/.venv/bin/assayer"; '
    '[ -x "$ASSAYER_BIN" ] || ASSAYER_BIN=assayer; '
    'exec "$ASSAYER_BIN" mcp --root "$REPO_ROOT"'
)

_ASSAYER_SKILL_MARKDOWN: Final[str] = (
    "---\n"
    "name: assayer-review\n"
    "description: Execute witness-gated 4-lens adversarial review without target mutation.\n"
    "---\n\n"
    "# Assayer Witness-Gated Adversarial Review Skill\n\n"
    "## Workflow\n"
    "1. Verify baseline repository immutability digest via MCP tool `assayer_compute_digest`.\n"
    "2. Validate cross-family epistemic model separation via `assayer_validate_routing`.\n"
    "3. Run 4-lens witness-gated review via `assayer_review_workspace` or individual probes "
    "via `assayer_run_probe`.\n"
    "4. Emit findings strictly with a verified witness receipt and `WholeClassClosureSpec`.\n"
    "5. Keep GitHub PR review publication dry-run unless human confirmation grants `--apply`.\n"
)


class _PluginManifestDoc(BaseModel):
    model_config = STRICT_FROZEN_CONFIG

    name: IdentifierStr
    repository: ShortText


class _McpServerCommandSpec(BaseModel):
    model_config = STRICT_FROZEN_CONFIG

    command: IdentifierStr
    args: Annotated[tuple[ShortText, ...], WIRE_TUPLE_VALIDATOR, Field(min_length=1, max_length=8)]


class _McpServersEnvelope(BaseModel):
    model_config = STRICT_FROZEN_CONFIG

    assayer: _McpServerCommandSpec


class _McpConfigDoc(BaseModel):
    model_config = STRICT_FROZEN_CONFIG

    mcpServers: _McpServersEnvelope


class PluginInstallReceipt(BaseModel):
    """Deterministic receipt summarizing portable Antigravity plugin artifacts written."""

    model_config = STRICT_FROZEN_CONFIG

    plugin_name: IdentifierStr
    written_rel_paths: Annotated[
        tuple[SafeRelPathStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=3, max_length=8),
    ]
    bundle_digest: Sha256DigestStr


def _build_portable_plugin_payloads() -> tuple[tuple[str, str], ...]:
    plugin_doc = _PluginManifestDoc(
        name=PLUGIN_NAME,
        repository=ASSAYER_REPOSITORY_URL,
    )
    mcp_doc = _McpConfigDoc(
        mcpServers=_McpServersEnvelope(
            assayer=_McpServerCommandSpec(
                command="sh",
                args=("-c", _PORTABLE_MCP_SHELL_BOOT),
            )
        )
    )
    return (
        (_PLUGIN_JSON_REL, plugin_doc.model_dump_json(indent=2) + "\n"),
        (_MCP_CONFIG_REL, mcp_doc.model_dump_json(indent=2) + "\n"),
        (_SKILL_MD_REL, _ASSAYER_SKILL_MARKDOWN),
    )


@validate_call(config=CALL_CONFIG, validate_return=True)
def install_assayer_plugin(
    target_root: Path,
    *,
    overwrite: bool = False,
) -> PluginInstallReceipt:
    """Write portable .agents/plugins/assayer bundle under target_root with zero host paths."""
    resolved_root = target_root.resolve()
    if not resolved_root.exists() or not resolved_root.is_dir():
        msg = f"Target root '{resolved_root}' does not exist or is not a directory."
        raise ValueError(msg)

    payloads = _build_portable_plugin_payloads()
    targets = tuple(
        (rel_path, ContainedPath.from_parts(resolved_root, rel_path), content)
        for rel_path, content in payloads
    )
    if not overwrite:
        existing = [rel for rel, dest, _ in targets if dest.resolved_path.exists()]
        if existing:
            msg = f"Plugin artifact(s) already exist under target root: {existing}."
            raise FileExistsError(msg)

    digest_parts: list[str] = []
    written: list[str] = []
    for rel_path, dest, content in targets:
        dest.resolved_path.parent.mkdir(parents=True, exist_ok=True)
        dest.resolved_path.write_text(content, encoding="utf-8")
        written.append(rel_path)
        digest_parts.append(f"{rel_path}:{compute_sha256_hex(content)}")

    return PluginInstallReceipt(
        plugin_name=PLUGIN_NAME,
        written_rel_paths=tuple(written),
        bundle_digest=compute_sha256_hex("|".join(digest_parts)),
    )
