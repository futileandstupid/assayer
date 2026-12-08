"""Workspace artifact sealer binding target tree, blueprint.json, and dossier.json digests."""

import hashlib
from pathlib import Path
from typing import Final, TypedDict

from pydantic import BaseModel, TypeAdapter, validate_call

from assayer.domain import (
    CALL_CONFIG,
    STRICT_FROZEN_CONFIG,
    ContainedPath,
    SafeRelPathStr,
    Sha256DigestStr,
    compute_sha256_hex,
    read_bounded_text,
)
from assayer.sandbox import compute_target_tree_digest

_MAX_ARTIFACT_BYTES: Final[int] = 2_000_000


class _JsonEnvelopeCheck(TypedDict, total=False):
    schema_version: str
    dossier_id: str


_JSON_ENVELOPE_ADAPTER: Final[TypeAdapter[_JsonEnvelopeCheck]] = TypeAdapter(_JsonEnvelopeCheck)


class WorkspaceSealReceipt(BaseModel):
    """Deterministic seal commitment over workspace tree, blueprint.json, and dossier.json."""

    model_config = STRICT_FROZEN_CONFIG

    workspace_digest: Sha256DigestStr
    blueprint_relpath: SafeRelPathStr
    blueprint_digest: Sha256DigestStr
    dossier_relpath: SafeRelPathStr
    dossier_digest: Sha256DigestStr
    composite_seal_digest: Sha256DigestStr


def _read_and_hash_json_artifact(resolved_root: Path, rel_path: str) -> Sha256DigestStr:
    contained = ContainedPath.from_parts(resolved_root, rel_path)
    if not contained.resolved_path.is_file():
        msg = f"Required governance artifact '{rel_path}' does not exist under workspace."
        raise FileNotFoundError(msg)
    raw_text = read_bounded_text(contained, max_bytes=_MAX_ARTIFACT_BYTES)
    _JSON_ENVELOPE_ADAPTER.validate_json(raw_text)
    raw_hex = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()
    return f"sha256:{raw_hex}"


@validate_call(config=CALL_CONFIG, validate_return=True)
def seal_assayer_workspace(
    workspace_root: Path,
    *,
    blueprint_relpath: SafeRelPathStr = "blueprint.json",
    dossier_relpath: SafeRelPathStr = "dossier.json",
) -> WorkspaceSealReceipt:
    """Verify blueprint and dossier JSON artifacts and compute composite workspace seal."""
    resolved_root = workspace_root.resolve()
    if not resolved_root.exists() or not resolved_root.is_dir():
        msg = f"Workspace root '{resolved_root}' does not exist or is not a directory."
        raise ValueError(msg)
    bp_digest = _read_and_hash_json_artifact(resolved_root, blueprint_relpath)
    ds_digest = _read_and_hash_json_artifact(resolved_root, dossier_relpath)
    ws_digest = compute_target_tree_digest(resolved_root).composite_digest
    composite = compute_sha256_hex(
        f"ws={ws_digest}|bp={blueprint_relpath}:{bp_digest}|ds={dossier_relpath}:{ds_digest}"
    )
    return WorkspaceSealReceipt(
        workspace_digest=ws_digest,
        blueprint_relpath=blueprint_relpath,
        blueprint_digest=bp_digest,
        dossier_relpath=dossier_relpath,
        dossier_digest=ds_digest,
        composite_seal_digest=composite,
    )
