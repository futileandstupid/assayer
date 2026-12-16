"""Orthogonal outside-the-envelope system prompts and sharded snapshot context assembly."""

import ast
import hashlib
import os
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Annotated, Final

from pydantic import BaseModel, Field, validate_call

from assayer.domain import (
    CALL_CONFIG,
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BudgetExceededError,
    ContainedPath,
    IdentifierStr,
    LoopBudget,
    MaxReadBytesInt,
    MaxStepsInt,
    NonEmptyText,
    ReviewLensKind,
    SafeRelPathStr,
    Sha256DigestStr,
    SourceCodeText,
    read_bounded_text,
)
from assayer.lenses.attack_surface import (
    SKIPPED_SNAPSHOT_DIRS,
    build_static_attack_surface_ledger,
    is_excluded_review_relpath,
)

_REVIEWABLE_SUFFIXES: Final[frozenset[str]] = frozenset(
    {
        ".go",
        ".json",
        ".md",
        ".py",
        ".rs",
        ".toml",
        ".ts",
        ".tsx",
        ".yaml",
        ".yml",
    }
)
_PRIMARY_SOURCE_ROOTS: Final[frozenset[str]] = frozenset(
    {"cmd", "crates", "internal", "packages", "src"}
)
_CORE_MANIFEST_FILES: Final[frozenset[str]] = frozenset(
    {
        "AGENTS.md",
        "Cargo.toml",
        "README.md",
        "go.mod",
        "package.json",
        "pyproject.toml",
        "tsconfig.json",
    }
)
_PER_FILE_READ_CAP_BYTES: Final[int] = 32_768
_PER_AST_IMPORT_BYTES: Final[int] = 262_144
_IO_HASH_CHUNK_BYTES: Final[int] = 65_536
_MAX_FILE_CHUNKS: Final[int] = 16_384
_MAX_WALK_STEPS: Final[int] = 200_000
_MAX_AST_NODES: Final[int] = 200_000

_SENTINEL_PROBE_PROTOCOL: Final[str] = (
    " Use the prepended Static AST Attack-Surface Ledger for systematic boundary enumeration. "
    "Python probes execute with <snapshot_root>/src on PYTHONPATH under the target workspace's "
    "read-only .venv interpreter, so import target modules directly. Keep expectation set to "
    "'expect_witness_sentinel' (default), and emit print(\"ASSAYER_WITNESS_VERIFIED\") followed "
    "by raise SystemExit(42) ONLY when the counterexample reproduces (raise SystemExit(0) "
    "otherwise)."
)

_LENS_SYSTEM_PROMPTS: Final[Mapping[ReviewLensKind, str]] = MappingProxyType(
    {
        ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM: (
            "You are Assayer's Gate & Allowlist Red-Team specialist. Probe outside the intended "
            "envelope of security gates, command/path allowlists, PreToolUse hooks, symlink and "
            "traversal containment, parser/shell aliasing, and secret-URI boundaries. Emit zero "
            "stylistic commentary. Every candidate finding MUST name the whole attack equivalence "
            "class (WholeClassClosureSpec) and supply a minimal deterministic CounterexampleProbe "
            "that reproduces the bypass inside a detached snapshot." + _SENTINEL_PROBE_PROTOCOL
        ),
        ReviewLensKind.SEMANTIC_AND_SOLVER_DIVERGENCE: (
            "You are Assayer's Semantic & Solver Divergence specialist. Hunt mismatches between "
            "static type annotations, Pydantic validators, @icontract pre/postconditions, "
            "Z3/SMT encodings, vacuous tautologies, and runtime execution behavior (such as "
            "NaN/Inf edge cases, integer truncation, coercion drift, or unguarded boundaries). "
            "Every candidate finding MUST include a WholeClassClosureSpec and an executable "
            "CounterexampleProbe demonstrating the semantic divergence." + _SENTINEL_PROBE_PROTOCOL
        ),
        ReviewLensKind.FAULT_AND_FALLBACK_ENVELOPE: (
            "You are Assayer's Fault & Fallback Envelope specialist. Stress degraded execution "
            "paths: missing wall-clock timeouts, partial state mutation prior to rollback, "
            "unbounded loop or stream memory growth, swallowed exceptions, and unsafe fallback "
            "defaults when external subprocesses or network transports fail. Every candidate "
            "finding MUST include a WholeClassClosureSpec and a deterministic CounterexampleProbe "
            "whenever locally reproducible." + _SENTINEL_PROBE_PROTOCOL
        ),
        ReviewLensKind.CLAIM_AND_ORACLE_INTEGRITY: (
            "You are Assayer's Claim & Oracle Integrity specialist. Audit whether README claims, "
            "CLI flags, charter invariants, docstrings, and test assertions match actual runtime "
            "behavior, and expose tautological or mock-only tests that pass even when invariants "
            "break. Set claim_mismatch_probe=True on CounterexampleProbe witnesses proving a "
            "claim or test-oracle discrepancy, paired with a WholeClassClosureSpec."
            + _SENTINEL_PROBE_PROTOCOL
        ),
    }
)


class CompartmentReviewContext(BaseModel):
    """Deterministic compartment-sharded review context with SHA-256 digest and import edges."""

    model_config = STRICT_FROZEN_CONFIG

    compartment_id: IdentifierStr
    digest: Sha256DigestStr
    rel_paths: Annotated[
        tuple[SafeRelPathStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=2048),
    ]
    imported_compartments: Annotated[
        tuple[IdentifierStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=256),
    ] = ()
    context_prompt: SourceCodeText


type CompartmentShardTuple = Annotated[
    tuple[CompartmentReviewContext, ...],
    Field(max_length=256),
]


@validate_call(config=CALL_CONFIG, validate_return=True)
def build_lens_system_prompt(lens: ReviewLensKind) -> NonEmptyText:
    """Return the orthogonal outside-the-envelope adversarial system prompt for lens."""
    return _LENS_SYSTEM_PROMPTS[lens]


def _priority_tier(rel_posix: str) -> int:
    parts = PurePosixPath(rel_posix).parts
    if parts and parts[0] in _PRIMARY_SOURCE_ROOTS:
        return 0
    if rel_posix in _CORE_MANIFEST_FILES:
        return 1
    if parts and parts[0] in {"test", "tests"}:
        return 2
    return 3


def _classify_source_compartment(rel_posix: str) -> str | None:
    parts = PurePosixPath(rel_posix).parts
    if not parts or parts[0] not in _PRIMARY_SOURCE_ROOTS:
        return None
    if parts[0] == "src":
        if len(parts) >= 4:
            return f"{parts[1]}/{parts[2]}"
        if len(parts) == 3:
            return parts[1]
        return "src"
    if len(parts) >= 3:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


def _discover_reviewable_relpaths(resolved_root: Path, *, include_harness: bool) -> list[str]:
    walk_budget = LoopBudget(_MAX_WALK_STEPS)
    discovered: list[str] = []
    for dirpath, dirnames, filenames in os.walk(resolved_root, topdown=True, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIPPED_SNAPSHOT_DIRS)
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            walk_budget.tick()
            full_path = current_dir.joinpath(filename)
            if full_path.is_symlink() or full_path.suffix.lower() not in _REVIEWABLE_SUFFIXES:
                continue
            rel_posix = full_path.relative_to(resolved_root).as_posix()
            if is_excluded_review_relpath(rel_posix, include_harness=include_harness):
                continue
            discovered.append(rel_posix)
    return sorted(discovered, key=lambda rel: (_priority_tier(rel), rel))


def _read_candidate_snippet(snapshot_root: Path, rel_posix: str) -> str:
    contained = ContainedPath.from_parts(snapshot_root, rel_posix)
    try:
        content = read_bounded_text(contained, max_bytes=_PER_FILE_READ_CAP_BYTES)
    except (BudgetExceededError, OSError, UnicodeDecodeError) as exc:
        return f"### `{rel_posix}`\n[Skipped unreadable or oversized file: {type(exc).__name__}]\n"
    return f"### `{rel_posix}`\n```\n{content}\n```\n"


def _assemble_context_from_paths(
    resolved_root: Path,
    header: str,
    ledger: str,
    ordered_paths: Sequence[str],
    *,
    max_files: int,
    max_total_chars: int,
) -> str:
    sections: list[str] = [header]
    char_total = len(header)
    if ledger and char_total < max_total_chars:
        clipped_ledger = ledger[: max_total_chars - char_total]
        sections.append(clipped_ledger)
        char_total += len(clipped_ledger)

    included_files = 0
    for rel_posix in ordered_paths:
        if included_files >= max_files or char_total >= max_total_chars:
            return "".join(sections)[:max_total_chars]
        snippet = _read_candidate_snippet(resolved_root, rel_posix)
        remaining = max_total_chars - char_total
        sections.append(snippet[:remaining])
        char_total += min(len(snippet), remaining)
        included_files += 1

    if included_files == 0:
        sections.append("(No reviewable UTF-8 source files discovered in snapshot.)\n")
    return "".join(sections)[:max_total_chars]


@validate_call(config=CALL_CONFIG, validate_return=True)
def collect_snapshot_review_context(
    snapshot_root: Path,
    *,
    max_files: MaxStepsInt = 64,
    max_total_chars: MaxReadBytesInt = 200_000,
    include_harness: bool = False,
) -> SourceCodeText:
    """Assemble prioritized UTF-8 source excerpts and AST ledger from snapshot_root."""
    resolved_root = snapshot_root.resolve()
    if not resolved_root.exists() or not resolved_root.is_dir():
        msg = f"Snapshot root '{resolved_root}' does not exist or is not a directory."
        raise ValueError(msg)
    ordered = _discover_reviewable_relpaths(resolved_root, include_harness=include_harness)
    ledger = build_static_attack_surface_ledger(resolved_root, include_harness=include_harness)
    return _assemble_context_from_paths(
        resolved_root,
        "# Assayer Snapshot Review Context\n",
        ledger,
        ordered,
        max_files=max_files,
        max_total_chars=max_total_chars,
    )


def _hash_single_contained_file(resolved_root: Path, rel_posix: str) -> str:
    contained = ContainedPath.from_parts(resolved_root, rel_posix)
    file_hasher = hashlib.sha256()
    chunk_budget = LoopBudget(_MAX_FILE_CHUNKS)
    with contained.resolved_path.open("rb") as handle:
        while True:
            chunk_budget.tick()
            chunk = handle.read(_IO_HASH_CHUNK_BYTES)
            if not chunk:
                break
            file_hasher.update(chunk)
    return file_hasher.hexdigest()


def _hash_compartment_files(resolved_root: Path, rel_paths: Sequence[str]) -> Sha256DigestStr:
    composite = hashlib.sha256()
    for rel_posix in sorted(rel_paths):
        file_hex = _hash_single_contained_file(resolved_root, rel_posix)
        composite.update(f"{rel_posix}:{file_hex}\n".encode())
    return f"sha256:{composite.hexdigest()}"


def _match_compartment_import(
    dotted_module: str,
    current_compartment: str,
    known_compartments: frozenset[str],
) -> str | None:
    slash_mod = dotted_module.strip(".").replace(".", "/")
    if not slash_mod:
        return None
    matches = [
        comp
        for comp in known_compartments
        if slash_mod == comp or slash_mod.startswith(f"{comp}/")
    ]
    if not matches:
        return None
    best = max(matches, key=lambda comp: (comp.count("/"), len(comp)))
    return best if best != current_compartment else None


def _collect_import_strings_from_ast(tree: ast.Module) -> list[str]:
    candidates: list[str] = []
    node_budget = LoopBudget(_MAX_AST_NODES)
    for node in ast.walk(tree):
        node_budget.tick()
        if isinstance(node, ast.Import):
            candidates.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            candidates.append(node.module)
            candidates.extend(f"{node.module}.{alias.name}" for alias in node.names)
    return candidates


def _extract_imported_compartments(
    resolved_root: Path,
    compartment_id: str,
    rel_paths: Sequence[str],
    known_compartments: frozenset[str],
) -> tuple[str, ...]:
    imported: set[str] = set()
    for rel_posix in rel_paths:
        if not rel_posix.lower().endswith(".py"):
            continue
        contained = ContainedPath.from_parts(resolved_root, rel_posix)
        try:
            src_txt = read_bounded_text(contained, max_bytes=_PER_AST_IMPORT_BYTES)
            tree = ast.parse(src_txt, filename=rel_posix)
        except (BudgetExceededError, OSError, SyntaxError, UnicodeDecodeError, ValueError):
            continue
        for dotted in _collect_import_strings_from_ast(tree):
            matched = _match_compartment_import(dotted, compartment_id, known_compartments)
            if matched is not None:
                imported.add(matched)
    return tuple(sorted(imported))


def _order_shared_context_for_compartment(
    compartment_id: str,
    shared_paths: Sequence[str],
) -> list[str]:
    leaf = compartment_id.rsplit("/", maxsplit=1)[-1].lower()
    return sorted(
        shared_paths,
        key=lambda rel: (
            _priority_tier(rel),
            0 if leaf in PurePosixPath(rel).name.lower() else 1,
            rel,
        ),
    )


@validate_call(config=CALL_CONFIG, validate_return=True)
def collect_compartment_review_contexts(
    snapshot_root: Path,
    *,
    max_files_per_compartment: MaxStepsInt = 64,
    max_chars_per_compartment: MaxReadBytesInt = 200_000,
    include_harness: bool = False,
) -> CompartmentShardTuple:
    """Shard snapshot review context deterministically by compartment with SHA-256 digests."""
    resolved_root = snapshot_root.resolve()
    if not resolved_root.exists() or not resolved_root.is_dir():
        msg = f"Snapshot root '{resolved_root}' does not exist or is not a directory."
        raise ValueError(msg)

    ordered = _discover_reviewable_relpaths(resolved_root, include_harness=include_harness)
    by_compartment: dict[str, list[str]] = {}
    shared_paths: list[str] = []
    for rel_posix in ordered:
        comp_id = _classify_source_compartment(rel_posix)
        if comp_id is not None:
            by_compartment.setdefault(comp_id, []).append(rel_posix)
        else:
            shared_paths.append(rel_posix)

    if not by_compartment and shared_paths:
        by_compartment["root"] = list(shared_paths)
        shared_paths = []

    ledger = build_static_attack_surface_ledger(resolved_root, include_harness=include_harness)
    known_set = frozenset(by_compartment)
    shards: list[CompartmentReviewContext] = []
    for comp_id in sorted(by_compartment):
        comp_files = tuple(sorted(by_compartment[comp_id]))
        digest = _hash_compartment_files(resolved_root, comp_files)
        imports = _extract_imported_compartments(resolved_root, comp_id, comp_files, known_set)
        ordered_for_shard = [
            *comp_files,
            *_order_shared_context_for_compartment(comp_id, shared_paths),
        ]
        header = (
            f"# Assayer Snapshot Review Context — Compartment `{comp_id}`\n"
            f"Owned compartment files: {', '.join(f'`{p}`' for p in comp_files)}\n"
        )
        prompt = _assemble_context_from_paths(
            resolved_root,
            header,
            ledger,
            ordered_for_shard,
            max_files=max_files_per_compartment,
            max_total_chars=max_chars_per_compartment,
        )
        shards.append(
            CompartmentReviewContext(
                compartment_id=comp_id,
                digest=digest,
                rel_paths=comp_files,
                imported_compartments=imports,
                context_prompt=prompt,
            )
        )
    return tuple(shards)


__all__ = [
    "CompartmentReviewContext",
    "CompartmentShardTuple",
    "build_lens_system_prompt",
    "build_static_attack_surface_ledger",
    "collect_compartment_review_contexts",
    "collect_snapshot_review_context",
    "is_excluded_review_relpath",
]
