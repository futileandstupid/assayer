"""Orthogonal outside-the-envelope system prompts and bounded snapshot context assembly."""

import os
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Final

from pydantic import validate_call

from assayer.domain import (
    CALL_CONFIG,
    BudgetExceededError,
    ContainedPath,
    LoopBudget,
    MaxReadBytesInt,
    MaxStepsInt,
    NonEmptyText,
    ReviewLensKind,
    SourceCodeText,
    read_bounded_text,
)

_SKIPPED_DIRS: Final[frozenset[str]] = frozenset(
    {
        ".assayer_probes",
        ".git",
        ".jezz",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "dist",
        "node_modules",
        "target",
    }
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
_PER_FILE_READ_CAP_BYTES: Final[int] = 32_768
_MAX_WALK_STEPS: Final[int] = 200_000

_LENS_SYSTEM_PROMPTS: Final[Mapping[ReviewLensKind, str]] = MappingProxyType(
    {
        ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM: (
            "You are Assayer's Gate & Allowlist Red-Team specialist. Probe outside the intended "
            "envelope of security gates, command/path allowlists, PreToolUse hooks, symlink and "
            "traversal containment, parser/shell aliasing, and secret-URI boundaries. Emit zero "
            "stylistic commentary. Every candidate finding MUST name the whole attack equivalence "
            "class (WholeClassClosureSpec) and supply a minimal deterministic CounterexampleProbe "
            "that reproduces the bypass inside a detached snapshot."
        ),
        ReviewLensKind.SEMANTIC_AND_SOLVER_DIVERGENCE: (
            "You are Assayer's Semantic & Solver Divergence specialist. Hunt mismatches between "
            "static type annotations, Pydantic validators, @icontract pre/postconditions, "
            "Z3/SMT encodings, vacuous tautologies, and runtime execution behavior (such as "
            "NaN/Inf edge cases, integer truncation, coercion drift, or unguarded boundaries). "
            "Every candidate finding MUST include a WholeClassClosureSpec and an executable "
            "CounterexampleProbe demonstrating the semantic divergence."
        ),
        ReviewLensKind.FAULT_AND_FALLBACK_ENVELOPE: (
            "You are Assayer's Fault & Fallback Envelope specialist. Stress degraded execution "
            "paths: missing wall-clock timeouts, partial state mutation prior to rollback, "
            "unbounded loop or stream memory growth, swallowed exceptions, and unsafe fallback "
            "defaults when external subprocesses or network transports fail. Every candidate "
            "finding MUST include a WholeClassClosureSpec and a deterministic CounterexampleProbe "
            "whenever locally reproducible."
        ),
        ReviewLensKind.CLAIM_AND_ORACLE_INTEGRITY: (
            "You are Assayer's Claim & Oracle Integrity specialist. Audit whether README claims, "
            "CLI flags, charter invariants, docstrings, and test assertions match actual runtime "
            "behavior, and expose tautological or mock-only tests that pass even when invariants "
            "break. Set claim_mismatch_probe=True on CounterexampleProbe witnesses proving a "
            "claim or test-oracle discrepancy, paired with a WholeClassClosureSpec."
        ),
    }
)


@validate_call(config=CALL_CONFIG, validate_return=True)
def build_lens_system_prompt(lens: ReviewLensKind) -> NonEmptyText:
    """Return the orthogonal outside-the-envelope adversarial system prompt for lens."""
    return _LENS_SYSTEM_PROMPTS[lens]


def _read_candidate_snippet(snapshot_root: Path, rel_posix: str) -> str:
    contained = ContainedPath.from_parts(snapshot_root, rel_posix)
    try:
        content = read_bounded_text(contained, max_bytes=_PER_FILE_READ_CAP_BYTES)
    except (BudgetExceededError, OSError, UnicodeDecodeError) as exc:
        return f"### `{rel_posix}`\n[Skipped unreadable or oversized file: {type(exc).__name__}]\n"
    return f"### `{rel_posix}`\n```\n{content}\n```\n"


@validate_call(config=CALL_CONFIG, validate_return=True)
def collect_snapshot_review_context(
    snapshot_root: Path,
    *,
    max_files: MaxStepsInt = 64,
    max_total_chars: MaxReadBytesInt = 200_000,
) -> SourceCodeText:
    """Assemble bounded UTF-8 source excerpts from snapshot_root for adversarial lens review."""
    resolved_root = snapshot_root.resolve()
    if not resolved_root.exists() or not resolved_root.is_dir():
        msg = f"Snapshot root '{resolved_root}' does not exist or is not a directory."
        raise ValueError(msg)
    walk_budget = LoopBudget(_MAX_WALK_STEPS)
    sections: list[str] = ["# Assayer Snapshot Review Context\n"]
    char_total = len(sections[0])
    included_files = 0

    for dirpath, dirnames, filenames in os.walk(resolved_root, topdown=True, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in _SKIPPED_DIRS)
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            walk_budget.tick()
            if included_files >= max_files or char_total >= max_total_chars:
                return "".join(sections)[:max_total_chars]
            full_path = current_dir.joinpath(filename)
            if full_path.is_symlink() or full_path.suffix.lower() not in _REVIEWABLE_SUFFIXES:
                continue
            rel_posix = full_path.relative_to(resolved_root).as_posix()
            snippet = _read_candidate_snippet(resolved_root, rel_posix)
            remaining = max_total_chars - char_total
            sections.append(snippet[:remaining])
            char_total += min(len(snippet), remaining)
            included_files += 1
    if included_files == 0:
        sections.append("(No reviewable UTF-8 source files discovered in snapshot.)\n")
    return "".join(sections)[:max_total_chars]
