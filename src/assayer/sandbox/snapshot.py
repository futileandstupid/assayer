"""Detached TemporaryDirectory snapshot materialization and SHA-256 immutability verification."""

import hashlib
import os
import shutil
import stat
import tempfile
from pathlib import Path
from types import TracebackType
from typing import Annotated, Final, Self

from pydantic import BaseModel, validate_call

from assayer.domain import (
    CALL_CONFIG,
    STRICT_FROZEN_CONFIG,
    ContainedPath,
    InstanceGuard,
    LoopBudget,
    ProbeCount,
    Sha256DigestStr,
    compute_sha256_hex,
)

_IO_CHUNK_BYTES: Final[int] = 65_536
_MAX_TREE_ENTRIES: Final[int] = 200_000
_MAX_FILE_CHUNKS: Final[int] = 16_384
_GIT_DIR_NAME: Final[str] = ".git"
_SNAPSHOT_EXCLUDED_DIRS: Final[frozenset[str]] = frozenset({_GIT_DIR_NAME, ".venv"})
_GIT_STATE_FILES: Final[tuple[str, ...]] = ("HEAD", "index")

type _TempDirGuard = Annotated[
    tempfile.TemporaryDirectory[str],
    InstanceGuard(tempfile.TemporaryDirectory),
]


class TargetImmutabilityError(RuntimeError):
    """Raised when a reviewed target repository working tree or Git index mutates."""


class TargetTreeDigest(BaseModel):
    """Composite SHA-256 attestation covering tracked files, untracked files, and Git index."""

    model_config = STRICT_FROZEN_CONFIG

    working_tree_digest: Sha256DigestStr
    git_index_digest: Sha256DigestStr
    composite_digest: Sha256DigestStr
    entry_count: ProbeCount


def _hash_regular_file(file_path: Path) -> str:
    hasher = hashlib.sha256()
    chunk_budget = LoopBudget(_MAX_FILE_CHUNKS)
    with file_path.open("rb") as handle:
        while True:
            chunk_budget.tick()
            chunk = handle.read(_IO_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _copy_regular_file_bounded(src_file: Path, dst_file: Path) -> None:
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    chunk_budget = LoopBudget(_MAX_FILE_CHUNKS)
    with src_file.open("rb") as reader, dst_file.open("wb") as writer:
        while True:
            chunk_budget.tick()
            chunk = reader.read(_IO_CHUNK_BYTES)
            if not chunk:
                break
            writer.write(chunk)
    shutil.copymode(src_file, dst_file, follow_symlinks=False)


def _hash_git_index_and_head(resolved_root: Path) -> Sha256DigestStr:
    git_dir = resolved_root.joinpath(_GIT_DIR_NAME)
    hasher = hashlib.sha256()
    if not git_dir.exists() or git_dir.is_symlink() or not git_dir.is_dir():
        hasher.update(b"NO_GIT_DIR")
        return f"sha256:{hasher.hexdigest()}"
    for name in _GIT_STATE_FILES:
        candidate = ContainedPath.from_parts(git_dir, name).resolved_path
        if candidate.exists() and not candidate.is_symlink() and candidate.is_file():
            file_hex = _hash_regular_file(candidate)
            hasher.update(f"{name}:FILE:{file_hex}\n".encode())
            continue
        hasher.update(f"{name}:ABSENT\n".encode())
    return f"sha256:{hasher.hexdigest()}"


def _encode_single_entry(entry_path: Path, rel_posix: str) -> bytes:
    meta = entry_path.lstat()
    mode_bits = stat.S_IMODE(meta.st_mode)
    if stat.S_ISLNK(meta.st_mode):
        link_target = os.readlink(entry_path)
        return f"L:{rel_posix}:{link_target}\n".encode()
    if stat.S_ISREG(meta.st_mode):
        content_hex = _hash_regular_file(entry_path)
        return f"F:{rel_posix}:{mode_bits:04o}:{content_hex}\n".encode()
    return b""


def _walk_working_tree_digest(resolved_root: Path) -> tuple[Sha256DigestStr, int]:
    hasher = hashlib.sha256()
    entry_budget = LoopBudget(_MAX_TREE_ENTRIES)
    total_entries = 0
    for dirpath, dirnames, filenames in os.walk(resolved_root, topdown=True, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name != _GIT_DIR_NAME)
        current_dir = Path(dirpath)
        for dirname in dirnames:
            entry_budget.tick()
            rel_dir = current_dir.joinpath(dirname).relative_to(resolved_root).as_posix()
            hasher.update(f"D:{rel_dir}\n".encode())
            total_entries += 1
        for filename in sorted(filenames):
            entry_budget.tick()
            full_path = current_dir.joinpath(filename)
            rel_file = full_path.relative_to(resolved_root).as_posix()
            hasher.update(_encode_single_entry(full_path, rel_file))
            total_entries += 1
    return f"sha256:{hasher.hexdigest()}", total_entries


@validate_call(config=CALL_CONFIG, validate_return=True)
def compute_target_tree_digest(target_root: Path) -> TargetTreeDigest:
    """Compute composite SHA-256 digest over target_root working tree, untracked files, and Git."""
    resolved_root = target_root.resolve()
    if not resolved_root.exists() or not resolved_root.is_dir():
        msg = f"Target root '{resolved_root}' does not exist or is not a directory."
        raise ValueError(msg)
    working_digest, entry_count = _walk_working_tree_digest(resolved_root)
    git_digest = _hash_git_index_and_head(resolved_root)
    composite = compute_sha256_hex(
        f"working={working_digest}|git={git_digest}|entries={entry_count}"
    )
    return TargetTreeDigest(
        working_tree_digest=working_digest,
        git_index_digest=git_digest,
        composite_digest=composite,
        entry_count=entry_count,
    )


def _replicate_entry_into_snapshot(
    resolved_source: Path,
    snapshot_root: Path,
    src_entry: Path,
    rel_posix: str,
) -> None:
    meta = src_entry.lstat()
    dst_contained = ContainedPath.from_parts(snapshot_root, rel_posix)
    if stat.S_ISLNK(meta.st_mode):
        raw_link = os.readlink(src_entry)
        resolved_target = src_entry.resolve()
        if resolved_target.is_relative_to(resolved_source):
            dst_contained.resolved_path.parent.mkdir(parents=True, exist_ok=True)
            dst_contained.resolved_path.symlink_to(raw_link)
        return
    if stat.S_ISREG(meta.st_mode):
        _copy_regular_file_bounded(src_entry, dst_contained.resolved_path)


def _copy_working_tree_to_snapshot(resolved_source: Path, snapshot_root: Path) -> None:
    copy_budget = LoopBudget(_MAX_TREE_ENTRIES)
    for dirpath, dirnames, filenames in os.walk(resolved_source, topdown=True, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in _SNAPSHOT_EXCLUDED_DIRS)
        current_dir = Path(dirpath)
        for dirname in dirnames:
            copy_budget.tick()
            rel_dir = current_dir.joinpath(dirname).relative_to(resolved_source).as_posix()
            ContainedPath.from_parts(snapshot_root, rel_dir).resolved_path.mkdir(
                parents=True,
                exist_ok=True,
            )
        for filename in sorted(filenames):
            copy_budget.tick()
            src_file = current_dir.joinpath(filename)
            rel_file = src_file.relative_to(resolved_source).as_posix()
            _replicate_entry_into_snapshot(resolved_source, snapshot_root, src_file, rel_file)


class EphemeralSnapshot:
    """Lifecycle-managed TemporaryDirectory clone isolating probe execution from target_root."""

    @validate_call(config=CALL_CONFIG, validate_return=True)
    def __init__(
        self,
        temp_dir: _TempDirGuard,
        snapshot_root: Path,
        baseline_digest: Sha256DigestStr,
    ) -> None:
        self._state: tuple[tempfile.TemporaryDirectory[str], Path, Sha256DigestStr] = (
            temp_dir,
            snapshot_root,
            baseline_digest,
        )

    @property
    def snapshot_root(self) -> Path:
        """Return canonicalized path of the isolated ephemeral snapshot root."""
        return self._state[1]

    @property
    def baseline_digest(self) -> Sha256DigestStr:
        """Return composite SHA-256 digest captured from target_root prior to probe execution."""
        return self._state[2]

    @validate_call(config=CALL_CONFIG, validate_return=True)
    def close(self) -> None:
        """Delete the ephemeral TemporaryDirectory snapshot."""
        self._state[0].cleanup()

    def __enter__(self) -> Self:
        _ = self._state
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        _ = (exc_type, exc_val, exc_tb)
        self._state[0].cleanup()


@validate_call(config=CALL_CONFIG, validate_return=True)
def materialize_ephemeral_snapshot(
    target_root: Path,
) -> Annotated[EphemeralSnapshot, InstanceGuard(EphemeralSnapshot)]:
    """Capture target_root SHA-256 digest and replicate working tree into a TemporaryDirectory."""
    resolved_source = target_root.resolve()
    baseline = compute_target_tree_digest(resolved_source)
    temp_dir = tempfile.TemporaryDirectory(prefix="assayer-snapshot-")
    try:
        snap_root = Path(temp_dir.name).resolve()
        _copy_working_tree_to_snapshot(resolved_source, snap_root)
    except Exception:
        temp_dir.cleanup()
        raise
    return EphemeralSnapshot(temp_dir, snap_root, baseline.composite_digest)


@validate_call(config=CALL_CONFIG, validate_return=True)
def verify_target_immutability(
    target_root: Path,
    expected_digest: Sha256DigestStr,
) -> Sha256DigestStr:
    """Recompute target_root composite digest and raise TargetImmutabilityError on drift."""
    observed = compute_target_tree_digest(target_root).composite_digest
    if observed != expected_digest:
        msg = (
            f"Target repository immutability check failed: expected '{expected_digest}', "
            f"observed '{observed}'."
        )
        raise TargetImmutabilityError(msg)
    return observed
