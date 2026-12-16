"""Secret-scrubbed polyglot counterexample probe runner with byte caps and timeout ceilings."""

import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated, Final

from pydantic import BaseModel, Field, validate_call

from assayer.domain import (
    CALL_CONFIG,
    STRICT_FROZEN_CONFIG,
    WITNESS_STDOUT_MARKER,
    BoundedText,
    ClampedTimeoutSec,
    ContainedPath,
    CounterexampleProbe,
    ExitCodeInt,
    IdentifierStr,
    OutputByteLimit,
    ProbeExpectation,
    ProbeLanguage,
    SafeRelPathStr,
    WitnessExecutionReceipt,
    WitnessVerdict,
    clamp_probe_timeout_sec,
    classify_sentinel_exit_match,
    compute_sha256_hex,
)

_SAFE_ENV_ALLOWLIST: Final[frozenset[str]] = frozenset(
    {
        "CARGO_HOME",
        "GOPATH",
        "GOROOT",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "NODE_PATH",
        "PATH",
        "PYTHONPATH",
        "RUSTUP_HOME",
        "SYSTEMROOT",
        "TEMP",
        "TERM",
        "TMP",
        "TMPDIR",
        "VIRTUAL_ENV",
    }
)
_SENSITIVE_KEY_MARKERS: Final[tuple[str, ...]] = (
    "APIKEY",
    "API_KEY",
    "AUTH",
    "BEARER",
    "COOKIE",
    "CREDENTIAL",
    "HMAC",
    "PASSWD",
    "PASSWORD",
    "PRIVATE_KEY",
    "SECRET",
    "SESSION",
    "TOKEN",
)
_CREDENTIAL_VALUE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:ghp_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}|sk-[A-Za-z0-9_-]{16,}|"
    r"AKIA[0-9A-Z]{12,}|AIza[0-9A-Za-z_-]{20,})"
)
_STAGED_PYTHON_PROBE_REL: Final[str] = ".assayer_probes/_active_probe.py"
_ISOLATED_HOME_REL: Final[str] = ".assayer_probes/_isolated_home"
_MAX_PREVIEW_CHARS: Final[int] = 65_536
_FATAL_PYTHON_STDERR_PREFIXES: Final[tuple[str, ...]] = (
    "ImportError",
    "IndentationError",
    "ModuleNotFoundError",
    "NameError",
    "SyntaxError",
    "TabError",
)

type EnvMapping = Annotated[Mapping[IdentifierStr, BoundedText], Field(max_length=4096)]
type ScrubbedEnvDict = Annotated[dict[IdentifierStr, BoundedText], Field(max_length=4096)]
type ArgvTuple = Annotated[tuple[IdentifierStr, ...], Field(min_length=2, max_length=24)]


class RawProbeOutcome(BaseModel):
    """Low-level subprocess execution result prior to witness lattice classification."""

    model_config = STRICT_FROZEN_CONFIG

    exit_code: ExitCodeInt | None = None
    stdout_bytes: Annotated[bytes, Field(max_length=2_097_152)] = b""
    stderr_bytes: Annotated[bytes, Field(max_length=2_097_152)] = b""
    timed_out: bool = False
    runtime_missing: bool = False


type ProbeExecutorFn = Callable[
    [Path, CounterexampleProbe, Mapping[IdentifierStr, BoundedText], ClampedTimeoutSec],
    RawProbeOutcome,
]


def _is_scrubbed_env_pair_safe(key: str, val: str) -> bool:
    upper_key = key.upper()
    if upper_key not in _SAFE_ENV_ALLOWLIST:
        return False
    if any(marker in upper_key for marker in _SENSITIVE_KEY_MARKERS):
        return False
    return not bool(_CREDENTIAL_VALUE_RE.search(val))


@validate_call(config=CALL_CONFIG, validate_return=True)
def scrub_probe_environment(
    ambient_env: EnvMapping | None = None,
    *,
    snapshot_root: Path | None = None,
) -> ScrubbedEnvDict:
    """Build a credential-scrubbed subprocess environment dictionary for untrusted probes."""
    source_env: Mapping[str, str] = os.environ if ambient_env is None else ambient_env
    scrubbed: dict[str, str] = {}
    for key, val in source_env.items():
        if (
            key
            and len(key) <= 256
            and len(val) <= _MAX_PREVIEW_CHARS
            and _is_scrubbed_env_pair_safe(key, val)
        ):
            scrubbed[key] = val
    scrubbed["CI"] = "true"
    scrubbed["GIT_TERMINAL_PROMPT"] = "0"
    scrubbed["NO_COLOR"] = "1"
    scrubbed["PYTHONDONTWRITEBYTECODE"] = "1"
    scrubbed["PYTHONUNBUFFERED"] = "1"
    if snapshot_root is not None:
        resolved_snap = snapshot_root.resolve()
        isolated_home = ContainedPath.from_parts(
            resolved_snap,
            _ISOLATED_HOME_REL,
        ).resolved_path
        isolated_home.mkdir(parents=True, exist_ok=True)
        scrubbed["HOME"] = str(isolated_home)
        scrubbed["XDG_CONFIG_HOME"] = str(isolated_home)
        snapshot_src = str(ContainedPath.from_parts(resolved_snap, "src").resolved_path)
        existing_py_path = scrubbed.get("PYTHONPATH", "").strip()
        scrubbed["PYTHONPATH"] = (
            f"{snapshot_src}{os.pathsep}{existing_py_path}" if existing_py_path else snapshot_src
        )
    return scrubbed


def _select_python_binary(python_executable: Path | None) -> str:
    if (
        python_executable is not None
        and python_executable.is_file()
        and os.access(python_executable, os.X_OK)
    ):
        return str(python_executable)
    return sys.executable


@validate_call(config=CALL_CONFIG, validate_return=True)
def resolve_target_venv_python(target_root: Path) -> Path:
    """Resolve read-only <target_root>/.venv/bin/python when executable, else sys.executable."""
    resolved_target = target_root.resolve()
    venv_dir = resolved_target.joinpath(".venv")
    if venv_dir.is_symlink() or not venv_dir.is_dir():
        return Path(sys.executable)
    for bin_subpath in (("bin", "python"), ("Scripts", "python.exe")):
        bin_dir = venv_dir.joinpath(bin_subpath[0])
        if bin_dir.is_symlink() or not bin_dir.is_dir():
            continue
        candidate = bin_dir.joinpath(bin_subpath[1])
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return Path(sys.executable)


@validate_call(config=CALL_CONFIG, validate_return=True)
def build_polyglot_probe_argv(
    probe: CounterexampleProbe,
    *,
    rel_posix: SafeRelPathStr,
    python_executable: Path | None = None,
) -> ArgvTuple:
    """Return static '--'-guarded command vector for Python, TypeScript, Rust, or Go probes."""
    if probe.language == ProbeLanguage.PYTHON:
        py_bin = _select_python_binary(python_executable)
        return (py_bin, "-B", _STAGED_PYTHON_PROBE_REL, "--", *probe.extra_args)
    if probe.language == ProbeLanguage.TYPESCRIPT:
        return ("node", "--test", "--", rel_posix, *probe.extra_args)
    if probe.language == ProbeLanguage.RUST:
        return ("cargo", "test", "--quiet", "--", *probe.extra_args)
    return ("go", "test", "--", f"./{rel_posix}", *probe.extra_args)


def _coerce_timeout_bytes(payload: bytes | str | None, ceiling: int) -> bytes:
    if payload is None:
        return b""
    raw = payload.encode("utf-8", errors="replace") if isinstance(payload, str) else payload
    return raw[: ceiling + 1]


def _prepare_python_probe_env(
    scrubbed_env: Mapping[str, str],
    python_executable: Path | None,
) -> tuple[dict[str, str], str]:
    env_copy = dict(scrubbed_env)
    if (
        python_executable is None
        or python_executable == Path(sys.executable)
        or not python_executable.is_file()
        or not os.access(python_executable, os.X_OK)
        or python_executable.name not in {"python", "python3"}
    ):
        return env_copy, ""
    bin_dir = str(python_executable.parent)
    prior_path = env_copy.get("PATH", "").strip()
    env_copy["PATH"] = f"{bin_dir}{os.pathsep}{prior_path}" if prior_path else bin_dir
    env_copy["VIRTUAL_ENV"] = str(python_executable.parent.parent)
    return env_copy, python_executable.name


def _run_python_probe_subprocess(
    resolved_root: Path,
    probe: CounterexampleProbe,
    scrubbed_env: Mapping[str, str],
    timeout_sec: int,
    python_executable: Path | None,
) -> subprocess.CompletedProcess[bytes]:
    env_copy, exe_name = _prepare_python_probe_env(scrubbed_env, python_executable)
    if exe_name == "python":
        return subprocess.run(
            ("python", "-B", _STAGED_PYTHON_PROBE_REL, "--", *probe.extra_args),
            cwd=resolved_root,
            env=env_copy,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
    if exe_name == "python3":
        return subprocess.run(
            ("python3", "-B", _STAGED_PYTHON_PROBE_REL, "--", *probe.extra_args),
            cwd=resolved_root,
            env=env_copy,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
    return subprocess.run(
        (sys.executable, "-B", _STAGED_PYTHON_PROBE_REL, "--", *probe.extra_args),
        cwd=resolved_root,
        env=env_copy,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )


def _run_static_polyglot_subprocess(
    resolved_root: Path,
    probe: CounterexampleProbe,
    rel_posix: str,
    scrubbed_env: Mapping[str, str],
    timeout_sec: int,
    python_executable: Path | None,
) -> subprocess.CompletedProcess[bytes]:
    if probe.language == ProbeLanguage.PYTHON:
        return _run_python_probe_subprocess(
            resolved_root,
            probe,
            scrubbed_env,
            timeout_sec,
            python_executable,
        )
    env_copy = dict(scrubbed_env)
    if probe.language == ProbeLanguage.TYPESCRIPT:
        return subprocess.run(
            ("node", "--test", "--", rel_posix, *probe.extra_args),
            cwd=resolved_root,
            env=env_copy,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
    if probe.language == ProbeLanguage.RUST:
        return subprocess.run(
            ("cargo", "test", "--quiet", "--", *probe.extra_args),
            cwd=resolved_root,
            env=env_copy,
            capture_output=True,
            timeout=timeout_sec,
            check=False,
        )
    return subprocess.run(
        ("go", "test", "--", f"./{rel_posix}", *probe.extra_args),
        cwd=resolved_root,
        env=env_copy,
        capture_output=True,
        timeout=timeout_sec,
        check=False,
    )


def _execute_default_subprocess(
    resolved_root: Path,
    probe: CounterexampleProbe,
    rel_posix: str,
    scrubbed_env: Mapping[str, str],
    timeout_sec: int,
    python_executable: Path | None,
) -> RawProbeOutcome:
    cap = probe.max_output_bytes
    try:
        completed = _run_static_polyglot_subprocess(
            resolved_root,
            probe,
            rel_posix,
            scrubbed_env,
            timeout_sec,
            python_executable,
        )
    except subprocess.TimeoutExpired as exc:
        return RawProbeOutcome(
            exit_code=None,
            stdout_bytes=_coerce_timeout_bytes(exc.stdout, cap),
            stderr_bytes=_coerce_timeout_bytes(exc.stderr, cap),
            timed_out=True,
        )
    except FileNotFoundError as exc:
        missing_note = f"Runtime executable missing: {exc}".encode("utf-8", errors="replace")
        return RawProbeOutcome(
            exit_code=None,
            stderr_bytes=missing_note[: cap + 1],
            runtime_missing=True,
        )
    return RawProbeOutcome(
        exit_code=completed.returncode,
        stdout_bytes=completed.stdout[: cap + 1],
        stderr_bytes=completed.stderr[: cap + 1],
    )


def _truncate_utf8_preview(raw_bytes: bytes, byte_limit: OutputByteLimit) -> tuple[str, bool]:
    effective_cap = min(byte_limit, _MAX_PREVIEW_CHARS)
    truncated = len(raw_bytes) > effective_cap
    clipped = raw_bytes[:effective_cap]
    decoded = clipped.decode("utf-8", errors="replace")
    if len(decoded) > _MAX_PREVIEW_CHARS:
        return decoded[:_MAX_PREVIEW_CHARS], True
    return decoded, truncated


def _has_sentinel_stdout_marker(stdout_str: str) -> bool:
    return any(line.strip() == WITNESS_STDOUT_MARKER for line in stdout_str.splitlines())


def _has_python_probe_crash(
    probe: CounterexampleProbe,
    stderr_str: str,
    has_sentinel_marker: bool,
) -> bool:
    if probe.language != ProbeLanguage.PYTHON:
        return False
    lines = [line.strip() for line in stderr_str.splitlines() if line.strip()]
    if not lines:
        return False
    if any(line.startswith(_FATAL_PYTHON_STDERR_PREFIXES) for line in lines):
        return True
    return ("Traceback (most recent call last):" in stderr_str) and (not has_sentinel_marker)


def _matches_probe_expectation(
    probe: CounterexampleProbe,
    outcome: RawProbeOutcome,
    stdout_str: str,
    stderr_str: str,
) -> bool:
    if probe.expectation == ProbeExpectation.EXPECT_TIMEOUT:
        return outcome.timed_out
    has_marker = _has_sentinel_stdout_marker(stdout_str)
    has_crash = _has_python_probe_crash(probe, stderr_str, has_marker)
    if probe.expectation == ProbeExpectation.EXPECT_WITNESS_SENTINEL:
        code = outcome.exit_code if outcome.exit_code is not None else -1
        return classify_sentinel_exit_match(code, outcome.timed_out, has_marker, has_crash)
    if outcome.timed_out or has_crash or outcome.exit_code is None:
        return False
    if probe.expectation == ProbeExpectation.EXPECT_EXIT_ZERO:
        return outcome.exit_code == 0
    return outcome.exit_code != 0


def _classify_probe_verdict(
    probe: CounterexampleProbe,
    outcome: RawProbeOutcome,
    stdout_str: str,
    stderr_str: str,
) -> WitnessVerdict:
    if outcome.runtime_missing:
        return WitnessVerdict.UNVERIFIED_HYPOTHESIS
    if not _matches_probe_expectation(probe, outcome, stdout_str, stderr_str):
        return WitnessVerdict.FALSIFIED_FALSE_POSITIVE
    return (
        WitnessVerdict.VERIFIED_CLAIM_MISMATCH
        if probe.claim_mismatch_probe
        else WitnessVerdict.VERIFIED_COUNTEREXAMPLE
    )


def _stage_probe_files(resolved_root: Path, probe: CounterexampleProbe) -> ContainedPath:
    target = ContainedPath.from_parts(resolved_root, probe.probe_rel_path)
    target.resolved_path.parent.mkdir(parents=True, exist_ok=True)
    target.resolved_path.write_text(probe.probe_source, encoding="utf-8")
    if probe.language == ProbeLanguage.PYTHON:
        staged = ContainedPath.from_parts(resolved_root, _STAGED_PYTHON_PROBE_REL)
        if staged.resolved_path != target.resolved_path:
            staged.resolved_path.parent.mkdir(parents=True, exist_ok=True)
            staged.resolved_path.write_text(probe.probe_source, encoding="utf-8")
    return target


@validate_call(config=CALL_CONFIG, validate_return=True)
def execute_counterexample_probe(
    snapshot_root: Path,
    probe: CounterexampleProbe,
    *,
    target_venv_python: Path | None = None,
    ambient_env: EnvMapping | None = None,
    executor: ProbeExecutorFn | None = None,
) -> WitnessExecutionReceipt:
    """Materialize probe inside snapshot_root, execute with scrubbed env, and seal receipt."""
    resolved_root = snapshot_root.resolve()
    if not resolved_root.exists() or not resolved_root.is_dir():
        msg = f"Snapshot root '{resolved_root}' does not exist or is not a directory."
        raise ValueError(msg)
    contained_target = _stage_probe_files(resolved_root, probe)
    scrubbed_env = scrub_probe_environment(ambient_env, snapshot_root=resolved_root)
    timeout_sec = clamp_probe_timeout_sec(probe.timeout_sec)
    effective_py = (
        target_venv_python
        if target_venv_python is not None
        else resolve_target_venv_python(resolved_root)
    )

    started_ns = time.monotonic_ns()
    outcome = (
        executor(resolved_root, probe, scrubbed_env, timeout_sec)
        if executor is not None
        else _execute_default_subprocess(
            resolved_root,
            probe,
            contained_target.relative_posix,
            scrubbed_env,
            timeout_sec,
            effective_py,
        )
    )
    elapsed_ms = min(600_000, max(0, (time.monotonic_ns() - started_ns) // 1_000_000))
    stdout_str, out_trunc = _truncate_utf8_preview(outcome.stdout_bytes, probe.max_output_bytes)
    stderr_str, err_trunc = _truncate_utf8_preview(outcome.stderr_bytes, probe.max_output_bytes)
    verdict = _classify_probe_verdict(probe, outcome, stdout_str, stderr_str)
    digest = compute_sha256_hex(
        f"{probe.probe_id}|{probe.language}|{verdict}|{outcome.exit_code}|"
        f"{outcome.timed_out}|{stdout_str[:512]}|{stderr_str[:512]}"
    )
    return WitnessExecutionReceipt(
        probe_id=probe.probe_id,
        verdict=verdict,
        language=probe.language,
        exit_code=outcome.exit_code,
        timed_out=outcome.timed_out,
        duration_ms=elapsed_ms,
        stdout_preview=stdout_str,
        stderr_preview=stderr_str,
        output_truncated=out_trunc or err_trunc,
        environment_scrubbed=True,
        receipt_digest=digest,
    )
