"""Property-based and polyglot probe isolation suite for Permit 2 (assayer.sandbox)."""

import os
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from assayer.domain import (
    CounterexampleProbe,
    ProbeExpectation,
    ProbeLanguage,
    WitnessVerdict,
)
from assayer.sandbox import (
    RawProbeOutcome,
    TargetImmutabilityError,
    build_polyglot_probe_argv,
    compute_target_tree_digest,
    execute_counterexample_probe,
    materialize_ephemeral_snapshot,
    scrub_probe_environment,
    verify_target_immutability,
)


@settings(max_examples=20)
@given(
    tracked_content=st.text(
        alphabet=st.characters(min_codepoint=32, max_codepoint=126),
        min_size=1,
        max_size=128,
    ),
    untracked_content=st.text(
        alphabet=st.characters(min_codepoint=32, max_codepoint=126),
        min_size=1,
        max_size=128,
    ),
    git_index_payload=st.binary(min_size=4, max_size=64),
)
def test_property_ephemeral_snapshot_preserves_target_digest(
    tracked_content: str,
    untracked_content: str,
    git_index_payload: bytes,
) -> None:
    """INV-004: Mutating or failing probes in snapshot leave target tree & Git index identical."""
    with tempfile.TemporaryDirectory(prefix="assayer-test-repo-") as raw_dir:
        repo_root = Path(raw_dir)
        src_file = repo_root / "src" / "demo.py"
        src_file.parent.mkdir(parents=True, exist_ok=True)
        src_file.write_text(tracked_content, encoding="utf-8")

        untracked_file = repo_root / "notes_untracked.txt"
        untracked_file.write_text(untracked_content, encoding="utf-8")

        git_dir = repo_root / ".git"
        git_dir.mkdir(parents=True, exist_ok=True)
        (git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (git_dir / "index").write_bytes(git_index_payload)

        pre_digest = compute_target_tree_digest(repo_root)
        mutating_probe = CounterexampleProbe(
            probe_id="prb-mutate-and-fail",
            language=ProbeLanguage.PYTHON,
            probe_rel_path=".assayer_probes/destructive.py",
            probe_source=(
                "from pathlib import Path\n"
                "Path('src/demo.py').write_text('CORRUPTED', encoding='utf-8')\n"
                "Path('notes_untracked.txt').unlink()\n"
                "Path('injected.txt').write_text('ROGUE', encoding='utf-8')\n"
                "raise SystemExit(1)\n"
            ),
            expectation=ProbeExpectation.EXPECT_NONZERO_EXIT,
        )

        with materialize_ephemeral_snapshot(repo_root) as snapshot:
            assert snapshot.baseline_digest == pre_digest.composite_digest
            receipt = execute_counterexample_probe(snapshot.snapshot_root, mutating_probe)
            assert receipt.verdict == WitnessVerdict.VERIFIED_COUNTEREXAMPLE

        post_hex = verify_target_tree_unchanged(repo_root, pre_digest.composite_digest)
        assert post_hex == pre_digest.composite_digest
        assert src_file.read_text(encoding="utf-8") == tracked_content
        assert untracked_file.read_text(encoding="utf-8") == untracked_content
        assert (git_dir / "index").read_bytes() == git_index_payload
        assert not (repo_root / "injected.txt").exists()


def verify_target_tree_unchanged(repo_root: Path, expected: str) -> str:
    """Delegate target immutability check to verify_target_immutability."""
    return verify_target_immutability(repo_root, expected)


def test_target_immutability_verifier_detects_working_tree_or_git_index_drift(
    tmp_path: Path,
) -> None:
    """INV-004: verify_target_immutability fails closed on any file or .git/index mutation."""
    tracked = tmp_path / "app.py"
    tracked.write_text("x = 1\n", encoding="utf-8")
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    git_index = git_dir / "index"
    git_index.write_bytes(b"DIRC\x00\x00\x00\x02")

    baseline = compute_target_tree_digest(tmp_path).composite_digest
    git_index.write_bytes(b"DIRC\x00\x00\x00\x03")
    with pytest.raises(TargetImmutabilityError):
        verify_target_immutability(tmp_path, baseline)


def test_probe_runner_scrubs_secrets_and_enforces_timeouts(tmp_path: Path) -> None:
    """INV-005: Secret env scrubbing, byte caps, timeouts, and polyglot exit classification."""
    ambient = {
        "PATH": os.environ.get("PATH", str(Path(sys.executable).parent)),
        "GITHUB_TOKEN": "ambient_gh_credential",
        "OPENAI_API_KEY": "ambient_oai_credential",
        "ANTHROPIC_API_KEY": "ambient_ant_credential",
        "AWS_SECRET_ACCESS_KEY": "ambient_aws_credential",
        "CUSTOM_AUTH_CREDENTIAL": "ambient_auth_credential",
        "LANG": "C.UTF-8",
    }
    scrubbed = scrub_probe_environment(ambient, snapshot_root=tmp_path)
    assert "GITHUB_TOKEN" not in scrubbed
    assert "OPENAI_API_KEY" not in scrubbed
    assert "ANTHROPIC_API_KEY" not in scrubbed
    assert "AWS_SECRET_ACCESS_KEY" not in scrubbed
    assert "CUSTOM_AUTH_CREDENTIAL" not in scrubbed
    assert scrubbed["NO_COLOR"] == "1"

    env_probe = CounterexampleProbe(
        probe_id="prb-env-check",
        language=ProbeLanguage.PYTHON,
        probe_rel_path=".assayer_probes/check_env.py",
        probe_source=(
            "import os, sys\n"
            "leaked = [k for k in os.environ if 'TOKEN' in k or 'KEY' in k or 'SECRET' in k]\n"
            "sys.stdout.write('X' * 4096)\n"
            "sys.exit(0 if not leaked else 2)\n"
        ),
        expectation=ProbeExpectation.EXPECT_EXIT_ZERO,
        max_output_bytes=512,
    )
    env_receipt = execute_counterexample_probe(
        tmp_path,
        env_probe,
        ambient_env=ambient,
    )
    assert env_receipt.verdict == WitnessVerdict.VERIFIED_COUNTEREXAMPLE
    assert env_receipt.environment_scrubbed is True
    assert env_receipt.output_truncated is True
    assert len(env_receipt.stdout_preview.encode("utf-8")) <= 512

    timeout_probe = CounterexampleProbe(
        probe_id="prb-timeout",
        language=ProbeLanguage.PYTHON,
        probe_rel_path=".assayer_probes/hang.py",
        probe_source="import time\ntime.sleep(5)\n",
        expectation=ProbeExpectation.EXPECT_TIMEOUT,
        timeout_sec=1,
    )
    timeout_receipt = execute_counterexample_probe(tmp_path, timeout_probe)
    assert timeout_receipt.timed_out is True
    assert timeout_receipt.verdict == WitnessVerdict.VERIFIED_COUNTEREXAMPLE

    for lang, sim_code, expected in (
        (ProbeLanguage.TYPESCRIPT, 0, WitnessVerdict.VERIFIED_CLAIM_MISMATCH),
        (ProbeLanguage.RUST, 1, WitnessVerdict.FALSIFIED_FALSE_POSITIVE),
        (ProbeLanguage.GO, 0, WitnessVerdict.VERIFIED_COUNTEREXAMPLE),
    ):
        poly_probe = CounterexampleProbe(
            probe_id=f"prb-{lang.value}",
            language=lang,
            probe_rel_path=f".assayer_probes/probe_{lang.value}.txt",
            probe_source="witness_payload\n",
            extra_args=("--witness",),
            expectation=ProbeExpectation.EXPECT_EXIT_ZERO,
            claim_mismatch_probe=(lang == ProbeLanguage.TYPESCRIPT),
        )
        argv = build_polyglot_probe_argv(poly_probe, rel_posix=poly_probe.probe_rel_path)
        assert "--" in argv

        def _fake_exec(
            root: Path,
            probe_obj: CounterexampleProbe,
            env_map: Mapping[str, str],
            timeout_val: int,
            code: int = sim_code,
        ) -> RawProbeOutcome:
            assert root == tmp_path.resolve()
            assert "GITHUB_TOKEN" not in env_map
            assert timeout_val >= 1
            assert (root / probe_obj.probe_rel_path).exists()
            return RawProbeOutcome(exit_code=code, stdout_bytes=b"ok\n")

        poly_receipt = execute_counterexample_probe(
            tmp_path,
            poly_probe,
            ambient_env=ambient,
            executor=_fake_exec,
        )
        assert poly_receipt.verdict == expected

    missing_runtime_probe = CounterexampleProbe(
        probe_id="prb-missing-bin",
        language=ProbeLanguage.RUST,
        probe_rel_path=".assayer_probes/no_bin.rs",
        probe_source="fn main() {}\n",
    )
    missing_receipt = execute_counterexample_probe(
        tmp_path,
        missing_runtime_probe,
        executor=lambda _root, _probe, _env, _t: RawProbeOutcome(runtime_missing=True),
    )
    assert missing_receipt.verdict == WitnessVerdict.UNVERIFIED_HYPOTHESIS


def _build_venv_fixture_repo(base_dir: Path) -> Path:
    repo_root = base_dir / "target_repo"
    pkg_init = repo_root / "src" / "demo_target_pkg" / "__init__.py"
    pkg_init.parent.mkdir(parents=True, exist_ok=True)
    pkg_init.write_text("GATE_MAGIC = 777\n", encoding="utf-8")

    real_py = Path(sys.executable).resolve()
    venv_dir = repo_root / ".venv"
    venv_bin = venv_dir / "bin"
    venv_bin.mkdir(parents=True, exist_ok=True)
    (venv_bin / "python").symlink_to(real_py)
    (venv_dir / "pyvenv.cfg").write_text(
        f"home = {real_py.parent}\ninclude-system-site-packages = false\n",
        encoding="utf-8",
    )
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site_pkgs = venv_dir / "lib" / py_ver / "site-packages"
    site_pkgs.mkdir(parents=True, exist_ok=True)
    (site_pkgs / "venv_only_dep.py").write_text("VENV_DEP_FLAG = 999\n", encoding="utf-8")
    return repo_root


def test_target_venv_pythonpath_and_sentinel_witness_rejects_script_crashes(
    tmp_path: Path,
) -> None:
    """INV-DET-002: Read-only target .venv, src PYTHONPATH, sentinel 42, and crash rejection."""
    import assayer.sandbox as sandbox_mod

    resolve_venv_fn = sandbox_mod.resolve_target_venv_python
    sentinel_expect = ProbeExpectation.EXPECT_WITNESS_SENTINEL
    repo_root = _build_venv_fixture_repo(tmp_path)

    resolved_py = resolve_venv_fn(repo_root)
    assert resolved_py == repo_root.resolve() / ".venv" / "bin" / "python"
    empty_dir = tmp_path / "no_venv_repo"
    empty_dir.mkdir()
    assert resolve_venv_fn(empty_dir) == Path(sys.executable)

    with materialize_ephemeral_snapshot(repo_root) as snapshot:
        assert not (snapshot.snapshot_root / ".venv").exists()
        scrubbed = scrub_probe_environment(snapshot_root=snapshot.snapshot_root)
        expected_src = str(snapshot.snapshot_root / "src")
        assert scrubbed["PYTHONPATH"].split(os.pathsep)[0] == expected_src

        valid_sentinel_probe = CounterexampleProbe(
            probe_id="prb-sentinel-ok",
            language=ProbeLanguage.PYTHON,
            probe_rel_path=".assayer_probes/repro_sentinel.py",
            probe_source=(
                "import demo_target_pkg\n"
                "import venv_only_dep\n"
                "if demo_target_pkg.GATE_MAGIC == 777 and venv_only_dep.VENV_DEP_FLAG == 999:\n"
                "    print('ASSAYER_WITNESS_VERIFIED')\n"
                "    raise SystemExit(42)\n"
                "raise SystemExit(0)\n"
            ),
        )
        assert valid_sentinel_probe.expectation == sentinel_expect
        ok_receipt = execute_counterexample_probe(
            snapshot.snapshot_root,
            valid_sentinel_probe,
            target_venv_python=resolved_py,
        )
        assert ok_receipt.verdict == WitnessVerdict.VERIFIED_COUNTEREXAMPLE
        assert ok_receipt.exit_code == 42

        for idx, bad_source in enumerate(
            (
                "raise SystemExit(42)\n",
                "print('ASSAYER_WITNESS_VERIFIED')\nraise SystemExit(0)\n",
                "print('ASSAYER_WITNESS_VERIFIED')\nraise SystemExit(1)\n",
                "import nonexistent_assayer_dependency_xyz\n",
                "from demo_target_pkg import MISSING_ATTR_XYZ\n",
                "def broken_syntax(:\n    pass\n",
                "_ = undefined_variable_xyz + 1\n",
                "_ = 1 / 0\n",
            )
        ):
            sentinel_bad = CounterexampleProbe(
                probe_id=f"prb-sentinel-bad-{idx}",
                language=ProbeLanguage.PYTHON,
                probe_rel_path=f".assayer_probes/bad_{idx}.py",
                probe_source=bad_source,
            )
            bad_receipt = execute_counterexample_probe(
                snapshot.snapshot_root,
                sentinel_bad,
                target_venv_python=resolved_py,
            )
            assert bad_receipt.verdict == WitnessVerdict.FALSIFIED_FALSE_POSITIVE

        for idx, crash_source in enumerate(
            (
                "import nonexistent_assayer_dependency_xyz\n",
                "from demo_target_pkg import MISSING_ATTR_XYZ\n",
                "def broken_syntax(:\n    pass\n",
                "_ = undefined_variable_xyz + 1\n",
                "_ = 1 / 0\n",
            )
        ):
            legacy_crash = CounterexampleProbe(
                probe_id=f"prb-legacy-crash-{idx}",
                language=ProbeLanguage.PYTHON,
                probe_rel_path=f".assayer_probes/legacy_crash_{idx}.py",
                probe_source=crash_source,
                expectation=ProbeExpectation.EXPECT_NONZERO_EXIT,
            )
            crash_receipt = execute_counterexample_probe(
                snapshot.snapshot_root,
                legacy_crash,
                target_venv_python=resolved_py,
            )
            assert crash_receipt.verdict == WitnessVerdict.FALSIFIED_FALSE_POSITIVE

    verify_target_immutability(repo_root, snapshot.baseline_digest)

