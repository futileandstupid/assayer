"""Public perimeter barrel for assayer.sandbox snapshot isolation and polyglot probe runner."""

from assayer.sandbox.probe_runner import (
    ProbeExecutorFn,
    RawProbeOutcome,
    build_polyglot_probe_argv,
    execute_counterexample_probe,
    scrub_probe_environment,
)
from assayer.sandbox.snapshot import (
    EphemeralSnapshot,
    TargetImmutabilityError,
    TargetTreeDigest,
    compute_target_tree_digest,
    materialize_ephemeral_snapshot,
    verify_target_immutability,
)

__all__ = [
    "EphemeralSnapshot",
    "ProbeExecutorFn",
    "RawProbeOutcome",
    "TargetImmutabilityError",
    "TargetTreeDigest",
    "build_polyglot_probe_argv",
    "compute_target_tree_digest",
    "execute_counterexample_probe",
    "materialize_ephemeral_snapshot",
    "scrub_probe_environment",
    "verify_target_immutability",
]
