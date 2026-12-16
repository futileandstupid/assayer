"""Pure Z3-proved timeout clamping, confidence basis-point calculus, and non-compensatory veto."""

from typing import Annotated, Final

import icontract
from pydantic import ConfigDict, Field, validate_call

STRICT_FROZEN_CONFIG: Final[ConfigDict] = ConfigDict(
    extra="forbid",
    frozen=True,
    strict=True,
    allow_inf_nan=False,
)

CALL_CONFIG: Final[ConfigDict] = ConfigDict(
    extra="forbid",
    frozen=True,
    strict=True,
    allow_inf_nan=False,
    arbitrary_types_allowed=True,
)


jezz_callable = validate_call(config=CALL_CONFIG, validate_return=True)

MIN_PROBE_TIMEOUT_SEC: Final[int] = 1
MAX_PROBE_TIMEOUT_SEC: Final[int] = 120
MIN_CONFIDENCE_BPS: Final[int] = 0
MAX_CONFIDENCE_BPS: Final[int] = 10_000

DECISION_CODE_APPROVE: Final[int] = 0
DECISION_CODE_COMMENT: Final[int] = 1
DECISION_CODE_REQUEST_CHANGES: Final[int] = 2
WITNESS_SENTINEL_EXIT_CODE: Final[int] = 42

type RawTimeoutSec = Annotated[int, Field(ge=-1_000_000, le=1_000_000)]
type ClampedTimeoutSec = Annotated[int, Field(ge=1, le=120)]
type ProbeCount = Annotated[int, Field(ge=0, le=100_000)]
type ConfidenceBps = Annotated[int, Field(ge=0, le=10_000)]
type DecisionCodeInt = Annotated[int, Field(ge=0, le=2)]
type ProbeExitCodeInput = Annotated[int, Field(ge=-256, le=65_535)]


@validate_call(config=CALL_CONFIG, validate_return=True)
@icontract.require(lambda requested_sec: -1_000_000 <= requested_sec <= 1_000_000)
@icontract.ensure(
    lambda requested_sec, result: (
        1 <= result <= 120
        and (requested_sec >= 1 or result == 1)
        and (requested_sec <= 120 or result == 120)
        and (not (1 <= requested_sec <= 120) or result == requested_sec)
    )
)
def clamp_probe_timeout_sec(requested_sec: RawTimeoutSec) -> ClampedTimeoutSec:
    """Clamp requested counterexample probe execution timeout to the statutory [1, 120] window."""
    if requested_sec < MIN_PROBE_TIMEOUT_SEC:
        return MIN_PROBE_TIMEOUT_SEC
    if requested_sec > MAX_PROBE_TIMEOUT_SEC:
        return MAX_PROBE_TIMEOUT_SEC
    return requested_sec


@validate_call(config=CALL_CONFIG, validate_return=True)
@icontract.require(
    lambda reproduced_probes, executed_probes: (
        0 <= reproduced_probes <= 100_000 and 0 <= executed_probes <= 100_000
    )
)
@icontract.ensure(
    lambda reproduced_probes, executed_probes, result: (
        0 <= result <= 10_000
        and (not (executed_probes == 0 or reproduced_probes == 0) or result == 0)
        and (not (executed_probes > 0 and reproduced_probes >= executed_probes) or result == 10_000)
    )
)
def compute_confidence_bps(
    reproduced_probes: ProbeCount,
    executed_probes: ProbeCount,
) -> ConfidenceBps:
    """Compute bounded empirical confidence basis points [0, 10000] from probe reproduction."""
    if executed_probes <= 0 or reproduced_probes <= 0:
        return MIN_CONFIDENCE_BPS
    if reproduced_probes >= executed_probes:
        return MAX_CONFIDENCE_BPS
    raw_bps = (reproduced_probes * MAX_CONFIDENCE_BPS) // executed_probes
    return min(MAX_CONFIDENCE_BPS, max(MIN_CONFIDENCE_BPS, raw_bps))


@validate_call(config=CALL_CONFIG, validate_return=True)
@icontract.require(
    lambda critical_verified, high_verified, medium_low_verified, unverified_notes: (
        0 <= critical_verified <= 100_000
        and 0 <= high_verified <= 100_000
        and 0 <= medium_low_verified <= 100_000
        and 0 <= unverified_notes <= 100_000
    )
)
@icontract.ensure(
    lambda critical_verified, high_verified, medium_low_verified, unverified_notes, result: (
        0 <= result <= 2
        and (
            (critical_verified > 0 or high_verified > 0)
            == (result == DECISION_CODE_REQUEST_CHANGES)
        )
        and (
            (
                critical_verified == 0
                and high_verified == 0
                and (medium_low_verified > 0 or unverified_notes > 0)
            )
            == (result == DECISION_CODE_COMMENT)
        )
        and (
            (
                critical_verified == 0
                and high_verified == 0
                and medium_low_verified == 0
                and unverified_notes == 0
            )
            == (result == DECISION_CODE_APPROVE)
        )
    )
)
def resolve_review_decision_code(
    critical_verified: ProbeCount,
    high_verified: ProbeCount,
    medium_low_verified: ProbeCount,
    unverified_notes: ProbeCount = 0,
) -> DecisionCodeInt:
    """Aggregate finding counts into APPROVE (0), COMMENT (1), or REQUEST_CHANGES (2) hard veto."""
    if critical_verified > 0 or high_verified > 0:
        return DECISION_CODE_REQUEST_CHANGES
    if medium_low_verified > 0 or unverified_notes > 0:
        return DECISION_CODE_COMMENT
    return DECISION_CODE_APPROVE


@validate_call(config=CALL_CONFIG, validate_return=True)
@icontract.require(lambda exit_code: -256 <= exit_code <= 65_535)
@icontract.ensure(
    lambda exit_code, timed_out, has_sentinel_marker, has_fatal_crash, result: (
        result
        == (
            (not timed_out)
            and (not has_fatal_crash)
            and has_sentinel_marker
            and (exit_code == WITNESS_SENTINEL_EXIT_CODE)
        )
    )
)
def classify_sentinel_exit_match(
    exit_code: ProbeExitCodeInput,
    timed_out: bool,
    has_sentinel_marker: bool,
    has_fatal_crash: bool = False,
) -> bool:
    """Return True iff a non-crashing probe exited with code 42 and emitted the witness marker."""
    if timed_out or has_fatal_crash:
        return False
    if not has_sentinel_marker:
        return False
    return exit_code == WITNESS_SENTINEL_EXIT_CODE

