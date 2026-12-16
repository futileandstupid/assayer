"""Closed Pydantic ontology for adversarial lenses, witness receipts, and whole-class closure."""

import hashlib
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Annotated, Final, Self

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    PlainValidator,
    model_validator,
    validate_call,
)

from assayer.domain.scoring import (
    CALL_CONFIG,
    DECISION_CODE_APPROVE,
    DECISION_CODE_COMMENT,
    DECISION_CODE_REQUEST_CHANGES,
    STRICT_FROZEN_CONFIG,
    ClampedTimeoutSec,
    ConfidenceBps,
    ProbeCount,
    compute_confidence_bps,
    resolve_review_decision_code,
)

type IdentifierStr = Annotated[str, Field(min_length=1, max_length=256)]
type ShortText = Annotated[str, Field(min_length=1, max_length=1024)]
type BoundedText = Annotated[str, Field(max_length=65_536)]
type NonEmptyText = Annotated[str, Field(min_length=1, max_length=65_536)]
type SourceCodeText = Annotated[str, Field(max_length=2_000_000)]
type Sha256DigestStr = Annotated[
    str,
    Field(min_length=71, max_length=71, pattern=r"^sha256:[0-9a-f]{64}$"),
]
type InvariantIdStr = Annotated[
    str,
    Field(min_length=6, max_length=64, pattern=r"^INV-[A-Za-z0-9_-]{2,56}$"),
]
type LineNumber = Annotated[int, Field(ge=1, le=1_000_000)]
type ExitCodeInt = Annotated[int, Field(ge=-256, le=65_535)]
type DurationMsInt = Annotated[int, Field(ge=0, le=600_000)]
type OutputByteLimit = Annotated[int, Field(ge=256, le=1_048_576)]
type MaxStepsInt = Annotated[int, Field(ge=1, le=10_000_000)]
type MaxReadBytesInt = Annotated[int, Field(ge=1, le=10_000_000)]

ALLOWED_SECRET_URI_SCHEMES: Final[frozenset[str]] = frozenset({"env", "pass", "op", "keychain"})
WITNESS_STDOUT_MARKER: Final[str] = "ASSAYER_WITNESS_VERIFIED"
_ENV_VAR_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}\Z")
_SEGMENT_COUNTS_BY_SCHEME: Final[Mapping[str, frozenset[int]]] = MappingProxyType(
    {
        "pass": frozenset({3}),
        "op": frozenset({3, 4}),
        "keychain": frozenset({2}),
    }
)


def _coerce_json_list_to_tuple(value: object) -> object:
    return tuple(value) if isinstance(value, list) else value


def _coerce_json_list_to_frozenset(value: object) -> object:
    return frozenset(value) if isinstance(value, list | set) else value


def _check_safe_rel_posix(raw_rel: str) -> str:
    if "\x00" in raw_rel or "\\" in raw_rel or raw_rel.startswith("/"):
        msg = f"Path '{raw_rel}' must be a relative POSIX path without NUL or backslashes."
        raise ValueError(msg)
    parts = PurePosixPath(raw_rel).parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        msg = f"Path '{raw_rel}' cannot contain '.' or '..' traversal segments."
        raise ValueError(msg)
    return raw_rel


WIRE_TUPLE_VALIDATOR: Final[BeforeValidator] = BeforeValidator(_coerce_json_list_to_tuple)
WIRE_FROZENSET_VALIDATOR: Final[BeforeValidator] = BeforeValidator(_coerce_json_list_to_frozenset)
type SafeRelPathStr = Annotated[
    str,
    Field(min_length=1, max_length=256),
    AfterValidator(_check_safe_rel_posix),
]

type _TypeOrTypeTuple = (
    type[object] | Annotated[tuple[type[object], ...], Field(min_length=1, max_length=16)]
)


class InstanceGuard:
    """Pydantic annotation enforcing runtime isinstance checks on opaque runtime handles."""

    @validate_call(config=CALL_CONFIG, validate_return=True)
    def __init__(self, expected_type: _TypeOrTypeTuple) -> None:
        self._expected_type: _TypeOrTypeTuple = expected_type

    def _validate_instance(self, value: object) -> object:
        if not isinstance(value, self._expected_type):
            expected_label = (
                " | ".join(cls.__name__ for cls in self._expected_type)
                if isinstance(self._expected_type, tuple)
                else self._expected_type.__name__
            )
            msg = f"Expected instance of '{expected_label}', got '{type(value).__name__}'."
            raise TypeError(msg)
        return value

    def __get_pydantic_core_schema__(
        self,
        source_type: object,
        handler: GetCoreSchemaHandler,
    ) -> object:
        _ = source_type
        return handler.generate_schema(Annotated[object, PlainValidator(self._validate_instance)])


class BudgetExceededError(RuntimeError):
    """Raised when a deterministic loop step budget or bounded I/O byte ceiling is exceeded."""


class LoopBudget:
    """Deterministic step counter guaranteeing finite while-loop termination (JBC-FLT-004)."""

    @validate_call(config=CALL_CONFIG, validate_return=True)
    def __init__(self, max_steps: MaxStepsInt) -> None:
        self._max_steps: int = max_steps
        self._steps: int = 0

    @property
    def steps(self) -> int:
        """Return total ticks consumed so far."""
        return self._steps

    @validate_call(config=CALL_CONFIG, validate_return=True)
    def tick(self) -> None:
        """Advance step counter by 1 or raise BudgetExceededError on overrun."""
        self._steps += 1
        if self._steps > self._max_steps:
            msg = f"Loop exceeded deterministic budget of {self._max_steps} steps."
            raise BudgetExceededError(msg)


class ContainedPath(BaseModel):
    """Canonicalized filesystem path verified to remain inside a trusted root (JBC-SEC-005)."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        allow_inf_nan=False,
        arbitrary_types_allowed=True,
    )

    root_dir: Path
    resolved_path: Path
    relative_posix: IdentifierStr

    @classmethod
    @validate_call(config=CALL_CONFIG)
    def from_parts(cls, root_dir: Path, relative_target: IdentifierStr | Path) -> Self:
        """Resolve relative_target under root_dir and reject '../' or symlink escapes."""
        if isinstance(relative_target, str) and "\x00" in relative_target:
            msg = "Embedded NUL byte in relative path is prohibited."
            raise ValueError(msg)
        resolved_root = root_dir.resolve()
        candidate = resolved_root.joinpath(relative_target).resolve()
        if not candidate.is_relative_to(resolved_root):
            msg = f"Path traversal blocked: '{relative_target}' escapes root '{resolved_root}'."
            raise ValueError(msg)
        rel_str = candidate.relative_to(resolved_root).as_posix() or "."
        return cls(
            root_dir=resolved_root,
            resolved_path=candidate,
            relative_posix=rel_str,
        )


@validate_call(config=CALL_CONFIG, validate_return=True)
def read_bounded_text(
    target: ContainedPath,
    *,
    max_bytes: MaxReadBytesInt = 2_000_000,
) -> SourceCodeText:
    """Read UTF-8 text from target with an explicit byte allocation ceiling (JBC-FLT-006)."""
    with target.resolved_path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        msg = f"File '{target.relative_posix}' exceeds read ceiling of {max_bytes} bytes."
        raise BudgetExceededError(msg)
    return raw.decode("utf-8")


@validate_call(config=CALL_CONFIG, validate_return=True)
def compute_sha256_hex(payload: BoundedText) -> Sha256DigestStr:
    """Compute canonical 'sha256:<64-hex>' digest over UTF-8 text."""
    return f"sha256:{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def _validate_vault_segments(scheme: str, segments: Sequence[str]) -> None:
    allowed_counts = _SEGMENT_COUNTS_BY_SCHEME.get(scheme, frozenset())
    if len(segments) not in allowed_counts:
        msg = f"Secret URI scheme '{scheme}://' requires {sorted(allowed_counts)} path segments."
        raise ValueError(msg)
    for seg in segments:
        if not seg or len(seg) > 192 or seg != seg.strip() or seg in {".", ".."}:
            msg = f"Invalid segment '{seg}' in '{scheme}://' secret URI."
            raise ValueError(msg)
        if seg.startswith("-") or _has_control_chars(seg):
            msg = f"Prohibited characters in '{scheme}://' secret URI segment."
            raise ValueError(msg)


class SecretUriRef(BaseModel):
    """Validated non-plaintext credential reference restricted to env/pass/op/keychain schemes."""

    model_config = STRICT_FROZEN_CONFIG

    uri: ShortText
    scheme: IdentifierStr
    target: ShortText
    segments: Annotated[
        tuple[IdentifierStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=4),
    ]

    def _verify_uri_invariants(self) -> Self:
        if self.scheme not in ALLOWED_SECRET_URI_SCHEMES:
            msg = (
                f"Disallowed secret URI scheme '{self.scheme}'; allowed: "
                f"{sorted(ALLOWED_SECRET_URI_SCHEMES)}."
            )
            raise ValueError(msg)
        if self.uri != f"{self.scheme}://{self.target}":
            msg = "SecretUriRef.uri must equal '<scheme>://<target>'."
            raise ValueError(msg)
        if self.scheme == "env":
            if len(self.segments) != 1 or not _ENV_VAR_RE.match(self.segments[0]):
                msg = f"Invalid env:// variable identifier '{self.target}'."
                raise ValueError(msg)
            return self
        _validate_vault_segments(self.scheme, self.segments)
        return self

    _check_uri = model_validator(mode="after")(_verify_uri_invariants)


@validate_call(config=CALL_CONFIG, validate_return=True)
def parse_secret_uri(raw_uri: ShortText) -> SecretUriRef:
    """Parse and validate a closed '<scheme>://<target>' credential reference."""
    if raw_uri != raw_uri.strip() or _has_control_chars(raw_uri):
        msg = "Secret URI cannot contain whitespace padding or control characters."
        raise ValueError(msg)
    if "://" not in raw_uri:
        msg = "Credential reference must use env://, pass://, op://, or keychain:// scheme."
        raise ValueError(msg)
    scheme, target = raw_uri.split("://", maxsplit=1)
    if not scheme or not target or target.startswith("/") or target.endswith("/"):
        msg = f"Malformed secret URI '{raw_uri}'."
        raise ValueError(msg)
    raw_segments = tuple(target.split("/"))
    if any(not part for part in raw_segments):
        msg = f"Empty segment in secret URI '{raw_uri}'."
        raise ValueError(msg)
    return SecretUriRef(uri=raw_uri, scheme=scheme, target=target, segments=raw_segments)


class ReviewLensKind(StrEnum):
    """Four orthogonal outside-the-envelope adversarial review lenses."""

    GATE_AND_ALLOWLIST_REDTEAM = "gate_and_allowlist_redteam"
    SEMANTIC_AND_SOLVER_DIVERGENCE = "semantic_and_solver_divergence"
    FAULT_AND_FALLBACK_ENVELOPE = "fault_and_fallback_envelope"
    CLAIM_AND_ORACLE_INTEGRITY = "claim_and_oracle_integrity"


ALL_REVIEW_LENSES: Final[tuple[ReviewLensKind, ...]] = (
    ReviewLensKind.GATE_AND_ALLOWLIST_REDTEAM,
    ReviewLensKind.SEMANTIC_AND_SOLVER_DIVERGENCE,
    ReviewLensKind.FAULT_AND_FALLBACK_ENVELOPE,
    ReviewLensKind.CLAIM_AND_ORACLE_INTEGRITY,
)


class ProbeLanguage(StrEnum):
    """Supported polyglot counterexample probe execution runtimes."""

    PYTHON = "python"
    TYPESCRIPT = "typescript"
    RUST = "rust"
    GO = "go"


class ProbeExpectation(StrEnum):
    """Expected subprocess outcome proving a counterexample or claim mismatch."""

    EXPECT_WITNESS_SENTINEL = "expect_witness_sentinel"
    EXPECT_EXIT_ZERO = "expect_exit_zero"
    EXPECT_NONZERO_EXIT = "expect_nonzero_exit"
    EXPECT_TIMEOUT = "expect_timeout"


class FindingSeverity(StrEnum):
    """Canonical adversarial review severity levels; CRITICAL and HIGH hard-veto when verified."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class WitnessVerdict(StrEnum):
    """Four-valued witness verification lattice enforced by ephemeral probe execution."""

    VERIFIED_COUNTEREXAMPLE = "verified_counterexample"
    VERIFIED_CLAIM_MISMATCH = "verified_claim_mismatch"
    UNVERIFIED_HYPOTHESIS = "unverified_hypothesis"
    FALSIFIED_FALSE_POSITIVE = "falsified_false_positive"


class ReviewDecision(StrEnum):
    """GitHub REST v3 and CLI pull-request review verdict codes."""

    APPROVE = "APPROVE"
    COMMENT = "COMMENT"
    REQUEST_CHANGES = "REQUEST_CHANGES"


_DECISION_BY_CODE: Final[Mapping[int, ReviewDecision]] = MappingProxyType(
    {
        DECISION_CODE_APPROVE: ReviewDecision.APPROVE,
        DECISION_CODE_COMMENT: ReviewDecision.COMMENT,
        DECISION_CODE_REQUEST_CHANGES: ReviewDecision.REQUEST_CHANGES,
    }
)
_VERIFIED_WITNESS_VERDICTS: Final[frozenset[WitnessVerdict]] = frozenset(
    {
        WitnessVerdict.VERIFIED_COUNTEREXAMPLE,
        WitnessVerdict.VERIFIED_CLAIM_MISMATCH,
    }
)
_BLOCKING_SEVERITIES: Final[frozenset[FindingSeverity]] = frozenset(
    {
        FindingSeverity.CRITICAL,
        FindingSeverity.HIGH,
    }
)


class DomainInvariantSpec(BaseModel):
    """Falsifiable target-repository DomainInvariant closure criterion."""

    model_config = STRICT_FROZEN_CONFIG

    invariant_id: InvariantIdStr
    statement: ShortText
    verification_symbol: IdentifierStr


class WholeClassClosureSpec(BaseModel):
    """Anti-whack-a-mole closure specification naming the equivalence class and target invariant."""

    model_config = STRICT_FROZEN_CONFIG

    attack_equivalence_class: IdentifierStr
    existing_gate_blind_spot: ShortText
    target_invariant: DomainInvariantSpec
    recommended_custom_code_id: IdentifierStr | None = None


class CounterexampleProbe(BaseModel):
    """Executable polyglot probe evaluated inside a detached ephemeral snapshot."""

    model_config = STRICT_FROZEN_CONFIG

    probe_id: IdentifierStr
    language: ProbeLanguage
    probe_rel_path: SafeRelPathStr
    probe_source: Annotated[str, Field(min_length=1, max_length=262_144)]
    extra_args: Annotated[
        tuple[IdentifierStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=16),
    ] = ()
    expectation: ProbeExpectation = ProbeExpectation.EXPECT_WITNESS_SENTINEL
    claim_mismatch_probe: bool = False
    timeout_sec: ClampedTimeoutSec = 15
    max_output_bytes: OutputByteLimit = 65_536


class WitnessExecutionReceipt(BaseModel):
    """Tamper-evident execution receipt emitted by the credential-scrubbed probe runner."""

    model_config = STRICT_FROZEN_CONFIG

    probe_id: IdentifierStr
    verdict: WitnessVerdict
    language: ProbeLanguage
    exit_code: ExitCodeInt | None = None
    timed_out: bool = False
    duration_ms: DurationMsInt = 0
    stdout_preview: BoundedText = ""
    stderr_preview: BoundedText = ""
    output_truncated: bool = False
    environment_scrubbed: bool = True
    receipt_digest: Sha256DigestStr

    def _verify_scrub_requirement(self) -> Self:
        if self.verdict in _VERIFIED_WITNESS_VERDICTS and not self.environment_scrubbed:
            msg = "Verified witness receipts must execute inside a secret-scrubbed environment."
            raise ValueError(msg)
        return self

    _check_scrub = model_validator(mode="after")(_verify_scrub_requirement)


class VerifiedReviewFinding(BaseModel):
    """Single witness-evaluated review finding bound to a path, symbol, and closure spec."""

    model_config = STRICT_FROZEN_CONFIG

    finding_id: IdentifierStr
    lens: ReviewLensKind
    severity: FindingSeverity
    rel_path: SafeRelPathStr
    line: LineNumber = 1
    symbol: IdentifierStr
    title: ShortText
    summary: NonEmptyText
    confidence_bps: ConfidenceBps
    witness_receipt: WitnessExecutionReceipt
    closure_spec: WholeClassClosureSpec | None = None
    probe: CounterexampleProbe | None = None

    def _verify_closure_requirement(self) -> Self:
        if self.is_verified_witness and self.closure_spec is None:
            msg = (
                f"Verified finding '{self.finding_id}' ({self.witness_receipt.verdict}) "
                "must define a WholeClassClosureSpec."
            )
            raise ValueError(msg)
        return self

    _check_closure = model_validator(mode="after")(_verify_closure_requirement)

    @property
    def is_verified_witness(self) -> bool:
        """Return True iff witness_receipt proved a concrete counterexample or claim mismatch."""
        return self.witness_receipt.verdict in _VERIFIED_WITNESS_VERDICTS

    @property
    def is_blocking(self) -> bool:
        """Return True iff finding is verified and carries CRITICAL or HIGH severity."""
        return self.is_verified_witness and self.severity in _BLOCKING_SEVERITIES


_SEVERITY_RANK_BY_LEVEL: Final[Mapping[FindingSeverity, int]] = MappingProxyType(
    {
        FindingSeverity.CRITICAL: 4,
        FindingSeverity.HIGH: 3,
        FindingSeverity.MEDIUM: 2,
        FindingSeverity.LOW: 1,
    }
)


def _canonical_finding_sort_key(
    item: VerifiedReviewFinding,
) -> tuple[int, int, str, int, str, str]:
    return (
        -_SEVERITY_RANK_BY_LEVEL[item.severity],
        -item.confidence_bps,
        item.rel_path,
        item.line,
        item.symbol,
        item.finding_id,
    )


def _count_decision_buckets(
    verified: Sequence[VerifiedReviewFinding],
    quarantined: Sequence[VerifiedReviewFinding],
) -> tuple[int, int, int, int]:
    crit = sum(1 for item in verified if item.severity == FindingSeverity.CRITICAL)
    high = sum(1 for item in verified if item.severity == FindingSeverity.HIGH)
    med_low = len(verified) - crit - high
    return crit, high, med_low, len(quarantined)


def _format_finding_markdown(item: VerifiedReviewFinding) -> str:
    closure = item.closure_spec
    inv = closure.target_invariant if closure is not None else None
    closure_line = (
        f"  - **Whole-Class Closure (`{closure.attack_equivalence_class}`):** "
        f"`{inv.invariant_id}` (`{inv.verification_symbol}`) — {inv.statement}"
        if closure is not None and inv is not None
        else "  - **Quarantine Status:** Advisory unverified hypothesis (non-blocking)."
    )
    return "\n".join(
        (
            f"- **[{item.severity.upper()}] `{item.rel_path}:L{item.line}` (`{item.symbol}`)** "
            f"— {item.title} (`{item.lens}`, `{item.witness_receipt.verdict}`, "
            f"`{item.confidence_bps}` bps)",
            f"  - {item.summary}",
            closure_line,
        )
    )


class AdversarialReviewReport(BaseModel):
    """Immutable witness-gated adversarial review report enforcing false-positive pruning."""

    model_config = STRICT_FROZEN_CONFIG

    target_label: IdentifierStr
    pre_review_digest: Sha256DigestStr
    post_review_digest: Sha256DigestStr
    lenses_executed: Annotated[
        tuple[ReviewLensKind, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=4),
    ] = ALL_REVIEW_LENSES
    verified_findings: Annotated[
        tuple[VerifiedReviewFinding, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=512),
    ] = ()
    quarantined_hypotheses: Annotated[
        tuple[VerifiedReviewFinding, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=512),
    ] = ()
    discarded_false_positive_count: ProbeCount = 0
    blocking_finding_count: ProbeCount = 0
    overall_confidence_bps: ConfidenceBps = 0
    decision: ReviewDecision = ReviewDecision.APPROVE
    compartment_digests: Annotated[
        dict[IdentifierStr, Sha256DigestStr],
        Field(max_length=512),
    ] = Field(default_factory=dict)
    replayed_probes: Annotated[
        tuple[CounterexampleProbe, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=512),
    ] = ()

    def _verify_report_invariants(self) -> Self:
        if self.pre_review_digest != self.post_review_digest:
            msg = (
                "Target repository immutability violated: pre_review_digest "
                f"'{self.pre_review_digest}' != post_review_digest '{self.post_review_digest}'."
            )
            raise ValueError(msg)
        if any(not f.is_verified_witness or f.closure_spec is None for f in self.verified_findings):
            msg = (
                "verified_findings may contain only verified witnesses "
                "with WholeClassClosureSpec."
            )
            raise ValueError(msg)
        if any(
            f.witness_receipt.verdict != WitnessVerdict.UNVERIFIED_HYPOTHESIS
            for f in self.quarantined_hypotheses
        ):
            msg = "quarantined_hypotheses may contain only UNVERIFIED_HYPOTHESIS items."
            raise ValueError(msg)
        crit, high, med_low, unv = _count_decision_buckets(
            self.verified_findings, self.quarantined_hypotheses
        )
        expected_blocking = crit + high
        if self.blocking_finding_count != expected_blocking:
            msg = (
                f"blocking_finding_count ({self.blocking_finding_count}) mismatches "
                f"CRITICAL+HIGH verified count ({expected_blocking})."
            )
            raise ValueError(msg)
        expected_code = resolve_review_decision_code(crit, high, med_low, unv)
        expected_decision = _DECISION_BY_CODE[expected_code]
        if self.decision != expected_decision:
            msg = f"decision '{self.decision}' mismatches Z3 verdict '{expected_decision}'."
            raise ValueError(msg)
        return self

    _check_invariants = model_validator(mode="after")(_verify_report_invariants)

    @classmethod
    @validate_call(config=CALL_CONFIG)
    def from_findings(
        cls,
        *,
        target_label: IdentifierStr,
        pre_review_digest: Sha256DigestStr,
        post_review_digest: Sha256DigestStr,
        findings: Annotated[Sequence[VerifiedReviewFinding], Field(max_length=1024)],
        lenses_executed: Annotated[
            Sequence[ReviewLensKind], Field(min_length=1, max_length=4)
        ] = ALL_REVIEW_LENSES,
        extra_discarded_false_positives: ProbeCount = 0,
    ) -> Self:
        """Partition evaluated findings, discard false positives, and seal Z3 decision verdict."""
        verified: list[VerifiedReviewFinding] = []
        quarantined: list[VerifiedReviewFinding] = []
        discarded = extra_discarded_false_positives
        for item in findings:
            verdict = item.witness_receipt.verdict
            if verdict == WitnessVerdict.FALSIFIED_FALSE_POSITIVE:
                discarded += 1
                continue
            if verdict == WitnessVerdict.UNVERIFIED_HYPOTHESIS:
                quarantined.append(item)
                continue
            verified.append(item)

        sorted_verified = tuple(sorted(verified, key=_canonical_finding_sort_key))
        sorted_quarantined = tuple(sorted(quarantined, key=_canonical_finding_sort_key))
        crit, high, med_low, unv = _count_decision_buckets(sorted_verified, sorted_quarantined)
        decision = _DECISION_BY_CODE[resolve_review_decision_code(crit, high, med_low, unv)]
        total_evaluated = len(sorted_verified) + discarded
        confidence = compute_confidence_bps(len(sorted_verified), total_evaluated)
        return cls(
            target_label=target_label,
            pre_review_digest=pre_review_digest,
            post_review_digest=post_review_digest,
            lenses_executed=tuple(lenses_executed),
            verified_findings=sorted_verified,
            quarantined_hypotheses=sorted_quarantined,
            discarded_false_positive_count=discarded,
            blocking_finding_count=crit + high,
            overall_confidence_bps=confidence,
            decision=decision,
        )

    @validate_call(config=CALL_CONFIG)
    def with_baseline_metadata(
        self,
        *,
        compartment_digests: Annotated[
            Mapping[IdentifierStr, Sha256DigestStr],
            Field(max_length=512),
        ]
        | None = None,
        replayed_probes: Annotated[
            Sequence[CounterexampleProbe],
            Field(max_length=512),
        ] = (),
    ) -> Self:
        """Return an immutable copy annotated with compartment digests and replayed probes."""
        digests_dict = (
            dict(compartment_digests)
            if compartment_digests is not None
            else dict(self.compartment_digests)
        )
        return self.model_copy(
            update={
                "compartment_digests": digests_dict,
                "replayed_probes": tuple(replayed_probes),
            }
        )

    @validate_call(config=CALL_CONFIG, validate_return=True)
    def to_markdown(self) -> SourceCodeText:
        """Render a deterministic Markdown adversarial review summary with closure specs."""
        lines = [
            f"# Assayer Adversarial Review — `{self.target_label}`",
            f"- **Decision:** `{self.decision.value}`",
            f"- **Blocking Verified Findings:** `{self.blocking_finding_count}`",
            f"- **Verified Findings:** `{len(self.verified_findings)}`",
            f"- **Quarantined Hypotheses (Non-Blocking):** `{len(self.quarantined_hypotheses)}`",
            f"- **Discarded False Positives:** `{self.discarded_false_positive_count}`",
            f"- **Target Immutability Digest:** `{self.post_review_digest}`",
        ]
        if self.verified_findings:
            lines.extend(["", "## Verified Findings"])
            lines.extend(_format_finding_markdown(item) for item in self.verified_findings)
        if self.quarantined_hypotheses:
            lines.extend(["", "## Quarantined Advisory Hypotheses"])
            lines.extend(_format_finding_markdown(item) for item in self.quarantined_hypotheses)
        return "\n".join(lines)
