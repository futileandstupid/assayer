"""Typed Pydantic-AI specialist agent builders and structured candidate finding schemas."""

from collections.abc import Callable, Mapping
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field, validate_call
from pydantic_ai import Agent
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from assayer.domain import (
    CALL_CONFIG,
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    CounterexampleProbe,
    FindingSeverity,
    IdentifierStr,
    InstanceGuard,
    LineNumber,
    NonEmptyText,
    ProbeExpectation,
    ProbeLanguage,
    ReviewLensKind,
    SafeRelPathStr,
    ShortText,
    WholeClassClosureSpec,
)
from assayer.lenses.prompts import build_lens_system_prompt

type LensModelSpec = Annotated[Model, InstanceGuard(Model)] | IdentifierStr
type LensAgentHandle = Annotated[Agent[None, LensReviewOutput], InstanceGuard(Agent)]
type LensModelResolver = Callable[[ReviewLensKind, IdentifierStr], Model | IdentifierStr]


def _coerce_wire_lens_kind(raw_val: object) -> object:
    if isinstance(raw_val, str) and not isinstance(raw_val, ReviewLensKind):
        for member in ReviewLensKind:
            if raw_val == member.value:
                return member
    return raw_val


def _coerce_wire_severity(raw_val: object) -> object:
    if isinstance(raw_val, str) and not isinstance(raw_val, FindingSeverity):
        for member in FindingSeverity:
            if raw_val == member.value:
                return member
    return raw_val


def _coerce_wire_probe_lang(raw_val: object) -> object:
    if isinstance(raw_val, str) and not isinstance(raw_val, ProbeLanguage):
        for member in ProbeLanguage:
            if raw_val == member.value:
                return member
    return raw_val


def _coerce_wire_probe_expectation(raw_val: object) -> object:
    if isinstance(raw_val, str) and not isinstance(raw_val, ProbeExpectation):
        if raw_val == "expect_exit_nonzero":
            return ProbeExpectation.EXPECT_NONZERO_EXIT
        for member in ProbeExpectation:
            if raw_val == member.value:
                return member
    return raw_val


def _coerce_wire_probe(raw_val: object) -> object:
    if not isinstance(raw_val, Mapping):
        return raw_val
    normalized = dict(raw_val)
    if "language" in normalized:
        normalized["language"] = _coerce_wire_probe_lang(normalized["language"])
    if "expectation" in normalized:
        normalized["expectation"] = _coerce_wire_probe_expectation(normalized["expectation"])
    return CounterexampleProbe.model_validate(normalized)


class LensCandidateFinding(BaseModel):
    """Structured candidate finding emitted by a single specialist review lens prior to probing."""

    model_config = STRICT_FROZEN_CONFIG

    finding_id: IdentifierStr
    severity: Annotated[FindingSeverity, BeforeValidator(_coerce_wire_severity)]
    rel_path: SafeRelPathStr
    line: LineNumber = 1
    symbol: IdentifierStr
    title: ShortText
    summary: NonEmptyText
    closure_spec: WholeClassClosureSpec
    probe: Annotated[CounterexampleProbe | None, BeforeValidator(_coerce_wire_probe)] = None


class LensReviewOutput(BaseModel):
    """Closed structured output envelope returned by an adversarial review lens Agent."""

    model_config = STRICT_FROZEN_CONFIG

    lens: Annotated[ReviewLensKind, BeforeValidator(_coerce_wire_lens_kind)]
    candidates: Annotated[
        tuple[LensCandidateFinding, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=128),
    ] = ()


@validate_call(config=CALL_CONFIG, validate_return=True)
def build_lens_agent(
    lens: ReviewLensKind,
    model: LensModelSpec,
) -> LensAgentHandle:
    """Construct a schema-locked Pydantic-AI Agent bound to lens's orthogonal system prompt."""
    return Agent(
        model,
        output_type=LensReviewOutput,
        name=f"assayer_{lens.value}",
        instructions=build_lens_system_prompt(lens),
        model_settings=ModelSettings(temperature=0.0),
        retries=2,
        defer_model_check=True,
    )
