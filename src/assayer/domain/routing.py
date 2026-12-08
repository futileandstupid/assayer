"""Cross-family adversarial reviewer model routing enforcing epistemic family separation."""

import re
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, Final, Self

from pydantic import BaseModel, BeforeValidator, Field, model_validator, validate_call

from assayer.domain.schemas import (
    ALL_REVIEW_LENSES,
    IdentifierStr,
    ReviewLensKind,
    parse_secret_uri,
)
from assayer.domain.scoring import CALL_CONFIG, STRICT_FROZEN_CONFIG

_CREDENTIAL_SPEC_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:[a-z][a-z0-9+.-]*://|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{16,}|"
    r"AKIA[0-9A-Z]{12,}|AIza[0-9A-Za-z_-]{20,})"
)


class ModelFamily(StrEnum):
    """Canonical model provider families evaluated for epistemic author/reviewer separation."""

    ANTIGRAVITY = "antigravity"
    ANTHROPIC = "anthropic"
    GOOGLE = "google"
    OPENAI = "openai"


_VENDOR_PREFIX_MAP: Final[Mapping[str, ModelFamily]] = MappingProxyType(
    {
        "anthropic": ModelFamily.ANTHROPIC,
        "google": ModelFamily.GOOGLE,
        "google-gla": ModelFamily.GOOGLE,
        "google-vertex": ModelFamily.GOOGLE,
        "gemini": ModelFamily.GOOGLE,
        "openai": ModelFamily.OPENAI,
        "openai-chat": ModelFamily.OPENAI,
        "openai-responses": ModelFamily.OPENAI,
    }
)
_SLUG_PREFIX_PAIRS: Final[tuple[tuple[tuple[str, ...], ModelFamily], ...]] = (
    (("claude", "anthropic"), ModelFamily.ANTHROPIC),
    (("gemini", "google"), ModelFamily.GOOGLE),
    (("gpt-", "gpt4", "gpt5", "o1", "o3", "o4", "openai", "chatgpt"), ModelFamily.OPENAI),
)


def _has_whitespace_or_control(value: str) -> bool:
    return value != value.strip() or any(ord(ch) <= 32 or ord(ch) == 127 for ch in value)


def _infer_slug_family(raw_slug: str) -> ModelFamily | None:
    leaf = raw_slug.strip().lower().rsplit("/", maxsplit=1)[-1]
    for prefixes, family in _SLUG_PREFIX_PAIRS:
        if leaf.startswith(prefixes):
            return family
    return None


@validate_call(config=CALL_CONFIG, validate_return=True)
def classify_model_family(model_id: IdentifierStr) -> ModelFamily:
    """Resolve model_id into its epistemic ModelFamily across antigravity and vendor prefixes."""
    if _has_whitespace_or_control(model_id):
        msg = f"Invalid model identifier '{model_id}'; whitespace and control chars prohibited."
        raise ValueError(msg)
    if _CREDENTIAL_SPEC_RE.match(model_id):
        msg = "Credential or secret URI cannot be supplied in a model identifier slot."
        raise ValueError(msg)
    if ":" not in model_id:
        inferred = _infer_slug_family(model_id)
        if inferred is not None:
            return inferred
        msg = f"Unrecognized unprefixed model identifier '{model_id}'."
        raise ValueError(msg)
    provider_raw, slug = model_id.split(":", maxsplit=1)
    provider = provider_raw.lower()
    if not slug:
        msg = f"Model identifier '{model_id}' is missing a model slug after '{provider_raw}:'."
        raise ValueError(msg)
    if provider == ModelFamily.ANTIGRAVITY.value:
        return _infer_slug_family(slug) or ModelFamily.ANTIGRAVITY
    mapped = _VENDOR_PREFIX_MAP.get(provider)
    if mapped is not None:
        return mapped
    msg = (
        f"Unsupported model provider '{provider_raw}' in '{model_id}'; "
        "expected antigravity, anthropic, google, or openai."
    )
    raise ValueError(msg)


def _coerce_lens_map_keys(raw_value: object) -> object:
    if not isinstance(raw_value, Mapping):
        return raw_value
    valid = {lens.value: lens for lens in ReviewLensKind}
    coerced: dict[ReviewLensKind, object] = {}
    for key, val in raw_value.items():
        if isinstance(key, ReviewLensKind):
            coerced[key] = val
            continue
        if isinstance(key, str) and key in valid:
            coerced[valid[key]] = val
            continue
        msg = f"Unknown ReviewLensKind '{key}' in lens_models."
        raise ValueError(msg)
    return coerced


def _coerce_family_map_keys(raw_value: object) -> object:
    if not isinstance(raw_value, Mapping):
        return raw_value
    valid = {fam.value: fam for fam in ModelFamily}
    coerced: dict[ModelFamily, object] = {}
    for key, val in raw_value.items():
        if isinstance(key, ModelFamily):
            coerced[key] = val
            continue
        if isinstance(key, str) and key in valid:
            coerced[valid[key]] = val
            continue
        msg = f"Unknown ModelFamily '{key}' in credential_uris."
        raise ValueError(msg)
    return coerced


_LENS_MAP_VALIDATOR: Final[BeforeValidator] = BeforeValidator(_coerce_lens_map_keys)
_FAMILY_MAP_VALIDATOR: Final[BeforeValidator] = BeforeValidator(_coerce_family_map_keys)


class ReviewerSuiteConfig(BaseModel):
    """Cross-family adversarial reviewer routing and credential-URI configuration (INV-003)."""

    model_config = STRICT_FROZEN_CONFIG

    author_model: IdentifierStr | None = "google:gemini-3.8-flash"
    default_reviewer_model: IdentifierStr = "anthropic:claude-sonnet-4-6"
    require_distinct_author_family: bool = True
    lens_models: Annotated[
        dict[ReviewLensKind, IdentifierStr],
        _LENS_MAP_VALIDATOR,
        Field(max_length=4),
    ] = Field(default_factory=dict)
    credential_uris: Annotated[
        dict[ModelFamily, IdentifierStr],
        _FAMILY_MAP_VALIDATOR,
        Field(max_length=4),
    ] = Field(default_factory=dict)

    def _validate_suite_policy(self) -> Self:
        classify_model_family(self.default_reviewer_model)
        for model_spec in self.lens_models.values():
            classify_model_family(model_spec)
        for raw_uri in self.credential_uris.values():
            parse_secret_uri(raw_uri)

        author_family = (
            classify_model_family(self.author_model) if self.author_model is not None else None
        )
        if not self.require_distinct_author_family:
            return self
        if author_family is None:
            msg = "author_model must be provided when require_distinct_author_family is True."
            raise ValueError(msg)
        for lens in ALL_REVIEW_LENSES:
            eff_model = self.lens_models.get(lens, self.default_reviewer_model)
            lens_family = classify_model_family(eff_model)
            if lens_family == author_family:
                msg = (
                    f"Epistemic family collision on lens '{lens.value}': reviewer model "
                    f"'{eff_model}' ({lens_family.value}) matches author family "
                    f"'{author_family.value}'."
                )
                raise ValueError(msg)
        return self

    _check_routing = model_validator(mode="after")(_validate_suite_policy)

    @validate_call(config=CALL_CONFIG, validate_return=True)
    def model_for_lens(self, lens: ReviewLensKind) -> IdentifierStr:
        """Return the resolved model identifier assigned to lens."""
        return self.lens_models.get(lens, self.default_reviewer_model)

    @validate_call(config=CALL_CONFIG, validate_return=True)
    def family_for_lens(self, lens: ReviewLensKind) -> ModelFamily:
        """Return the resolved epistemic ModelFamily assigned to lens."""
        return classify_model_family(self.model_for_lens(lens))
