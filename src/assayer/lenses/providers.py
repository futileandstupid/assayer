"""Runtime lens model resolution across Antigravity CLI (agy) and vault-backed secret URIs."""

import os
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Final

from pydantic import Field, SecretStr, validate_call
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model, infer_model

from assayer.domain import (
    CALL_CONFIG,
    BoundedText,
    ClampedTimeoutSec,
    ContainedPath,
    IdentifierStr,
    InstanceGuard,
    ModelFamily,
    ReviewerSuiteConfig,
    ReviewLensKind,
    SecretUriRef,
    ShortText,
    clamp_probe_timeout_sec,
    classify_model_family,
    parse_secret_uri,
    read_bounded_text,
)
from assayer.lenses.agy_model import (
    AGY_PROVIDER_PREFIX,
    AgyRunnerFn,
    GuardedPydanticModel,
    build_antigravity_model,
)
from assayer.sandbox import scrub_probe_environment

DEFAULT_AUTHOR_MODEL: Final[str] = "google:gemini-3.8-flash"
DEFAULT_REVIEWER_MODEL: Final[str] = "antigravity:claude-sonnet-5-5-medium"
_VAULT_TIMEOUT_SEC: Final[int] = 15
_MAX_TOML_BYTES: Final[int] = 262_144

_FAMILY_ENV_VARS: Final[Mapping[ModelFamily, tuple[str, ...]]] = MappingProxyType(
    {
        ModelFamily.GOOGLE: ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        ModelFamily.ANTHROPIC: ("ANTHROPIC_API_KEY",),
        ModelFamily.OPENAI: ("OPENAI_API_KEY",),
    }
)
_DEFAULT_PREFIX_BY_FAMILY: Final[Mapping[ModelFamily, str]] = MappingProxyType(
    {
        ModelFamily.GOOGLE: "google",
        ModelFamily.ANTHROPIC: "anthropic",
        ModelFamily.OPENAI: "openai",
    }
)

type EnvLookupMap = Annotated[Mapping[IdentifierStr, BoundedText], Field(max_length=4096)]
type GuardedSecretStr = Annotated[SecretStr, InstanceGuard(SecretStr)]
type VaultSecretFetcherFn = Callable[[SecretUriRef], SecretStr]


@dataclass(frozen=True)
class LensRuntimeContext:
    """Immutable dependency and configuration context for runtime lens model instantiation."""

    suite_config: ReviewerSuiteConfig | None = None
    workspace_root: Path | None = None
    user_config_path: Path | None = None
    env_lookup: Mapping[str, str] | None = None
    vault_fetcher: VaultSecretFetcherFn | None = None
    agy_runner: AgyRunnerFn | None = None
    timeout_sec: int = 120


type GuardedLensRuntimeContext = Annotated[
    LensRuntimeContext,
    InstanceGuard(LensRuntimeContext),
]


def _extract_nested_provider_uri(
    doc: Mapping[str, object],
    path_keys: tuple[str, ...],
    family_name: str,
) -> str | None:
    cursor: object = doc
    for key in path_keys:
        if not isinstance(cursor, Mapping):
            return None
        cursor = cursor.get(key)
    if not isinstance(cursor, Mapping):
        return None
    raw_val = cursor.get(family_name)
    if isinstance(raw_val, str) and raw_val.strip():
        candidate = raw_val.strip()
        parse_secret_uri(candidate)
        return candidate
    return None


def _read_toml_file(file_path: Path) -> Mapping[str, object] | None:
    try:
        resolved = file_path.resolve()
    except OSError, ValueError:
        return None
    if not resolved.is_file():
        return None
    try:
        contained = ContainedPath.from_parts(resolved.parent, resolved.name)
        raw_toml = read_bounded_text(contained, max_bytes=_MAX_TOML_BYTES)
        parsed: dict[str, object] = tomllib.loads(raw_toml)
    except OSError, ValueError, tomllib.TOMLDecodeError:
        return None
    return parsed


def _candidate_user_jezz_configs(explicit_path: Path | None) -> tuple[Path, ...]:
    if explicit_path is not None:
        return (explicit_path,)
    try:
        home_dir = Path.home()
    except OSError, RuntimeError:
        return ()
    candidates: list[Path] = []
    if sys.platform == "darwin":
        candidates.append(
            home_dir.joinpath("Library", "Application Support", "jezz", "config.toml")
        )
    xdg_raw = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg_raw:
        candidates.append(Path(xdg_raw).joinpath("jezz", "config.toml"))
    candidates.append(home_dir.joinpath(".config", "jezz", "config.toml"))
    return tuple(candidates)


def _discover_workspace_toml_uri(workspace_root: Path | None, family: ModelFamily) -> str | None:
    if workspace_root is None:
        return None
    pyproject_doc = _read_toml_file(workspace_root.joinpath("pyproject.toml"))
    if pyproject_doc is None:
        return None
    for path_keys in (
        ("tool", "assayer", "secrets", "providers"),
        ("tool", "jezz", "secrets", "providers"),
    ):
        found = _extract_nested_provider_uri(pyproject_doc, path_keys, family.value)
        if found is not None:
            return found
    return None


def _discover_user_toml_uri(explicit_path: Path | None, family: ModelFamily) -> str | None:
    for candidate_path in _candidate_user_jezz_configs(explicit_path):
        doc = _read_toml_file(candidate_path)
        if doc is None:
            continue
        found = _extract_nested_provider_uri(doc, ("secrets", "providers"), family.value)
        if found is not None:
            return found
    return None


@validate_call(config=CALL_CONFIG, validate_return=True)
def discover_provider_secret_uri(
    family: ModelFamily,
    *,
    suite_config: ReviewerSuiteConfig | None = None,
    workspace_root: Path | None = None,
    user_config_path: Path | None = None,
    env_lookup: EnvLookupMap | None = None,
) -> ShortText | None:
    """Resolve non-plaintext credential URI via suite_config -> pyproject -> jezz config -> env."""
    if family == ModelFamily.ANTIGRAVITY:
        return None
    if suite_config is not None and family in suite_config.credential_uris:
        explicit_uri = suite_config.credential_uris[family]
        parse_secret_uri(explicit_uri)
        return explicit_uri
    ws_uri = _discover_workspace_toml_uri(workspace_root, family)
    if ws_uri is not None:
        return ws_uri
    user_uri = _discover_user_toml_uri(user_config_path, family)
    if user_uri is not None:
        return user_uri
    env_source: Mapping[str, str] = os.environ if env_lookup is None else env_lookup
    for env_var in _FAMILY_ENV_VARS.get(family, ()):
        if env_source.get(env_var, "").strip():
            return f"env://{env_var}"
    return None


def _build_vault_cli_argv(ref: SecretUriRef) -> tuple[str, ...]:
    if ref.scheme == "pass":
        return ("pass-cli", "item", "view", ref.uri)
    if ref.scheme == "op":
        return ("op", "read", ref.uri)
    return (
        "security",
        "find-generic-password",
        "-s",
        ref.segments[0],
        "-a",
        ref.segments[1],
        "-w",
    )


def _fetch_vault_cli_secret(ref: SecretUriRef) -> SecretStr:
    clean_env = scrub_probe_environment()
    proc = subprocess.run(
        _build_vault_cli_argv(ref),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=_VAULT_TIMEOUT_SEC,
        check=False,
    )
    if proc.returncode != 0:
        msg = f"Vault CLI failed resolving '{ref.scheme}://' credential (exit {proc.returncode})."
        raise RuntimeError(msg)
    first_line = proc.stdout.splitlines()[0].strip() if proc.stdout else ""
    if not first_line:
        msg = f"Vault CLI returned empty secret for '{ref.scheme}://' credential."
        raise RuntimeError(msg)
    return SecretStr(first_line)


@validate_call(config=CALL_CONFIG, validate_return=True)
def resolve_provider_secret(
    secret_uri: ShortText,
    *,
    env_lookup: EnvLookupMap | None = None,
    vault_fetcher: VaultSecretFetcherFn | None = None,
) -> GuardedSecretStr:
    """Resolve an env://, pass://, op://, or keychain:// URI into an in-memory SecretStr."""
    ref = parse_secret_uri(secret_uri)
    if ref.scheme == "env":
        var_name = ref.segments[0]
        source: Mapping[str, str] = os.environ if env_lookup is None else env_lookup
        raw_val = source.get(var_name, "").strip()
        if not raw_val:
            msg = f"Environment variable '{var_name}' referenced by '{ref.uri}' is unset or empty."
            raise RuntimeError(msg)
        return SecretStr(raw_val)
    if vault_fetcher is not None:
        resolved = vault_fetcher(ref)
        if not resolved.get_secret_value().strip():
            msg = f"Injected vault_fetcher returned empty secret for '{ref.uri}'."
            raise RuntimeError(msg)
        return resolved
    return _fetch_vault_cli_secret(ref)


def _normalize_vendor_model_spec(model_id: str, family: ModelFamily) -> str:
    if ":" not in model_id:
        prefix = _DEFAULT_PREFIX_BY_FAMILY.get(family, family.value)
        return f"{prefix}:{model_id}"
    raw_prefix, slug = model_id.split(":", maxsplit=1)
    if raw_prefix.lower() == "gemini":
        return f"google:{slug}"
    return f"{raw_prefix.lower()}:{slug}"


def _build_authenticated_vendor_model(
    model_id: str,
    family: ModelFamily,
    api_key: SecretStr,
) -> Model:
    norm_spec = _normalize_vendor_model_spec(model_id, family)
    if family == ModelFamily.GOOGLE:
        from pydantic_ai.providers.google import GoogleProvider

        return infer_model(
            norm_spec,
            provider_factory=lambda _: GoogleProvider(api_key=api_key.get_secret_value()),
        )
    if family == ModelFamily.ANTHROPIC:
        from pydantic_ai.providers.anthropic import AnthropicProvider

        return infer_model(
            norm_spec,
            provider_factory=lambda _: AnthropicProvider(api_key=api_key.get_secret_value()),
        )
    if family == ModelFamily.OPENAI:
        from pydantic_ai.providers.openai import OpenAIProvider

        return infer_model(
            norm_spec,
            provider_factory=lambda _: OpenAIProvider(api_key=api_key.get_secret_value()),
        )
    msg = f"Unsupported vendor family '{family.value}' for API-key injection on '{model_id}'."
    raise UserError(msg)


@validate_call(config=CALL_CONFIG, validate_return=True)
def resolve_runtime_lens_model(
    lens: ReviewLensKind,
    model_id: IdentifierStr,
    *,
    context: GuardedLensRuntimeContext | None = None,
) -> GuardedPydanticModel | IdentifierStr:
    """Instantiate an authenticated Pydantic-AI Model without mutating global os.environ."""
    _ = lens
    ctx = context if context is not None else LensRuntimeContext()
    clamped_timeout: ClampedTimeoutSec = clamp_probe_timeout_sec(ctx.timeout_sec)
    if model_id.lower().startswith(f"{AGY_PROVIDER_PREFIX}:"):
        return build_antigravity_model(
            model_id,
            runner=ctx.agy_runner,
            timeout_sec=clamped_timeout,
        )
    family = classify_model_family(model_id)
    uri = discover_provider_secret_uri(
        family,
        suite_config=ctx.suite_config,
        workspace_root=ctx.workspace_root,
        user_config_path=ctx.user_config_path,
        env_lookup=ctx.env_lookup,
    )
    if uri is None:
        return model_id
    secret = resolve_provider_secret(
        uri,
        env_lookup=ctx.env_lookup,
        vault_fetcher=ctx.vault_fetcher,
    )
    return _build_authenticated_vendor_model(model_id, family, secret)
