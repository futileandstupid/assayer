"""Dry-run-by-default HTTPS REST v3 GitHub Pull Request review publisher (INV-007)."""

import os
import subprocess
from collections.abc import Callable, Mapping
from typing import Annotated, Final, Self, TypedDict

import httpx
from pydantic import (
    BaseModel,
    Field,
    HttpUrl,
    SecretStr,
    TypeAdapter,
    model_validator,
    validate_call,
)

from assayer.domain import (
    CALL_CONFIG,
    STRICT_FROZEN_CONFIG,
    AdversarialReviewReport,
    BoundedText,
    ExitCodeInt,
    IdentifierStr,
    InstanceGuard,
    ReviewDecision,
    SecretUriRef,
    ShortText,
    SourceCodeText,
    parse_secret_uri,
)
from assayer.sandbox import scrub_probe_environment

_HTTP_TIMEOUT_SEC: Final[float] = 30.0
_VAULT_TIMEOUT_SEC: Final[int] = 15
_GITHUB_API_VERSION: Final[str] = "2022-11-28"
_HTTP_URL_ADAPTER: Final[TypeAdapter[HttpUrl]] = TypeAdapter(HttpUrl)

type EnvLookupMap = Annotated[Mapping[IdentifierStr, BoundedText], Field(max_length=4096)]
type GuardedSecretStr = Annotated[SecretStr, InstanceGuard(SecretStr)]
type GuardedTransport = Annotated[httpx.BaseTransport, InstanceGuard(httpx.BaseTransport)]
type VaultSecretResolverFn = Callable[[SecretUriRef], SecretStr]
type RepoSlugStr = Annotated[
    str,
    Field(min_length=3, max_length=256, pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$"),
]
type CommitShaStr = Annotated[
    str,
    Field(min_length=7, max_length=64, pattern=r"^[0-9a-fA-F]{7,64}$"),
]
type PullNumberInt = Annotated[int, Field(ge=1, le=10_000_000)]
type ReviewIdInt = Annotated[int, Field(ge=1, le=10_000_000_000)]


class _GitHubReviewResponseDict(TypedDict):
    id: int


_REVIEW_RESPONSE_ADAPTER: Final[TypeAdapter[_GitHubReviewResponseDict]] = TypeAdapter(
    _GitHubReviewResponseDict
)


class _GitHubReviewWirePayload(BaseModel):
    model_config = STRICT_FROZEN_CONFIG

    commit_id: CommitShaStr
    event: IdentifierStr
    body: SourceCodeText


def _validate_https_url(raw_url: str) -> HttpUrl:
    parsed = _HTTP_URL_ADAPTER.validate_python(raw_url)
    if parsed.scheme != "https":
        msg = f"GitHub REST v3 endpoint '{raw_url}' must enforce HTTPS transport."
        raise ValueError(msg)
    return parsed


class GitHubPrReviewRequest(BaseModel):
    """Closed configuration for dry-run or live HTTPS REST v3 GitHub PR review publication."""

    model_config = STRICT_FROZEN_CONFIG

    repo_slug: RepoSlugStr
    pull_number: PullNumberInt
    commit_sha: CommitShaStr
    bot_token_uri: ShortText = "env://ASSAYER_GITHUB_BOT_TOKEN"
    pr_author_login: IdentifierStr
    bot_login: IdentifierStr
    api_base_url: ShortText = "https://api.github.com"

    def _verify_pr_request(self) -> Self:
        parse_secret_uri(self.bot_token_uri)
        _validate_https_url(self.api_base_url)
        if self.pr_author_login.strip().lower() == self.bot_login.strip().lower():
            msg = (
                f"Bot reviewer identity '{self.bot_login}' must be distinct from "
                f"PR author '{self.pr_author_login}'."
            )
            raise ValueError(msg)
        return self

    _check_request = model_validator(mode="after")(_verify_pr_request)


class GitHubPrReviewReceipt(BaseModel):
    """Deterministic receipt emitted by dry-run or live GitHub PR review publication."""

    model_config = STRICT_FROZEN_CONFIG

    applied: bool
    endpoint_url: ShortText
    event: ReviewDecision
    http_status: ExitCodeInt | None = None
    review_id: ReviewIdInt | None = None
    body_markdown: SourceCodeText


def _build_vault_cli_argv(ref: SecretUriRef) -> tuple[str, ...]:
    canonical_uri = f"{ref.scheme}://{'/'.join(ref.segments)}"
    if ref.scheme == "pass":
        return ("pass-cli", "item", "view", canonical_uri)
    if ref.scheme == "op":
        return ("op", "read", canonical_uri)
    return (
        "security",
        "find-generic-password",
        "-s",
        ref.segments[0],
        "-a",
        ref.segments[1],
        "-w",
    )


def _run_vault_cli_secret_fetch(ref: SecretUriRef) -> SecretStr:
    clean_env = scrub_probe_environment()
    argv = _build_vault_cli_argv(ref)
    proc = subprocess.run(
        argv,
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=_VAULT_TIMEOUT_SEC,
        check=False,
    )
    if proc.returncode != 0:
        msg = f"Vault CLI failed resolving '{ref.scheme}://' reference (exit {proc.returncode})."
        raise RuntimeError(msg)
    first_line = proc.stdout.splitlines()[0].strip() if proc.stdout else ""
    if not first_line:
        msg = f"Vault CLI returned empty secret for '{ref.scheme}://' reference."
        raise RuntimeError(msg)
    return SecretStr(first_line)


@validate_call(config=CALL_CONFIG, validate_return=True)
def resolve_secret_uri_value(
    secret_uri: ShortText,
    *,
    env_lookup: EnvLookupMap | None = None,
    vault_resolver: VaultSecretResolverFn | None = None,
) -> GuardedSecretStr:
    """Resolve an allowed env/pass/op/keychain URI into an opaque SecretStr credential."""
    ref = parse_secret_uri(secret_uri)
    if ref.scheme == "env":
        var_name = ref.segments[0]
        source = os.environ if env_lookup is None else env_lookup
        raw_val = source.get(var_name, "").strip()
        if not raw_val:
            msg = f"Environment variable '{var_name}' referenced by '{ref.uri}' is unset or empty."
            raise RuntimeError(msg)
        return SecretStr(raw_val)
    if vault_resolver is not None:
        resolved = vault_resolver(ref)
        if not resolved.get_secret_value().strip():
            msg = f"Injected vault_resolver returned empty secret for '{ref.uri}'."
            raise RuntimeError(msg)
        return resolved
    return _run_vault_cli_secret_fetch(ref)


def _build_validated_reviews_url(request: GitHubPrReviewRequest) -> HttpUrl:
    base = request.api_base_url.rstrip("/")
    raw = f"{base}/repos/{request.repo_slug}/pulls/{request.pull_number}/reviews"
    return _validate_https_url(raw)


def _post_live_github_review(
    validated_url: HttpUrl,
    payload: _GitHubReviewWirePayload,
    bot_secret: SecretStr,
    transport: httpx.BaseTransport | None,
) -> tuple[int, int]:
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {bot_secret.get_secret_value()}",
        "X-GitHub-Api-Version": _GITHUB_API_VERSION,
    }
    target_url = httpx.URL(str(validated_url))
    with httpx.Client(transport=transport, timeout=_HTTP_TIMEOUT_SEC) as client:
        response = client.post(
            target_url,
            json=payload.model_dump(mode="json"),
            headers=headers,
        )
    if response.status_code < 200 or response.status_code >= 300:
        msg = f"GitHub REST v3 PR review POST failed with HTTP status {response.status_code}."
        raise RuntimeError(msg)
    parsed = _REVIEW_RESPONSE_ADAPTER.validate_json(response.text)
    return response.status_code, parsed["id"]


@validate_call(config=CALL_CONFIG, validate_return=True)
def publish_github_pr_review(
    report: AdversarialReviewReport,
    request: GitHubPrReviewRequest,
    *,
    apply: bool = False,
    transport: GuardedTransport | None = None,
    env_lookup: EnvLookupMap | None = None,
    vault_resolver: VaultSecretResolverFn | None = None,
) -> GitHubPrReviewReceipt:
    """Emit a dry-run PR review receipt by default, or POST over HTTPS REST v3 iff apply=True."""
    validated_url = _build_validated_reviews_url(request)
    endpoint_str = str(validated_url)
    body_md = report.to_markdown()
    if not apply:
        return GitHubPrReviewReceipt(
            applied=False,
            endpoint_url=endpoint_str,
            event=report.decision,
            http_status=None,
            review_id=None,
            body_markdown=body_md,
        )
    bot_secret = resolve_secret_uri_value(
        request.bot_token_uri,
        env_lookup=env_lookup,
        vault_resolver=vault_resolver,
    )
    wire_payload = _GitHubReviewWirePayload(
        commit_id=request.commit_sha,
        event=report.decision.value,
        body=body_md,
    )
    status_code, review_id = _post_live_github_review(
        validated_url,
        wire_payload,
        bot_secret,
        transport,
    )
    return GitHubPrReviewReceipt(
        applied=True,
        endpoint_url=endpoint_str,
        event=report.decision,
        http_status=status_code,
        review_id=review_id,
        body_markdown=body_md,
    )
