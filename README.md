# `assayer` — Witness-Gated Adversarial Code Review & Envelope Falsification Agent

**`assayer`** is a standalone **Python 3.14+** adversarial code review engine governed by the **Jezz Software Building Code (`JBC` Edition 1.3)** and **Permit-and-Contract Engineering (`PCE`)**. Rather than emitting unverified stylistic prose, `assayer` evaluates target repositories across four orthogonal outside-the-envelope lenses, executes synthesized polyglot counterexample probes inside detached credential-scrubbed `TemporaryDirectory` snapshots, prunes hallucinated findings that fail to reproduce, guarantees target-checkout SHA-256 immutability, and requires a whole-class `DomainInvariant` closure specification on every blocking defect.

## Four Orthogonal Adversarial Lenses

1. **`gate_and_allowlist_redteam`** — Probes security gates, command/path allowlists, PreToolUse hooks, symlink/traversal containment, wrapper binaries, and credential-URI boundaries.
2. **`semantic_and_solver_divergence`** — Hunts mismatches between static annotations, Pydantic validators, `@icontract` contracts, Z3/SMT translations, vacuous tautologies, and runtime execution.
3. **`fault_and_fallback_envelope`** — Stresses timeout/cancellation deadlines, partial state rollback, loop/stream memory ceilings, and degraded-transport fallback paths.
4. **`claim_and_oracle_integrity`** — Audits `README`, CLI flag, docstring, charter invariant, and test-oracle fidelity (`VERIFIED_CLAIM_MISMATCH`).

## Compartment Topology (`blueprint.json` LVS-Verified)

- **`src/assayer/domain/`** — Closed Pydantic models (`CounterexampleProbe`, `WitnessExecutionReceipt`, `WholeClassClosureSpec`, `VerifiedReviewFinding`, `AdversarialReviewReport`, `ReviewerSuiteConfig`), cross-family epistemic routing (`antigravity`, `anthropic`, `google`, `openai`), and Z3-proved arithmetic/veto kernel (`clamp_probe_timeout_sec`, `compute_confidence_bps`, `resolve_review_decision_code`).
- **`src/assayer/sandbox/`** — Ephemeral snapshot replication (`materialize_ephemeral_snapshot`), composite working-tree + `.git/index` SHA-256 attestation (`verify_target_immutability`), and secret-scrubbed polyglot probe runner (`execute_counterexample_probe`).
- **`src/assayer/lenses/`** — Orthogonal prompt builders, schema-locked Pydantic-AI specialist builders (`build_lens_agent`), zero-credential Antigravity CLI (`antigravity:<slug>` via `agy --print`) and vault-backed (`pass://`, `keychain://`, `op://`, `env://` + user `jezz/config.toml`) runtime model resolution (`resolve_runtime_lens_model`), and parallel `asyncio.TaskGroup` orchestrator (`run_adversarial_review`).
- **`src/assayer/gateway/`** — Dry-run-by-default HTTPS REST v3 GitHub PR review publisher (`publish_github_pr_review`), stream-injected CLI (`run_assayer_cli`), workspace-jailed `stdio` MCP server (`build_assayer_mcp_server`), portable Antigravity plugin installer (`install_assayer_plugin`), and governance artifact sealer (`seal_assayer_workspace`).

## CLI & MCP Usage

```bash
# Run 4-lens witness-gated adversarial review (defaults to zero-credential antigravity:claude-sonnet-5-5-medium against google:gemini-3.8-flash)
uv run assayer review --root . --label futileandstupid/assayer --format markdown

# Review non-Google authored code with Gemini (auto-resolves pass://, keychain://, op://, or env:// from pyproject.toml or user jezz/config.toml)
uv run assayer review --root . --author-model antigravity:claude-sonnet-5-5-medium --reviewer-model google:gemini-3.8-flash --format markdown

# Plan a dry-run GitHub REST v3 PR review (0 network calls unless --apply is passed)
uv run assayer pr --report report.json --repo futileandstupid/assayer --pr 1 --sha deadbeef --author dev --bot assayer-bot

# Launch workspace-jailed read-only stdio MCP server
uv run assayer mcp --root .

# Install portable .agents/plugins/assayer bundle (zero hardcoded host paths)
uv run assayer init-plugin --root .

# Compute composite workspace + blueprint.json + dossier.json SHA-256 seal
uv run assayer seal --root .
```

## Statutory Verification Gates

```bash
uv run ruff check .
uv run mypy .
uv run pytest
uvx --from git+https://github.com/futileandstupid/jezz@v0.9.0 jezz inspect .
uvx --from git+https://github.com/futileandstupid/jezz@v0.9.0 jezz prove . --require-deductive
uvx --from git+https://github.com/futileandstupid/jezz@v0.9.0 jezz blueprint . --verify-target blueprint.json
uvx --from git+https://github.com/futileandstupid/jezz@v0.9.0 jezz audit dossier.json
```
