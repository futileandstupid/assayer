# Project Instructions — `assayer` (JBC Edition 1.3 & PCE)

## Methodology & Architecture
- Govern all engineering work via **Permit-and-Contract Engineering (`PCE`)** and **Jezz Software Building Code (`JBC` Edition 1.3)** anchored to [`charter.json`](charter.json). Express requirements strictly as falsifiable `DomainInvariant`s and disjoint `ModuleWriteScope`s.
- Maintain acyclic four-compartment isolation enforced by [`blueprint.json`](blueprint.json) Layout-vs-Schematic (`LVS`):
  - **`src/assayer/domain/`** — Closed Pydantic ontology (`STRICT_FROZEN_CONFIG`: `extra="forbid"`, `frozen=True`, `strict=True`, `allow_inf_nan=False`), `@validate_call` runtime circuit breakers, cross-family epistemic model routing, and Z3-proved `@icontract` timeout/confidence/veto kernel.
  - **`src/assayer/sandbox/`** — Detached `TemporaryDirectory` working-tree snapshot materialization, SHA-256 working-tree and Git-index immutability verification, and credential-scrubbed polyglot counterexample probe execution across Python, TypeScript, Rust, and Go.
  - **`src/assayer/lenses/`** — Four orthogonal outside-the-envelope Pydantic-AI specialist lenses fanned out via `asyncio.TaskGroup` with automatic non-reproducing false-positive pruning and `(rel_path, symbol, attack_equivalence_class)` deduplication.
  - **`src/assayer/gateway/`** — Dry-run-by-default HTTPS REST v3 GitHub Pull Request review adapter (`env://`, `pass://`, `op://`, `keychain://` secret URIs and bot-identity separation), stream-injected CLI, workspace-jailed `stdio` MCP server, portable Antigravity plugin installer, and workspace sealer.
- Never hardcode host filesystem paths (`JBC-SEC-006`). Compute paths dynamically via `Path(__file__).resolve()`, `importlib.resources`, `tmp_path`, or `ContainedPath.from_parts(...)`.

## Statutory Verification Commands
- **Native Lint, Strict Types, & Hypothesis Suite:**
  `uv run ruff check . && uv run mypy . && uv run pytest`
- **JBC Edition 1.3 Static Inspection:**
  `uvx --from git+https://github.com/futileandstupid/jezz@v0.9.0 jezz inspect .`
- **Z3 Deductive Contract Proof Discharge:**
  `uvx --from git+https://github.com/futileandstupid/jezz@v0.9.0 jezz prove . --require-deductive`
- **Blueprint CAD & LVS Equivalence Gate:**
  `uvx --from git+https://github.com/futileandstupid/jezz@v0.9.0 jezz blueprint . --verify-target blueprint.json`
- **PCE Engineering Dossier Occupancy Audit:**
  `uvx --from git+https://github.com/futileandstupid/jezz@v0.9.0 jezz audit dossier.json`
