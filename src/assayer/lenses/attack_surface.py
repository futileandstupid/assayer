"""Deterministic static Python AST Attack-Surface Ledger and artifact exclusion filters."""

import ast
import os
from pathlib import Path, PurePosixPath
from typing import Final

from pydantic import validate_call

from assayer.domain import (
    CALL_CONFIG,
    BudgetExceededError,
    ContainedPath,
    LoopBudget,
    SafeRelPathStr,
    SourceCodeText,
    read_bounded_text,
)

SKIPPED_SNAPSHOT_DIRS: Final[frozenset[str]] = frozenset(
    {
        ".assayer_probes",
        ".git",
        ".hypothesis",
        ".idea",
        ".jezz",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "dist",
        "node_modules",
        "target",
    }
)
_EXCLUDED_GENERATED_FILENAMES: Final[frozenset[str]] = frozenset(
    {
        "Cargo.lock",
        "blueprint.json",
        "dossier.json",
        "go.sum",
        "package-lock.json",
        "pnpm-lock.yaml",
        "poetry.lock",
        "uv.lock",
        "yarn.lock",
    }
)
_CONSTANT_SUFFIXES: Final[tuple[str, ...]] = (
    "_ALLOWLIST",
    "_BLOCKLIST",
    "_DENYLIST",
    "_KEYS",
    "_RE",
    "_REGEX",
    "_TOKENS",
)
_CONSTANT_PREFIXES: Final[tuple[str, ...]] = ("ALLOWED_", "DENIED_")
_ICONTRACT_DECORATOR_TOKENS: Final[frozenset[str]] = frozenset(
    {"ensure", "icontract", "invariant", "require"}
)
_PER_AST_FILE_BYTES: Final[int] = 262_144
_MAX_WALK_STEPS: Final[int] = 200_000
_MAX_AST_NODES: Final[int] = 250_000
_MAX_LEDGER_CHARS: Final[int] = 24_576


@validate_call(config=CALL_CONFIG, validate_return=True)
def is_excluded_review_relpath(
    rel_posix: SafeRelPathStr,
    *,
    include_harness: bool = False,
) -> bool:
    """Return True when rel_posix is a generated machine artifact, lockfile, or excluded harness."""
    posix = PurePosixPath(rel_posix)
    if posix.name in _EXCLUDED_GENERATED_FILENAMES:
        return True
    parts = posix.parts
    if parts and parts[0] == "mandates" and posix.name.lower().endswith(".json"):
        return True
    return not include_harness and (
        rel_posix == ".agents/plugins/jezz" or rel_posix.startswith(".agents/plugins/jezz/")
    )


def _has_icontract_decorator(func_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in func_node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name) and target.id in _ICONTRACT_DECORATOR_TOKENS:
            return True
        if isinstance(target, ast.Attribute) and (
            target.attr in _ICONTRACT_DECORATOR_TOKENS
            or (isinstance(target.value, ast.Name) and target.value.id == "icontract")
        ):
            return True
    return False


def _collect_class_unproved_methods(
    rel_posix: str,
    cls_node: ast.ClassDef,
) -> list[tuple[str, int, str]]:
    return [
        (rel_posix, member.lineno, f"{cls_node.name}.{member.name}")
        for member in cls_node.body
        if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef)
        and not member.name.startswith("_")
        and not _has_icontract_decorator(member)
    ]


def _collect_unproved_callables(
    rel_posix: str,
    tree: ast.Module,
) -> list[tuple[str, int, str]]:
    found: list[tuple[str, int, str]] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            if not stmt.name.startswith("_") and not _has_icontract_decorator(stmt):
                found.append((rel_posix, stmt.lineno, stmt.name))
        elif isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
            found.extend(_collect_class_unproved_methods(rel_posix, stmt))
    return found


def _extract_argparse_call(
    rel_posix: str,
    node: ast.Call,
) -> tuple[str, int, str] | None:
    if not isinstance(node.func, ast.Attribute):
        return None
    if node.func.attr not in {"add_argument", "add_parser"}:
        return None
    literals = [
        arg.value
        for arg in node.args
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
    ]
    if not literals:
        return None
    joined = ", ".join(literals)
    return (rel_posix, node.lineno, f"{node.func.attr}({joined})")


def _format_except_type(type_node: ast.expr | None) -> str:
    if type_node is None:
        return "<bare-except>"
    if isinstance(type_node, ast.Tuple):
        parts = [ast.unparse(elt) for elt in type_node.elts]
        return f"({', '.join(parts)})"
    return ast.unparse(type_node)


def _walk_argparse_and_exceptions(
    rel_posix: str,
    tree: ast.Module,
) -> tuple[list[tuple[str, int, str]], list[tuple[str, int, str]]]:
    cli_entries: list[tuple[str, int, str]] = []
    except_entries: list[tuple[str, int, str]] = []
    node_budget = LoopBudget(_MAX_AST_NODES)
    for node in ast.walk(tree):
        node_budget.tick()
        if isinstance(node, ast.Call):
            parsed = _extract_argparse_call(rel_posix, node)
            if parsed is not None:
                cli_entries.append(parsed)
        elif isinstance(node, ast.Try | ast.TryStar):
            for handler in node.handlers:
                label = _format_except_type(handler.type)
                except_entries.append((rel_posix, handler.lineno, f"except {label}"))
    return cli_entries, except_entries


def _is_re_compile_call(value_node: ast.expr | None) -> bool:
    if not isinstance(value_node, ast.Call):
        return False
    func = value_node.func
    return (
        isinstance(func, ast.Attribute)
        and func.attr == "compile"
        and isinstance(func.value, ast.Name)
        and func.value.id == "re"
    )


def _matches_security_constant_name(name: str, value_node: ast.expr | None) -> bool:
    upper = name.lstrip("_").upper()
    raw_upper = name.upper()
    if raw_upper.endswith(_CONSTANT_SUFFIXES) or upper.startswith(_CONSTANT_PREFIXES):
        return True
    return _is_re_compile_call(value_node)


def _collect_security_constants(
    rel_posix: str,
    tree: ast.Module,
) -> list[tuple[str, int, str]]:
    found: list[tuple[str, int, str]] = []
    for stmt in tree.body:
        targets: list[str] = []
        val_node: ast.expr | None = None
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            val_node = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            targets = [stmt.target.id]
            val_node = stmt.value
        if val_node is None:
            continue
        for name in targets:
            if _matches_security_constant_name(name, val_node):
                preview = " ".join(ast.unparse(val_node).split())[:120]
                found.append((rel_posix, stmt.lineno, f"{name} = {preview}"))
    return found


def _classify_ledger_py_file(
    resolved_root: Path,
    full_path: Path,
    *,
    include_harness: bool,
) -> tuple[str, bool] | None:
    if full_path.is_symlink() or full_path.suffix.lower() != ".py":
        return None
    rel_posix = full_path.relative_to(resolved_root).as_posix()
    if is_excluded_review_relpath(rel_posix, include_harness=include_harness):
        return None
    parts = PurePosixPath(rel_posix).parts
    is_test = parts[0] in {"test", "tests"} or full_path.name.startswith("test_")
    return rel_posix, is_test


def _discover_ledger_python_paths(resolved_root: Path, *, include_harness: bool) -> list[str]:
    walk_budget = LoopBudget(_MAX_WALK_STEPS)
    prod_paths: list[str] = []
    test_paths: list[str] = []
    for dirpath, dirnames, filenames in os.walk(resolved_root, topdown=True, followlinks=False):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIPPED_SNAPSHOT_DIRS)
        current_dir = Path(dirpath)
        for filename in sorted(filenames):
            walk_budget.tick()
            classified = _classify_ledger_py_file(
                resolved_root,
                current_dir.joinpath(filename),
                include_harness=include_harness,
            )
            if classified is None:
                continue
            target_list = test_paths if classified[1] else prod_paths
            target_list.append(classified[0])
    return prod_paths if prod_paths else test_paths


def _parse_python_module(resolved_root: Path, rel_posix: str) -> ast.Module | None:
    contained = ContainedPath.from_parts(resolved_root, rel_posix)
    try:
        source = read_bounded_text(contained, max_bytes=_PER_AST_FILE_BYTES)
        return ast.parse(source, filename=rel_posix)
    except (BudgetExceededError, OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return None


def _render_ledger_section(title: str, items: list[tuple[str, int, str]]) -> str:
    unique_sorted = sorted(set(items))
    if not unique_sorted:
        return f"### {title}\n- (none)\n"
    rows = [f"- `{rel}:L{line}` `{detail}`" for rel, line, detail in unique_sorted]
    return f"### {title}\n" + "\n".join(rows) + "\n"


@validate_call(config=CALL_CONFIG, validate_return=True)
def build_static_attack_surface_ledger(
    snapshot_root: Path,
    *,
    include_harness: bool = False,
) -> SourceCodeText:
    """Extract canonical sorted AST ledger of callables, CLI flags, catches, and constants."""
    resolved_root = snapshot_root.resolve()
    if not resolved_root.exists() or not resolved_root.is_dir():
        msg = f"Snapshot root '{resolved_root}' does not exist or is not a directory."
        raise ValueError(msg)

    unproved: list[tuple[str, int, str]] = []
    cli_items: list[tuple[str, int, str]] = []
    catches: list[tuple[str, int, str]] = []
    constants: list[tuple[str, int, str]] = []

    for rel_posix in _discover_ledger_python_paths(resolved_root, include_harness=include_harness):
        tree = _parse_python_module(resolved_root, rel_posix)
        if tree is None:
            continue
        unproved.extend(_collect_unproved_callables(rel_posix, tree))
        file_cli, file_catches = _walk_argparse_and_exceptions(rel_posix, tree)
        cli_items.extend(file_cli)
        catches.extend(file_catches)
        constants.extend(_collect_security_constants(rel_posix, tree))

    rendered = "".join(
        (
            "## Static AST Attack-Surface Ledger\n",
            _render_ledger_section(
                "Public Callables Lacking `@icontract` (Runtime Boundary Obligations)",
                unproved,
            ),
            _render_ledger_section("Discovered `argparse` Subcommands & Flags", cli_items),
            _render_ledger_section("Caught Exception Tuples (`try` / `except`)", catches),
            _render_ledger_section(
                "Module-Level Regex, Allowlist, & Denylist Constants",
                constants,
            ),
        )
    )
    return rendered[:_MAX_LEDGER_CHARS]
