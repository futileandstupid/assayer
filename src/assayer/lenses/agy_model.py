"""Zero-credential Antigravity CLI (agy --print) Pydantic-AI Model adapter (antigravity:<slug>)."""

import asyncio
import contextlib
import json
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Annotated, Final

from pydantic import BaseModel, TypeAdapter, ValidationError, validate_call
from pydantic_ai.exceptions import ModelHTTPError, UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    RetryFeedbackPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RequestUsage

from assayer.domain import (
    CALL_CONFIG,
    STRICT_FROZEN_CONFIG,
    BoundedText,
    ClampedTimeoutSec,
    IdentifierStr,
    InstanceGuard,
    LoopBudget,
    ProbeCount,
    SourceCodeText,
    clamp_probe_timeout_sec,
)

AGY_PROVIDER_PREFIX: Final[str] = "antigravity"
_MAX_PROMPT_CHARS: Final[int] = 500_000
_MAX_DECODED_CHARS: Final[int] = 524_288

_TURN_PROTOCOL_BANNER: Final[str] = (
    "CRITICAL HARNESS CONTRACT:\n"
    "1. You are executing as a structured JSON model backend inside an external "
    "Pydantic AI graph.\n"
    "2. NEVER invoke any built-in Antigravity host tools (do NOT call read_file, edit_file, "
    "write_file, run_command, grep_search, find_by_name, browser tools, or subagents).\n"
    "3. Respond IMMEDIATELY in plain text with ONLY one raw JSON object (no prose, no markdown "
    "fences) calling the declared FINAL_OUTPUT_TOOL below:\n"
    '{"tool_calls": [{"tool_name": "<declared_tool_name>", "args": {<json_arguments>}}]}'
)
_CONTINUATION_REMINDER: Final[str] = (
    "REMINDER: Do NOT invoke built-in Antigravity host tools. Reply ONLY with one raw JSON "
    'object: {"tool_calls": [{"tool_name": "<declared_tool_name>", "args": {...}}]}'
)

type _JsonScalar = str | int | float | bool | None
type _JsonValue = _JsonScalar | list["_JsonValue"] | dict[str, "_JsonValue"]

_AGY_ENVELOPE_ADAPTER: Final[TypeAdapter[dict[str, _JsonValue]]] = TypeAdapter(
    dict[str, _JsonValue]
)


class AgyTurnResult(BaseModel):
    """Normalized stdout and token telemetry returned by one atomic agy --print turn."""

    model_config = STRICT_FROZEN_CONFIG

    conversation_id: BoundedText = ""
    response_text: SourceCodeText
    input_tokens: ProbeCount = 0
    output_tokens: ProbeCount = 0
    cache_read_tokens: ProbeCount = 0


type AgyRunnerFn = Callable[
    [IdentifierStr, SourceCodeText, ClampedTimeoutSec],
    Awaitable[AgyTurnResult],
]
type GuardedPydanticModel = Annotated[Model, InstanceGuard(Model)]


def _has_unsafe_slug_chars(slug: str) -> bool:
    if not slug or slug != slug.strip() or slug.startswith("-"):
        return True
    return any(ord(ch) <= 32 or ord(ch) == 127 for ch in slug)


@validate_call(config=CALL_CONFIG, validate_return=True)
def parse_antigravity_model_id(model_name: IdentifierStr) -> IdentifierStr:
    """Extract and validate the agy CLI model slug from antigravity:<slug>."""
    prefix = f"{AGY_PROVIDER_PREFIX}:"
    slug = model_name.removeprefix(prefix) if model_name.startswith(prefix) else model_name
    if _has_unsafe_slug_chars(slug):
        msg = f"Invalid Antigravity CLI model identifier '{model_name}'."
        raise UserError(msg)
    return slug


def _extract_nonneg_int(mapping: dict[str, _JsonValue], key: str) -> int:
    val = mapping.get(key, 0)
    if isinstance(val, int | float) and not isinstance(val, bool):
        return min(100_000, max(0, int(val)))
    return 0


def _find_json_envelope(raw_stdout: str) -> dict[str, _JsonValue] | None:
    lines = [ln.strip() for ln in raw_stdout.splitlines() if ln.strip()]
    line_budget = LoopBudget(max(8, len(lines) + 2))
    for line in reversed(lines):
        line_budget.tick()
        if not (line.startswith("{") and line.endswith("}")):
            continue
        try:
            return _AGY_ENVELOPE_ADAPTER.validate_json(line)
        except ValidationError:
            continue
    return None


def _decode_agy_stdout(raw_stdout: str, raw_stderr: str, model_slug: str) -> AgyTurnResult:
    payload = _find_json_envelope(raw_stdout)
    if payload is None:
        detail = (raw_stderr.strip() or raw_stdout.strip())[:320]
        raise ModelHTTPError(
            status_code=502,
            model_name=f"{AGY_PROVIDER_PREFIX}:{model_slug}",
            body=f"Antigravity CLI emitted no JSON result line: {detail}",
        )
    status = str(payload.get("status", ""))
    if status != "SUCCESS":
        err_msg = str(payload.get("error") or payload.get("response") or status)[:320]
        raise ModelHTTPError(
            status_code=502,
            model_name=f"{AGY_PROVIDER_PREFIX}:{model_slug}",
            body=f"Antigravity CLI status={status}: {err_msg}",
        )
    raw_usage = payload.get("usage")
    usage_map = raw_usage if isinstance(raw_usage, dict) else {}
    return AgyTurnResult(
        conversation_id=str(payload.get("conversation_id", ""))[:4096],
        response_text=str(payload.get("response", ""))[:_MAX_DECODED_CHARS],
        input_tokens=_extract_nonneg_int(usage_map, "input_tokens"),
        output_tokens=_extract_nonneg_int(usage_map, "output_tokens"),
        cache_read_tokens=_extract_nonneg_int(usage_map, "cache_read_tokens"),
    )


async def _kill_timed_out_process(proc: asyncio.subprocess.Process | None) -> None:
    if proc is None or proc.returncode is not None:
        return
    proc.kill()
    await proc.communicate()


async def _run_subprocess_agy_turn(
    agy_model: IdentifierStr,
    prompt: SourceCodeText,
    timeout_sec: ClampedTimeoutSec = 120,
) -> AgyTurnResult:
    """Execute agy --print inside an ephemeral TemporaryDirectory with watchdog timeout."""
    clamped_sec = clamp_probe_timeout_sec(timeout_sec)
    flags = (
        "--model",
        agy_model,
        "--disable-slash-commands",
        "--output-format",
        "json",
        "--print",
        prompt[:_MAX_PROMPT_CHARS],
    )
    proc: asyncio.subprocess.Process | None = None
    with tempfile.TemporaryDirectory(prefix="assayer-agy-") as isolated_cwd:
        try:
            async with asyncio.timeout(clamped_sec):
                proc = await asyncio.create_subprocess_exec(
                    "agy",
                    *flags,
                    cwd=isolated_cwd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out_bytes, err_bytes = await proc.communicate()
        except FileNotFoundError as exc:
            msg = "Antigravity CLI executable 'agy' was not found on PATH."
            raise UserError(msg) from exc
        except TimeoutError as exc:
            await _kill_timed_out_process(proc)
            msg = f"Antigravity CLI ('{agy_model}') timed out after {clamped_sec}s."
            raise TimeoutError(msg) from exc
    stdout_str = out_bytes[:_MAX_DECODED_CHARS].decode("utf-8", errors="replace")
    stderr_str = err_bytes[:_MAX_DECODED_CHARS].decode("utf-8", errors="replace")
    if proc.returncode != 0 and not stdout_str.strip():
        raise ModelHTTPError(
            status_code=502,
            model_name=f"{AGY_PROVIDER_PREFIX}:{agy_model}",
            body=f"agy exited with {proc.returncode}: {stderr_str.strip()[:320]}",
        )
    return _decode_agy_stdout(stdout_str, stderr_str, agy_model)


def _render_request_part(part: object) -> str:
    if isinstance(part, UserPromptPart):
        if isinstance(part.content, str):
            return f"[USER]\n{part.content}"
        if isinstance(part.content, Sequence):
            joined = "".join(item for item in part.content if isinstance(item, str))
            return f"[USER]\n{joined}"
        return f"[USER]\n{part.content}"
    if isinstance(part, ToolReturnPart):
        tag = "VALIDATOR_RETRY" if part.outcome == "retried" else "TOOL_RETURN"
        return f"[{tag} name={part.tool_name} id={part.tool_call_id}]\n{part.model_response_str()}"
    if isinstance(part, RetryFeedbackPart):
        return f"[VALIDATOR_RETRY target=output_validation]\n{part.model_response()}"
    return ""


def _render_message(msg: ModelMessage) -> str:
    if isinstance(msg, ModelRequest):
        chunks = [_render_request_part(part) for part in msg.parts]
    else:
        chunks = [
            (
                f"[ASSISTANT_TOOL_CALL name={part.tool_name}]\n{part.args_as_json_str()}"
                if isinstance(part, ToolCallPart)
                else (f"[ASSISTANT_TEXT]\n{part.content}" if isinstance(part, TextPart) else "")
            )
            for part in msg.parts
        ]
    return "\n\n".join(item for item in chunks if item)


def _collect_system_text(
    messages: Sequence[ModelMessage],
    params: ModelRequestParameters,
) -> str:
    blocks = [part.content for part in (params.instruction_parts or ()) if part.content]
    for msg in messages:
        if isinstance(msg, ModelRequest):
            blocks.extend(
                part.content
                for part in msg.parts
                if isinstance(part, SystemPromptPart) and part.content
            )
    return "\n\n".join(blocks)


def _format_tool_schema(tool: ToolDefinition, role_tag: str) -> str:
    schema_json = json.dumps(
        tool.parameters_json_schema,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    desc = tool.description.strip() if tool.description else "Structured output schema."
    return f"- {role_tag} `{tool.name}`: {desc}\n  JSON Schema: {schema_json}"


def _compose_agy_prompt(
    messages: Sequence[ModelMessage],
    params: ModelRequestParameters,
) -> str:
    instr_text = _collect_system_text(messages, params)
    tool_lines = [
        *(_format_tool_schema(fn_t, "WORKSPACE_TOOL") for fn_t in params.function_tools),
        *(_format_tool_schema(out_t, "FINAL_OUTPUT_TOOL") for out_t in params.output_tools),
    ]
    tools_text = (
        "\n".join(tool_lines)
        if tool_lines
        else 'No tools declared; respond with {"text": "<your response>"}.'
    )
    turn_body = "\n\n---\n\n".join(
        rendered for msg in messages if (rendered := _render_message(msg))
    )
    sections = [
        _TURN_PROTOCOL_BANNER,
        f"=== AGENT SYSTEM INSTRUCTIONS ===\n{instr_text}" if instr_text else "",
        f"=== DECLARED PYDANTIC AI TOOLS ===\n{tools_text}",
        f"=== CONVERSATION TRANSCRIPT ===\n{turn_body}",
        _CONTINUATION_REMINDER,
    ]
    return "\n\n".join(sec for sec in sections if sec)[:_MAX_PROMPT_CHARS]


def _strip_code_fence(raw_text: str) -> str:
    stripped = raw_text.strip()
    if not stripped.startswith("```"):
        return stripped
    first_nl = stripped.find("\n")
    if first_nl == -1:
        return stripped.strip("`").strip()
    inner = stripped[first_nl + 1 :]
    end_fence = inner.rfind("```")
    return (inner[:end_fence] if end_fence != -1 else inner).strip()


def _extract_json_dicts(raw_text: str) -> list[dict[str, _JsonValue]]:
    cleaned = _strip_code_fence(raw_text)
    decoder = json.JSONDecoder()
    budget = LoopBudget(2048)
    found: list[dict[str, _JsonValue]] = []
    cursor = 0
    while cursor < len(cleaned):
        budget.tick()
        brace_idx = cleaned.find("{", cursor)
        if brace_idx == -1:
            break
        try:
            parsed, end_idx = decoder.raw_decode(cleaned, brace_idx)
        except json.JSONDecodeError:
            cursor = brace_idx + 1
            continue
        if isinstance(parsed, dict):
            found.append(parsed)
        cursor = max(brace_idx + 1, end_idx)
    return found


def _coerce_tool_call(entry: dict[str, _JsonValue]) -> ToolCallPart | None:
    raw_name = entry.get("tool_name") or entry.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    raw_args = entry.get("args") if "args" in entry else entry.get("arguments", {})
    if isinstance(raw_args, dict | str):
        return ToolCallPart(tool_name=raw_name.strip(), args=raw_args)
    return ToolCallPart(tool_name=raw_name.strip(), args=json.dumps(raw_args))


def _matches_output_schema(parsed: dict[str, _JsonValue], out_tool: ToolDefinition) -> bool:
    schema = out_tool.parameters_json_schema
    props = schema.get("properties") if isinstance(schema, dict) else None
    return isinstance(props, dict) and bool(props) and any(key in props for key in parsed)


def _parts_from_candidate(
    parsed: dict[str, _JsonValue],
    params: ModelRequestParameters,
) -> list[ModelResponsePart] | None:
    raw_calls = parsed.get("tool_calls")
    if isinstance(raw_calls, list) and raw_calls:
        calls: list[ModelResponsePart] = [
            part
            for item in raw_calls
            if isinstance(item, dict) and (part := _coerce_tool_call(item)) is not None
        ]
        if calls:
            return calls
    single = _coerce_tool_call(parsed)
    if single is not None:
        return [single]
    if len(params.output_tools) == 1 and _matches_output_schema(parsed, params.output_tools[0]):
        return [ToolCallPart(tool_name=params.output_tools[0].name, args=parsed)]
    raw_txt = parsed.get("text")
    if isinstance(raw_txt, str) and params.allow_text_output and not params.output_tools:
        return [TextPart(content=raw_txt)]
    return None


def _parse_response_parts(
    raw_text: str,
    params: ModelRequestParameters,
) -> list[ModelResponsePart]:
    for parsed in reversed(_extract_json_dicts(raw_text)):
        matched = _parts_from_candidate(parsed, params)
        if matched is not None:
            return matched
    return [TextPart(content=raw_text)]


class _AntigravityCliModel(Model):
    """Pydantic-AI Model backed by atomic agy --print JSON turns."""

    def __init__(
        self,
        model_name: str,
        *,
        runner: AgyRunnerFn | None = None,
        timeout_sec: int = 120,
    ) -> None:
        super().__init__(
            profile=ModelProfile(
                supports_json_schema_output=False,
                supports_json_object_output=False,
            )
        )
        self._system = AGY_PROVIDER_PREFIX
        self._agy_slug = parse_antigravity_model_id(model_name)
        self._runner: AgyRunnerFn = runner if runner is not None else _run_subprocess_agy_turn
        self._timeout_sec = clamp_probe_timeout_sec(timeout_sec)

    @property
    def model_name(self) -> str:
        return self._agy_slug

    @property
    def system(self) -> str:
        return self._system

    @validate_call(config=CALL_CONFIG, validate_return=True)
    async def request(
        self,
        messages: Annotated[list[ModelMessage], InstanceGuard(list)],
        model_settings: Annotated[ModelSettings, InstanceGuard(dict)] | None,
        model_request_parameters: Annotated[
            ModelRequestParameters,
            InstanceGuard(ModelRequestParameters),
        ],
    ) -> Annotated[ModelResponse, InstanceGuard(ModelResponse)]:
        _, prep_params = self.prepare_request(model_settings, model_request_parameters)
        prompt_text = _compose_agy_prompt(messages, prep_params)
        turn = await self._runner(
            self._agy_slug,
            prompt_text,
            self._timeout_sec,
        )
        parts = _parse_response_parts(turn.response_text, prep_params)
        usage = RequestUsage(
            input_tokens=max(turn.input_tokens, turn.cache_read_tokens),
            output_tokens=turn.output_tokens,
            cache_read_tokens=turn.cache_read_tokens,
            cache_write_tokens=0,
        )
        return ModelResponse(
            parts=parts,
            usage=usage,
            model_name=f"{self._system}:{self._agy_slug}",
        )

    @contextlib.asynccontextmanager
    @validate_call(config=CALL_CONFIG, validate_return=False)
    async def request_stream(
        self,
        messages: Annotated[list[ModelMessage], InstanceGuard(list)],
        model_settings: Annotated[ModelSettings, InstanceGuard(dict)] | None,
        model_request_parameters: Annotated[
            ModelRequestParameters,
            InstanceGuard(ModelRequestParameters),
        ],
        run_context: object = None,
    ) -> AsyncIterator[StreamedResponse]:
        _ = (messages, model_settings, model_request_parameters, run_context)
        msg = (
            f"Antigravity CLI model '{self._system}:{self._agy_slug}' executes atomic "
            "'agy --print' turns and does not support token streaming."
        )
        raise UserError(msg)
        yield


@validate_call(config=CALL_CONFIG, validate_return=True)
def build_antigravity_model(
    model_name: IdentifierStr,
    *,
    runner: AgyRunnerFn | None = None,
    timeout_sec: ClampedTimeoutSec = 120,
) -> GuardedPydanticModel:
    """Construct a zero-credential Pydantic-AI Model bound to antigravity:<slug>."""
    return _AntigravityCliModel(model_name, runner=runner, timeout_sec=timeout_sec)
