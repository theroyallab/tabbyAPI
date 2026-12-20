import json
import re

from loguru import logger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature

"""
Inkling 2 - structural message format with JSON tool calls

A tool call is a model message of its own, headed by the tool's name and
typed as a JSON invocation. The Inkling stream parser emits each one on the
tool channel as:

    __NAME__<|content_invoke_tool_json|>{"name":"__NAME__","args":{...}}<|end_message|>

The name inside the JSON is authoritative; the header duplicates it. The
arguments are already typed JSON, so they need no coercion against the
schema. Parallel calls are consecutive messages.

This format requires the Inkling stream parser and is selected automatically
for Inkling models; TOOLCALL_START/END are None since there are no tags for
TagStreamParser to scan for.
"""

TOOLCALL_START = None
TOOLCALL_END = None

OPENER = "<|content_invoke_tool_json|>"
END = "<|end_message|>"

DETECT = FormatSignature(
    template_markers=(OPENER, "<|message_model|>"),
    special_tokens=(OPENER, "<|message_model|>", END, "<|content_model_end_sampling|>"),
    architectures=("Inkling",),
    structured=True,
)

_CALL = re.compile(
    r"([^<]*)" + re.escape(OPENER) + r"(.*?)(?:" + re.escape(END) + r"|$)",
    re.DOTALL,
)


def parse_toolcalls(text: str) -> list[ToolCall]:
    results = []
    for match in _CALL.finditer(text):
        header_name = match.group(1).strip()
        body = match.group(2).strip()

        try:
            call = json.loads(body)
        except (json.JSONDecodeError, ValueError):
            logger.warning("inkling: Tool call is not valid JSON and was dropped")
            continue

        if not isinstance(call, dict):
            logger.warning("inkling: Tool call is not a JSON object and was dropped")
            continue

        name = call.get("name") if isinstance(call.get("name"), str) else None
        name = name or header_name
        if not name:
            logger.warning("inkling: Tool call has no name and was dropped")
            continue

        args = call.get("args", call.get("arguments"))
        if isinstance(args, str):
            # Arguments written as a JSON string rather than an object
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, ValueError):
                pass
        if not isinstance(args, dict):
            logger.warning(f"inkling: Arguments of {name} are not an object; passing none")
            args = {}
        args_json = json.dumps(args, ensure_ascii=False)
        results.append(ToolCall(function=Tool(name=name, arguments=args_json)))

    logger.debug(f"inkling: Parsed {len(results)} tool calls")
    return results
