import re
import json
from loguru import logger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature

"""
Mistral family, v11+ - Name/Args tokens

Raw format (single call):
    [TOOL_CALLS]get_weather[ARGS]{"location": "Paris", "format": "celsius"}

Raw format (parallel calls):
    [TOOL_CALLS]read[ARGS]{"filePath": "/path/x.jpg"}
    [TOOL_CALLS]read[ARGS]{"filePath": "/path/y.jpg"}

The model emits [TOOL_CALLS] followed by the function name as plain text,
then [ARGS] followed by a JSON object of arguments. For parallel calls the
pattern repeats with no separator. There is no id field in the raw output;
IDs should be assigned by the API server.

There is no end token; the sequence ends at EOS.
"""

TOOLCALL_START = "[TOOL_CALLS]"
TOOLCALL_END = None

DETECT = FormatSignature(
    template_markers=("[TOOL_CALLS]", "[ARGS]"),
    special_tokens=("[TOOL_CALLS]", "[ARGS]"),
    architectures=("Mistral",),
    reasoning_tags=("[THINK]", "[/THINK]"),
)

_PREFIX = r"\s*([^\s\[]+?)\s*(?:\[CALL_ID]\s*([^\s\[]+?)\s*)?\[ARGS]\s*"
TOOLCALL_HEADER = re.compile(_PREFIX + r"\{", re.DOTALL)
_TOOLCALL_HEADER = re.compile(re.escape(TOOLCALL_START) + _PREFIX, re.DOTALL)
_JSON_DECODER = json.JSONDecoder()


def parse_toolcalls(text: str) -> list[ToolCall]:
    results = []
    pos = 0
    length = len(text)

    while pos < length:
        match = _TOOLCALL_HEADER.search(text, pos)
        if not match:
            break

        func_name = match.group(1).strip()
        call_id = match.group(2).strip() if match.group(2) else None
        arg_pos = match.end()

        if not func_name:
            pos = arg_pos
            continue

        try:
            arguments, end_pos = _JSON_DECODER.raw_decode(text, arg_pos)
        except json.JSONDecodeError:
            logger.warning("mistral: Failed to parse tool call arguments")
            pos = arg_pos
            continue

        pos = end_pos

        if not isinstance(arguments, dict):
            logger.warning("mistral: Arguments is not a dict")
            continue

        args_json = json.dumps(arguments, ensure_ascii=False)
        func = Tool(name=func_name, arguments=args_json)
        if call_id:
            results.append(ToolCall(id=call_id, function=func))
        else:
            results.append(ToolCall(function=func))

    logger.debug(f"mistral: Parsed {len(results)} tool calls")
    return results
