import json
import re
from loguru import logger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature, unframed_param_value

"""
GLM-4.5 / GLM-4.6 / GLM-4.7 family - XML with interleaved key/value pairs
Also used verbatim by inclusionAI's Ling 3.x models (BailingMoeV3).

Raw format:
    <tool_call>__FUNCTION_NAME__
    <arg_key>__PARAMETER_NAME_1__</arg_key>
    <arg_value>__PARAMETER_VALUE_1__</arg_value>
    <arg_key>__PARAMETER_NAME_2__</arg_key>
    <arg_value>__PARAMETER_VALUE_2__</arg_value>
    ...
    </tool_call>

The function name appears as bare text immediately after <tool_call> (on the
same line or the next). Arguments are interleaved <arg_key>/<arg_value> pairs,
NOT nested inside a function/invoke wrapper. Multiple <tool_call> blocks may
appear for parallel tool calls.

Note: This format does NOT apply to GLM-4 or earlier models, which use a
different tool call mechanism.
"""

TOOLCALL_START = "<tool_call>"
TOOLCALL_END = "</tool_call>"

DETECT = FormatSignature(
    template_markers=("<tool_call>", "<arg_key>"),
    special_tokens=("<arg_key>", "<arg_value>"),
    architectures=("Glm4", "Glm5", "GlmMoe", "Laguna", "Spark2_5", "BailingMoe"),
    reasoning_tags=("<think>", "</think>"),
)

_OUTER = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNC_NAME = re.compile(r"^(.*?)(?=<arg_key>|$)", re.DOTALL)
_ARG_TOKEN = re.compile(
    r"<arg_key>(.*?)</arg_key>|<arg_value>(.*?)</arg_value>",
    re.DOTALL,
)


def parse_toolcalls(text: str, param_types=None) -> list[ToolCall]:
    outer_matches = list(_OUTER.finditer(text))

    results = []
    for om in outer_matches:
        inner = om.group(1)

        # Extract function name: everything before the first <arg_key>
        name_match = _FUNC_NAME.match(inner)
        if not name_match:
            continue
        func_name = name_match.group(1).strip()
        if not func_name:
            continue

        # Pair interleaved key/value tags in stream order so literal tag text
        # inside a value is ignored and orphan tags cannot crash or shift args
        declared = (param_types or {}).get(func_name, {})
        args: dict[str, any] = {}
        pending_key: str | None = None
        for m in _ARG_TOKEN.finditer(inner):
            if m.group(1) is not None:
                pending_key = m.group(1).strip()
            elif pending_key is not None:
                args[pending_key] = unframed_param_value(m.group(2), declared.get(pending_key))
                pending_key = None

        args_json = json.dumps(args, ensure_ascii=False)
        results.append(ToolCall(function=Tool(name=func_name, arguments=args_json)))

    logger.debug(f"glm4: Parsed {len(results)} tool calls")
    return results
