import json
import re
from loguru import logger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature, unframed_param_value

"""
Hy3 (Tencent Hunyuan) - tokenized XML with interleaved key/value pairs

Raw format:
    <tool_calls:opensource>
    <tool_call:opensource>__FUNCTION_NAME__<tool_sep:opensource>
    <arg_key:opensource>__PARAMETER_NAME_1__</arg_key:opensource>
    <arg_value:opensource>__PARAMETER_VALUE_1__</arg_value:opensource>
    <arg_key:opensource>__PARAMETER_NAME_2__</arg_key:opensource>
    <arg_value:opensource>__PARAMETER_VALUE_2__</arg_value:opensource>
    ...
    </tool_call:opensource>
    ...
    </tool_calls:opensource>

Every tag is a single added token; the ':opensource' suffix is part of the
token string. Parallel calls appear as multiple <tool_call:opensource> blocks
inside a single <tool_calls:opensource> wrapper, which the model closes before
emitting EOS. String argument values are rendered raw; other types are
rendered as JSON.
"""

TOOLCALL_START = "<tool_calls:opensource>"
TOOLCALL_END = "</tool_calls:opensource>"

# Hy4 (Flash) writes the same calls without <tool_sep:opensource>, which the
# name pattern below allows for. Its template builds every tag from the suffix,
# '<tool_calls{}>'.format(HYTK) with HYTK = ':opensource', so the full tag never
# appears literally there
DETECT = FormatSignature(
    template_markers=(("<tool_calls:opensource>", "<tool_calls{}>"), ":opensource"),
    special_tokens=("<tool_calls:opensource>", "<arg_key:opensource>"),
    architectures=("HunYuan", "Hunyuan", "HYV4"),
    reasoning_tags=("<think:opensource>", "</think:opensource>"),
)

_OUTER = re.compile(r"<tool_call:opensource>(.*?)</tool_call:opensource>", re.DOTALL)
_FUNC_NAME = re.compile(r"^(.*?)(?=<tool_sep:opensource>|<arg_key:opensource>|$)", re.DOTALL)
_ARG_TOKEN = re.compile(
    r"<arg_key:opensource>(.*?)</arg_key:opensource>"
    r"|<arg_value:opensource>(.*?)</arg_value:opensource>",
    re.DOTALL,
)


def parse_toolcalls(text: str, param_types=None) -> list[ToolCall]:
    outer_matches = list(_OUTER.finditer(text))

    results = []
    for om in outer_matches:
        inner = om.group(1)

        # Extract function name: everything before <tool_sep:opensource>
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

    logger.debug(f"hy3: Parsed {len(results)} tool calls")
    return results
