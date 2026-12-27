import json
import re
from loguru import logger
from endpoints.OAI.types.tools import ToolCall, Tool
from endpoints.OAI.utils.toolcall_formats.common import FormatSignature

"""
Muse Glimmer - structural message format with ATEM tool call syntax

Tool calls are assistant messages addressed to a tool recipient. The Glimmer
stream parser emits each one on the tool channel as:

    <|start|>assistant to=__NAME__<|message|><atem:function_calls>
    <atem:invoke name="__NAME__">
    <atem:parameter name="__PARAMETER_NAME__">__PARAMETER_VALUE__</atem:parameter>
    ...
    </atem:invoke>
    </atem:function_calls><|eom|>

The invoke name inside the body is authoritative; the recipient duplicates
it. Scalar parameter values are written as-is, lists and objects as JSON.
Per the format's own system prompt, the output is not expected to be valid
XML and is parsed with regular expressions.

This format requires the Glimmer stream parser and is selected automatically
for Muse Glimmer models; TOOLCALL_START/END are None since there are no tags
for TagStreamParser to scan for.
"""

TOOLCALL_START = None
TOOLCALL_END = None

DETECT = FormatSignature(
    template_markers=("<|eom|>", "<|message|>"),
    special_tokens=("<|start|>", "<|message|>", "<|eom|>", "<|eot|>"),
    architectures=("MuseGlimmer",),
    structured=True,
)

_INVOKE_OPEN = re.compile(r'<atem:invoke name="([^"]+)">')
_PARAM = re.compile(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', re.DOTALL)


def _coerce_param_value(raw: str, declared: str | None = None) -> any:
    """
    Keep declared string parameters verbatim; otherwise JSON-decode lists,
    objects, numbers, booleans and null and fall back to the raw string.
    String values are not stripped: the template renders them verbatim, with
    no whitespace around the parameter tags.
    """

    if declared == "string":
        return raw
    if declared == "boolean" and raw.strip().lower() in ("true", "false"):
        return raw.strip().lower() == "true"

    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def parse_toolcalls(text: str, param_types=None) -> list[ToolCall]:
    # Scan for invoke blocks directly: every message on the tool channel is a
    # tool call, and each may hold one or more invokes. A block runs until
    # its closing tag or, if the model omitted it, the next invoke or the end
    # of the text.
    opens = list(_INVOKE_OPEN.finditer(text))

    results = []
    for idx, open_match in enumerate(opens):
        func_name = open_match.group(1)
        if param_types and func_name not in param_types:
            parts = func_name.split(".")
            if len(parts) == 2 and parts[0] == parts[1] and parts[0] in param_types:
                func_name = parts[0]
        declared = (param_types or {}).get(func_name, {})
        body_start = open_match.end()
        body_end = opens[idx + 1].start() if idx + 1 < len(opens) else len(text)
        close = text.find("</atem:invoke>", body_start, body_end)
        body = text[body_start : close if close != -1 else body_end]

        args = {}
        for pm in _PARAM.finditer(body):
            key = pm.group(1)
            args[key] = _coerce_param_value(pm.group(2), declared.get(key))

        args_json = json.dumps(args, ensure_ascii=False)
        results.append(ToolCall(function=Tool(name=func_name, arguments=args_json)))

    if not opens and "<|message|>" in text:
        logger.warning("muse_glimmer: Tool message contains no parseable <atem:invoke> block")

    logger.debug(f"muse_glimmer: Parsed {len(results)} tool calls")
    return results
