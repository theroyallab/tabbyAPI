"""
Incremental streaming of OpenAI tool_calls deltas while the model is still
writing the call.

The end-of-stream parsers (toolcall_formats/) collect the full tool text and
parse it in one pass, so streaming clients would otherwise receive the complete
tool call as a single delta after generation finishes, and a harness cannot
show a long call being written or start executing a finished call while the
next one is still being generated.

Two parts, so that a format only has to supply a tokenizer:

  ToolCallDeltaEmitter turns format-independent events (a call opens, a
  parameter opens, value text arrives, the parameter closes, the call closes)
  into OpenAI-style tool_calls deltas:

    - when a call opens: {index, id, type, function: {name, arguments: "{"}}
    - as a parameter's value is streamed or closes: {index, function: {arguments: <fragment>}}
    - when the call closes: {index, function: {arguments: "}"}}

  Whether a value can be streamed as it arrives depends on its type, because
  "123" and 123 are different JSON. The request's tool schema decides: a
  parameter declared `string` streams from its first character; a parameter
  with another declared type is emitted whole when it closes, as the value
  coerce_param_value() parses; a parameter the schema doesn't type falls back
  to type guessing and is held until the accumulated text provably cannot be a
  JSON literal (see _is_streamable). Declared strings keep whitespace beyond
  the template's framing newlines. Untyped values keep the parser's existing
  whitespace trimming.

  QwenToolCallDeltaStreamer is the tokenizer for the qwen3_coder pseudo-XML
  (<function=NAME> ... <parameter=KEY>VALUE</parameter> ... </function>),
  consuming TOOL-channel text as TagStreamParser produces it (the format's own
  wrapper tags included) and driving the emitter. MistralToolCallDeltaStreamer
  receives JSON directly, so it sends normalized argument fragments to the
  same emitter without inferring types from text or the request schema.

Guarantee: for well-formed calls, the concatenation of all "arguments"
fragments per index is byte-identical to the arguments string produced by the
end-of-stream parser given the same tool schema, so the assembled tool call is
unchanged. For Qwen, malformed output is handled the way the end-of-stream regexes
read it (stray close tags and parameters outside a function block are dropped,
a nested function open belongs to the outer call). Fragments cannot be
retracted, so three inputs diverge on purpose and are reported by verify():

  - a call that generation never closes (cut off by max_tokens): the regex
    drops the whole call, the client already has the partial arguments
  - duplicate parameter keys: both are streamed, the parser keeps the last
  - a value containing a literal parameter close tag: both sides close the
    value at the first occurrence, but the remainder is read differently
"""

import json
import re
from typing import Optional
from uuid import uuid4

from loguru import logger
from endpoints.OAI.utils.toolcall_formats import mistral, qwen3_coder
from endpoints.OAI.utils.toolcall_formats.common import coerce_param_value
from endpoints.OAI.utils.tools import canonical_format_name, parse_toolcalls

# First characters whose stripped value may still json.loads() to something
# other than the exact input string, per coerce_param_value(). Such values
# are emitted whole at parameter close instead of being streamed.
_JSONY_START = set('"{[0123456789-')

# t/f/n: only the exact keywords parse as JSON; streaming may start as soon
# as the accumulated value diverges from them.
_JSON_KEYWORDS = ("true", "false", "null")


def _is_streamable(stripped: str) -> bool:
    """
    True once the stripped value accumulated so far provably cannot parse as
    a JSON literal, i.e. coerce_param_value() will return it as a plain
    string and json.dumps() will quote it exactly as it is streamed.
    """

    if not stripped:
        return False
    if stripped[0] in _JSONY_START:
        return False
    for keyword in _JSON_KEYWORDS:
        if keyword.startswith(stripped):
            return False
    return True


def _esc(text: str) -> str:
    """JSON-escape a text fragment without surrounding quotes."""

    return json.dumps(text, ensure_ascii=False)[1:-1]


class ToolCallDeltaEmitter:
    """
    Assembles OpenAI tool_calls deltas from format-independent events.
    Between open_call and close_call, a tokenizer supplies either parameters
    (open_param / value_text / close_param) or serialized JSON (argument_text).
    Each event appends ready deltas to the frame's list.
    """

    def __init__(self, param_types: Optional[dict] = None):
        self.param_types = param_types or {}
        self.emitted = False

        self._index = -1
        self._in_call = False
        self._first_param = True
        self._keys: set[str] = set()

        self._param_key: Optional[str] = None
        self._declared: Optional[str] = None
        self._raw = ""
        self._streaming = False
        self._sent = ""

        # One name and assembled arguments string per call, for verify()
        self._names: list[str] = []
        self._assembled: list[str] = []

    @property
    def in_call(self) -> bool:
        return self._in_call

    # -- emission helpers

    def _arg_fragment(self, fragment: str) -> dict:
        self._assembled[self._index] += fragment
        return {"index": self._index, "function": {"arguments": fragment}}

    def _emit(self, deltas: list, delta: dict):
        self.emitted = True

        # Merge consecutive fragments for the same index into one entry so a
        # frame never carries two deltas for the same tool call.
        if deltas and deltas[-1].get("index") == delta.get("index"):
            prev = deltas[-1]
            prev_fn = prev.get("function", {})
            new_fn = delta.get("function", {})
            merged_fn = dict(prev_fn)
            for field, value in new_fn.items():
                if field == "arguments":
                    merged_fn["arguments"] = merged_fn.get("arguments", "") + value
                else:
                    merged_fn[field] = value
            merged = dict(prev)
            merged["function"] = merged_fn
            deltas[-1] = merged
        else:
            deltas.append(delta)

    def _param_prefix(self) -> str:
        key = json.dumps(self._param_key, ensure_ascii=False)
        if self._first_param:
            self._first_param = False
            return key + ": "
        return ", " + key + ": "

    # -- events

    def open_call(self, name: str, deltas: list, call_id: Optional[str] = None):
        self._index += 1
        self._in_call = True
        self._first_param = True
        self._keys = set()
        self._assembled.append("{")
        self._names.append(name)
        self._emit(
            deltas,
            {
                "index": self._index,
                "id": call_id or f"call_{uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": name, "arguments": "{"},
            },
        )

    def argument_text(self, text: str, deltas: list):
        """Append a fragment of already serialized argument JSON."""
        if text:
            self._emit(deltas, self._arg_fragment(text))

    def close_call(self, deltas: list):
        self.argument_text("}", deltas)
        self._in_call = False

    def open_param(self, key: str, deltas: list):
        self._param_key = key
        if key in self._keys:
            # The end-of-stream parser keeps the last occurrence; the
            # duplicate key we stream still parses to the same dict.
            logger.debug("Duplicate parameter in tool call stream")
        self._keys.add(key)
        self._declared = self.param_types.get(self._names[self._index], {}).get(key)
        self._raw = ""
        self._streaming = False
        self._sent = ""

    def value_text(self, text: str, deltas: list):
        if not text:
            return

        self._raw += text
        candidate = self._text_value()

        if not self._streaming:
            if not candidate:
                return
            if self._declared == "string":
                streamable = True
            elif self._declared is not None:
                # A typed non-string value is parsed when it closes
                streamable = False
            else:
                streamable = _is_streamable(candidate)
            if streamable:
                self._streaming = True
                self._sent = candidate
                self._emit(deltas, self._arg_fragment(self._param_prefix() + '"' + _esc(candidate)))
            return

        # Trailing framing stays buffered until later text makes it interior.
        new = candidate[len(self._sent) :]
        if new:
            self._sent = candidate
            self._emit(deltas, self._arg_fragment(_esc(new)))

    def _text_value(self) -> str:
        if self._declared == "string":
            return qwen3_coder.strip_parameter_delimiters(self._raw)
        return self._raw.strip()

    def close_param(self, deltas: list):
        if self._streaming:
            # Close the JSON string. The streamed content must equal the
            # complete parser value; guard against any drift.
            final = json.dumps(self._text_value(), ensure_ascii=False)
            streamed = '"' + _esc(self._sent) + '"'
            if final != streamed:
                logger.error("Tool-call delta stream diverged from value at parameter close")
            self._emit(deltas, self._arg_fragment('"'))
        else:
            value = (
                self._text_value()
                if self._declared == "string"
                else coerce_param_value(self._raw, self._declared)
            )
            self._emit(
                deltas,
                self._arg_fragment(self._param_prefix() + json.dumps(value, ensure_ascii=False)),
            )

        self._param_key = None
        self._declared = None
        self._raw = ""
        self._streaming = False
        self._sent = ""

    # -- end-of-stream cross-check

    def verify(self, authoritative: list, label: str):
        """
        Compare the streamed assembly against the authoritative end-of-stream
        parse (ToolCall objects). Log-only: streamed fragments cannot be
        retracted.

        Byte-identical for well-formed calls. Degenerate inputs (duplicate
        parameter keys) may differ in bytes but must parse to the same calls,
        and a call that generation was cut off inside is reported as an error,
        because the parser drops a call that never closes.
        """

        try:
            # strict=False: a length mismatch here is itself a divergence,
            # and is reported by the comparison below rather than raised here
            mine = list(zip(self._names, self._assembled, strict=False))
            theirs = [(c.function.name, c.function.arguments) for c in authoritative]
            if mine == theirs:
                return

            parsed_equal = len(mine) == len(theirs) and all(
                n1 == n2 and json.loads(a1) == json.loads(a2)
                for (n1, a1), (n2, a2) in zip(mine, theirs, strict=False)
            )
            if parsed_equal:
                logger.debug(
                    f"Tool-call delta stream differs byte-wise but parses equal "
                    f"for {label} (duplicate parameter keys?)"
                )
            else:
                # The common cause in practice: generation was cut off inside a
                # call, and the end-of-stream parser drops a call that
                # never closes. Say so, because the fragments were already sent.
                hint = ""
                if len(mine) > len(theirs):
                    hint = (
                        " (more calls streamed than parsed: the last call was "
                        "probably truncated, and the end-of-stream parser drops "
                        "incomplete calls)"
                    )
                logger.error(
                    f"Tool-call delta stream differs from end-of-stream parse for {label}{hint}"
                )
        except Exception as exc:  # never fail the stream on verification
            logger.debug(f"Tool-call delta verification skipped: {exc}")


_FUNC_OPEN = re.compile(r"<function=([^>\s]+)[^>]*>")
_PARAM_OPEN = re.compile(r"<parameter=([^>\s]+)[^>]*>")

_FUNC_CLOSE = "</function>"
_PARAM_CLOSE = "</parameter>"


class QwenToolCallDeltaStreamer:
    """
    Tokenizer for qwen3_coder pseudo-XML, driving a ToolCallDeltaEmitter.

    feed() accepts TOOL-channel text and returns a list of delta dicts to be
    sent as one streaming frame (empty list when nothing is ready). emitted
    is True once any fragment was produced; verify() should be called at the
    end of the stream with the full tool text to cross-check the assembled
    calls against the authoritative end-of-stream parser.
    """

    _OUT = 0
    _VALUE = 1

    def __init__(self, param_types: Optional[dict] = None):
        self.param_types = param_types
        self.emitter = ToolCallDeltaEmitter(param_types)

        self._state = self._OUT
        self._buf = ""

    # The emitter's bookkeeping, as the cross-check and tests read it
    @property
    def emitted(self) -> bool:
        return self.emitter.emitted

    @emitted.setter
    def emitted(self, value: bool):
        self.emitter.emitted = value

    @property
    def names(self) -> list:
        """Function names of the calls streamed so far, in index order."""

        return list(self.emitter._names)

    @property
    def _names(self) -> list:
        return self.emitter._names

    @_names.setter
    def _names(self, value: list):
        self.emitter._names = value

    @property
    def _assembled(self) -> list:
        return self.emitter._assembled

    @_assembled.setter
    def _assembled(self, value: list):
        self.emitter._assembled = value

    # -- buffer management

    @staticmethod
    def _partial_open_hold(buf: str) -> int:
        """Length of a trailing incomplete tag that must be kept in OUT."""

        for literal in ("<function=", "<parameter="):
            pos = buf.rfind(literal)
            if pos >= 0 and buf.find(">", pos) < 0:
                return len(buf) - pos
        for literal in ("<function=", "<parameter=", _FUNC_CLOSE, _PARAM_CLOSE):
            for k in range(min(len(literal) - 1, len(buf)), 0, -1):
                if literal.startswith(buf[-k:]):
                    return k
        return 0

    @staticmethod
    def _partial_close_hold(buf: str) -> int:
        """Length of a trailing text run that could still become a close tag."""

        for k in range(min(len(_PARAM_CLOSE) - 1, len(buf)), 0, -1):
            if _PARAM_CLOSE.startswith(buf[-k:]):
                return k
        return 0

    # -- main entry point

    def feed(self, text: str) -> list:
        deltas: list = []
        emitter = self.emitter
        self._buf += text

        while True:
            if self._state == self._VALUE:
                close = self._buf.find(_PARAM_CLOSE)
                if close < 0:
                    hold = self._partial_close_hold(self._buf)
                    consume = self._buf[: len(self._buf) - hold] if hold else self._buf
                    self._buf = self._buf[len(self._buf) - hold :] if hold else ""
                    emitter.value_text(consume, deltas)
                    break

                emitter.value_text(self._buf[:close], deltas)
                self._buf = self._buf[close + len(_PARAM_CLOSE) :]
                emitter.close_param(deltas)
                self._state = self._OUT
                continue

            # _OUT: advance to the earliest structural tag
            func = _FUNC_OPEN.search(self._buf)
            param = _PARAM_OPEN.search(self._buf)
            fclose = self._buf.find(_FUNC_CLOSE)

            candidates = []
            if func is not None and (fclose < 0 or func.start() < fclose):
                candidates.append(("func", func.start(), func.end(), func.group(1)))
            if param is not None and (fclose < 0 or param.start() < fclose):
                candidates.append(("param", param.start(), param.end(), param.group(1)))
            if fclose >= 0:
                candidates.append(("fclose", fclose, fclose + len(_FUNC_CLOSE), None))

            if not candidates:
                hold = self._partial_open_hold(self._buf)
                self._buf = self._buf[len(self._buf) - hold :] if hold else ""
                break

            kind, _start, end, name = min(candidates, key=lambda c: c[1])
            self._buf = self._buf[end:]

            if kind == "func":
                if emitter.in_call:
                    # A nested open is body text of the outer call for the
                    # end-of-stream regex, whose name is the outer one. Keep
                    # the outer call and drop this tag.
                    continue
                emitter.open_call(name, deltas)
            elif kind == "fclose":
                if not emitter.in_call:
                    # Stray close: outside a function block the end-of-stream
                    # regex drops it, so consume it silently here too.
                    continue
                emitter.close_call(deltas)
                self._state = self._OUT
            elif not emitter.in_call:
                # A parameter outside a function block is dropped by the
                # end-of-stream regex; consume it silently.
                continue
            else:
                emitter.open_param(name.strip(), deltas)
                self._state = self._VALUE

        return deltas

    def verify(self, full_tool: str, label: str):
        """Cross-check against the end-of-stream parse of the same text and schema."""

        try:
            authoritative = qwen3_coder.parse_toolcalls(full_tool, param_types=self.param_types)
        except Exception as exc:  # never fail the stream on verification
            logger.debug(f"Tool-call delta verification skipped: {exc}")
            return
        self.emitter.verify(authoritative, label)


_STRING_RUN = re.compile(r'[^"\\\x00-\x1f]+')
_HIGH_SURROGATE = re.compile(r"\\u[dD][89aAbB]")
_LITERAL_END = re.compile(r"[\s,}\]]")


class MistralToolCallDeltaStreamer:
    """Tokenize [TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...} calls, which have no closing tag.

    Match json.dumps(json.loads(args), ensure_ascii=False) incrementally.
    Ordinary string text can pass through immediately (including literal
    "[TOOL_CALLS]" inside JSON strings). Only incomplete escapes and scalar
    tokens need to wait for more input inside an argument object.
    """

    def __init__(self, param_types: Optional[dict] = None):
        self.emitter = ToolCallDeltaEmitter()
        self._buf = ""
        self._depth = 0
        self._in_string = False

    @property
    def emitted(self) -> bool:
        return self.emitter.emitted

    @property
    def names(self) -> list[str]:
        return list(self.emitter._names)

    @staticmethod
    def _hold_marker_prefix(buf: str, marker: str) -> str:
        cut = buf.rfind(marker[0], max(0, len(buf) - len(marker) + 1))
        if cut >= 0 and marker.startswith(buf[cut:]):
            return buf[cut:]
        return ""

    def feed(self, text: str) -> list:
        buf = self._buf + text
        self._buf = ""
        deltas: list = []
        marker = mistral.TOOLCALL_START

        while buf:
            if self._depth:
                # Inside a JSON argument object: consume JSON directly so
                # "[TOOL_CALLS]" inside string values streams intact instead
                # of splitting the call.
                parts: list[str] = []
                try:
                    pos = self._read_json(buf, parts)
                except ValueError:
                    # A malformed escape, control character or literal
                    # invalidates this call; drop it and scan the remainder
                    # for the next marker. verify() reports the mismatch.
                    self.emitter.argument_text("".join(parts), deltas)
                    self._depth = 0
                    self._in_string = False
                    nxt = buf.find(marker)
                    if nxt < 0:
                        self._buf = self._hold_marker_prefix(buf, marker)
                        break
                    buf = buf[nxt:]
                    continue

                self.emitter.argument_text("".join(parts), deltas)
                if not self._depth:
                    self.emitter.close_call(deltas)
                    buf = buf[pos + 1 :]
                    continue

                self._buf = buf[pos:]
                break

            start = buf.find(marker)
            if start < 0:
                self._buf = self._hold_marker_prefix(buf, marker)
                break

            buf = buf[start:]
            header = mistral.TOOLCALL_HEADER.match(buf)
            if not header:
                nxt = buf.find(marker, len(marker))
                if nxt >= 0:
                    buf = buf[nxt:]
                    continue
                self._buf = buf
                break

            after_header = header.end()
            if after_header >= len(buf):
                self._buf = buf
                break

            if buf[after_header] != "{":
                buf = buf[after_header:]
                continue

            func_name = header.group(1).strip()
            call_id = header.group(2).strip() if header.group(2) else None
            self.emitter.open_call(func_name, deltas, call_id=call_id)
            self._depth = 1
            self._in_string = False
            buf = buf[after_header + 1 :]

        return deltas

    def _read_json(self, buf: str, parts: list[str]) -> int:
        """Normalize complete tokens, stopping at the outer closing brace."""
        pos = 0
        while pos < len(buf):
            ch = buf[pos]
            if ch == '"':
                self._in_string = not self._in_string
                parts.append(ch)
            elif self._in_string:
                run = _STRING_RUN.match(buf, pos)
                if run:
                    parts.append(run[0])
                    pos = run.end()
                    continue

                if ch != "\\":
                    raise ValueError("Invalid control character in JSON string")

                if pos + 1 >= len(buf):
                    break

                # Decode a whole escape before re-escaping it. A UTF-16
                # surrogate pair must reach json.loads together.
                if buf[pos + 1] == "u":
                    end = pos + 6
                    if end <= len(buf) and _HIGH_SURROGATE.match(buf, pos):
                        if pos + 6 < len(buf) and (
                            buf[pos + 6] != "\\" or (pos + 7 < len(buf) and buf[pos + 7] != "u")
                        ):
                            raise ValueError("Unpaired high surrogate")
                        end += 6
                else:
                    end = pos + 2

                if end > len(buf):
                    break
                decoded = json.loads('"' + buf[pos:end] + '"')
                decoded.encode("utf-8")  # keep unpaired surrogates out of the SSE frame
                parts.append(_esc(decoded))
                pos = end
                continue
            elif ch == "{":
                self._depth += 1
                parts.append(ch)
            elif ch == "}":
                self._depth -= 1
                if not self._depth:
                    break
                parts.append(ch)
            elif ch in "[]":
                parts.append(ch)
            elif ch in ",:":
                parts.append(ch + " ")
            elif not ch.isspace():
                # Even a valid number can still acquire a decimal or exponent.
                delimiter = _LITERAL_END.search(buf, pos)
                if not delimiter:
                    break
                parts.append(json.dumps(json.loads(buf[pos : delimiter.start()])))
                pos = delimiter.start()
                continue
            pos += 1

        return pos

    def verify(self, full_tool: str, label: str):
        self.emitter.verify(parse_toolcalls(full_tool, "mistral"), label)


# Formats with an incremental streamer, by canonical format name
DELTA_STREAMERS = {
    "qwen3_coder": QwenToolCallDeltaStreamer,
    "mistral": MistralToolCallDeltaStreamer,
}


def make_delta_streamer(tool_format: Optional[str], param_types: Optional[dict] = None):
    """The delta streamer for a format, or None when the format has none."""

    cls = DELTA_STREAMERS.get(canonical_format_name(tool_format)) if tool_format else None
    return cls(param_types) if cls else None
