"""Parameter values typed from the request's tool schema, for parsing and for delta streaming."""

import asyncio
import json
import unittest

from endpoints.OAI.types.tools import ToolSpec
from endpoints.OAI.utils import tools as tools_module
from endpoints.OAI.utils.toolcall_formats import glm4_5, hy3, minimax_m2, qwen3_coder
from endpoints.OAI.utils.toolcall_formats.common import coerce_param_value, param_types_from_tools
from endpoints.OAI.utils.toolcall_stream import QwenToolCallDeltaStreamer, make_delta_streamer

LT, GT = chr(60), chr(62)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "mode": {"type": "integer"},
                    "flags": {"anyOf": [{"type": "string"}, {"type": "array"}]},
                    "meta": {"type": "object"},
                },
            },
        },
    },
    {"type": "function", "function": {"name": "no_params"}},
]


def qwen_call(name, params, wrapped=True):
    body = "".join(f"{LT}parameter={k}{GT}\n{v}\n{LT}/parameter{GT}\n" for k, v in params)
    block = f"{LT}function={name}{GT}\n{body}{LT}/function{GT}"
    return f"{LT}tool_call{GT}\n{block}\n{LT}/tool_call{GT}" if wrapped else block


# Declared string values whose surrounding whitespace is content (PR #531): the
# template's one framing newline on each side is all the parser may remove
WHITESPACE_VALUES = [
    "    indented\n        more\n",
    "line\n\n",
    "\n",
    "   ",
    "",
]


class ParamTypesTests(unittest.TestCase):
    def test_from_dicts_and_models(self):
        expected = {
            "write_file": {
                "path": "string",
                "content": "string",
                "mode": "integer",
                "flags": None,
                "meta": "object",
            },
            "no_params": {},
        }
        self.assertEqual(param_types_from_tools(TOOLS), expected)
        self.assertEqual(param_types_from_tools([ToolSpec(**t) for t in TOOLS]), expected)
        self.assertEqual(param_types_from_tools(None), {})

    def test_coercion_follows_the_declared_type(self):
        self.assertEqual(coerce_param_value("\n123\n", "string"), "123")
        self.assertEqual(coerce_param_value('{"a": 1}', "string"), '{"a": 1}')
        self.assertEqual(coerce_param_value("true", "string"), "true")
        self.assertEqual(coerce_param_value("123", "integer"), 123)
        self.assertEqual(coerce_param_value("not a number", "integer"), "not a number")
        # A declared boolean accepts the Python spellings too; other types and untyped values stay
        self.assertIs(coerce_param_value("True", "boolean"), True)
        self.assertIs(coerce_param_value("\nFalse\n", "boolean"), False)
        self.assertIs(coerce_param_value("true", "boolean"), True)
        self.assertEqual(coerce_param_value("yes", "boolean"), "yes")
        self.assertEqual(coerce_param_value("True", "string"), "True")
        self.assertEqual(coerce_param_value("True"), "True")
        # Untyped: the old guess
        self.assertEqual(coerce_param_value("123"), 123)
        self.assertEqual(coerce_param_value("123 apples"), "123 apples")


class TypedParsingTests(unittest.TestCase):
    def test_qwen_string_parameter_stays_a_string(self):
        text = qwen_call("write_file", [("path", "123"), ("mode", "644"), ("flags", "[1]")])
        types = param_types_from_tools(TOOLS)
        (call,) = qwen3_coder.parse_toolcalls(text, param_types=types)
        self.assertEqual(
            json.loads(call.function.arguments), {"path": "123", "mode": 644, "flags": [1]}
        )
        # Without the schema the path is guessed as a number, as before
        (call,) = qwen3_coder.parse_toolcalls(text)
        self.assertEqual(json.loads(call.function.arguments)["path"], 123)

    def test_string_parameter_holding_json_is_kept_verbatim(self):
        """A package.json written through a `write` tool must stay text (PR #513's case)."""

        package_json = '{"name": "demo", "private": true}'
        text = qwen_call("write_file", [("path", "package.json"), ("content", package_json)])
        types = param_types_from_tools(TOOLS)
        (call,) = tools_module.parse_toolcalls(text, "qwen3_coder", types)
        args = json.loads(call.function.arguments)
        self.assertEqual(args["content"], package_json)
        self.assertIsInstance(args["content"], str)
        # Without the schema the old coercion turns it into an object
        (call,) = tools_module.parse_toolcalls(text, "qwen3_coder")
        self.assertEqual(
            json.loads(call.function.arguments)["content"], {"name": "demo", "private": True}
        )

    def test_qwen_string_parameter_keeps_its_whitespace(self):
        types = param_types_from_tools(TOOLS)
        for content in WHITESPACE_VALUES:
            with self.subTest(content=content):
                text = qwen_call("write_file", [("content", content), ("mode", " 644 ")])
                (call,) = qwen3_coder.parse_toolcalls(text, param_types=types)
                self.assertEqual(
                    json.loads(call.function.arguments), {"content": content, "mode": 644}
                )

    def test_dispatcher_passes_types_only_where_accepted(self):
        types = param_types_from_tools(TOOLS)
        text = qwen_call("write_file", [("path", "123")])
        (call,) = tools_module.parse_toolcalls(text, "qwen3_coder", types)
        self.assertEqual(json.loads(call.function.arguments), {"path": "123"})
        # A JSON format ignores the types and still parses
        hermes = (
            LT + "tool_call" + GT + '{"name": "f", "arguments": {"a": 1}}' + LT + "/tool_call" + GT
        )
        (call,) = tools_module.parse_toolcalls(hermes, "hermes", types)
        self.assertEqual(call.function.name, "f")

    def test_other_untyped_text_formats_accept_the_schema(self):
        types = {"f": {"a": "string"}}
        mm = (
            f'{LT}minimax:tool_call{GT}{LT}invoke name="f"{GT}'
            f'{LT}parameter name="a"{GT}12{LT}/parameter{GT}{LT}/invoke{GT}{LT}/minimax:tool_call{GT}'
        )
        glm = f"{LT}tool_call{GT}f{LT}arg_key{GT}a{LT}/arg_key{GT}{LT}arg_value{GT}12{LT}/arg_value{GT}{LT}/tool_call{GT}"
        for module, text in ((minimax_m2, mm), (glm4_5, glm), (hy3, None)):
            if text is None:
                continue
            (call,) = module.parse_toolcalls(text, param_types=types)
            self.assertEqual(json.loads(call.function.arguments), {"a": "12"}, module.__name__)
            (call,) = module.parse_toolcalls(text)
            self.assertEqual(json.loads(call.function.arguments), {"a": 12}, module.__name__)

    def test_unframed_formats_keep_string_whitespace_exactly(self):
        """GLM-4.5, Hy3/Hy4 and MiniMax M2 write values with nothing around them,
        so every edge newline and space of a declared string is the model's."""

        def minimax(value, number):
            return (
                f'{LT}minimax:tool_call{GT}{LT}invoke name="f"{GT}'
                f'{LT}parameter name="a"{GT}{value}{LT}/parameter{GT}'
                f'{LT}parameter name="n"{GT}{number}{LT}/parameter{GT}'
                f"{LT}/invoke{GT}{LT}/minimax:tool_call{GT}"
            )

        def kv(suffix=""):
            def render(value, number):
                tag = lambda name: f"{LT}{name}{suffix}{GT}"  # noqa: E731
                pairs = (
                    f"{tag('arg_key')}a{tag('/arg_key')}{tag('arg_value')}{value}{tag('/arg_value')}"
                    f"{tag('arg_key')}n{tag('/arg_key')}{tag('arg_value')}{number}{tag('/arg_value')}"
                )
                return f"{tag('tool_call')}f{pairs}{tag('/tool_call')}"

            return render

        types = {"f": {"a": "string", "n": "integer"}}
        formats = ((minimax_m2, minimax), (glm4_5, kv()), (hy3, kv(":opensource")))
        for module, render in formats:
            for value in WHITESPACE_VALUES + ["\n  framed by the model  \n"]:
                with self.subTest(format=module.__name__, value=value):
                    (call,) = module.parse_toolcalls(render(value, " 7\n"), param_types=types)
                    self.assertEqual(json.loads(call.function.arguments), {"a": value, "n": 7})


def stream(text, param_types, n=3):
    streamer = QwenToolCallDeltaStreamer(param_types)
    frames = [streamer.feed(text[i : i + n]) for i in range(0, len(text), n)]
    frames = [f for f in frames if f]
    assembled = {}
    for frame in frames:
        for delta in frame:
            entry = assembled.setdefault(delta["index"], {"name": None, "args": ""})
            if "name" in delta.get("function", {}):
                entry["name"] = delta["function"]["name"]
            entry["args"] += delta["function"].get("arguments", "")
    return streamer, frames, assembled


class TypedStreamingTests(unittest.TestCase):
    types = param_types_from_tools(TOOLS)

    def argument_frames(self, frames, index=0):
        return [
            d["function"]["arguments"]
            for f in frames
            for d in f
            if d["index"] == index and "arguments" in d.get("function", {})
        ]

    def test_single_type_arrays_apply_to_parsed_and_streamed_parameters(self):
        function = {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": ["string"]},
                    "exact": {"type": ["boolean"]},
                    "limit": {"type": ["string", "integer"]},
                },
            },
        }
        types = param_types_from_tools([ToolSpec(type="function", function=function)])
        text = qwen_call("lookup", [("code", "123"), ("exact", "True"), ("limit", "5")])
        expected = {"code": "123", "exact": True, "limit": 5}
        (call,) = qwen3_coder.parse_toolcalls(text, param_types=types)
        _, _, assembled = stream(text, types, n=1)
        self.assertEqual(json.loads(call.function.arguments), expected)
        self.assertEqual(json.loads(assembled[0]["args"]), expected)

    def test_nullable_types_apply_to_parsed_and_streamed_parameters(self):
        """An Optional field adds "null" to its type (Pydantic's anyOf, strict-mode type
        lists); the value is still typed by the one type that is left."""

        function = {
            "name": "save",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
                    "code": {"type": ["string", "null"]},
                    "exact": {"oneOf": [{"type": "boolean"}, {"type": "null"}]},
                    "limit": {"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]},
                    "ref": {"anyOf": [{"$ref": "#/$defs/Ref"}, {"type": "null"}]},
                    "nothing": {"type": ["null"]},
                },
            },
        }
        types = param_types_from_tools([ToolSpec(type="function", function=function)])
        self.assertEqual(
            types["save"],
            {
                "content": "string",
                "code": "string",
                "exact": "boolean",
                "limit": None,
                "ref": None,
                "nothing": None,
            },
        )

        package_json = '{"name": "demo", "private": true}'
        params = [
            ("content", package_json),
            ("code", "12345"),
            ("exact", "True"),
            ("limit", "5"),
        ]
        text = qwen_call("save", params)
        expected = {"content": package_json, "code": "12345", "exact": True, "limit": 5}
        (call,) = qwen3_coder.parse_toolcalls(text, param_types=types)
        _, _, assembled = stream(text, types, n=1)
        self.assertEqual(json.loads(call.function.arguments), expected)
        self.assertEqual(json.loads(assembled[0]["args"]), expected)

        # Leading indentation of a nullable string is kept, as for a plain string
        for content in WHITESPACE_VALUES:
            with self.subTest(content=content):
                text = qwen_call("save", [("content", content)])
                (call,) = qwen3_coder.parse_toolcalls(text, param_types=types)
                self.assertEqual(json.loads(call.function.arguments), {"content": content})
                glm = (
                    f"{LT}tool_call{GT}save{LT}arg_key{GT}content{LT}/arg_key{GT}"
                    f"{LT}arg_value{GT}{content}{LT}/arg_value{GT}{LT}/tool_call{GT}"
                )
                (call,) = glm4_5.parse_toolcalls(glm, param_types=types)
                self.assertEqual(json.loads(call.function.arguments), {"content": content})

    def test_declared_string_streams_from_the_first_character(self):
        content = "2024 report\n- first\n- second\n" + "x" * 200
        text = qwen_call("write_file", [("path", "123"), ("content", content)])
        streamer, frames, assembled = stream(text, self.types)

        expected = qwen3_coder.parse_toolcalls(text, param_types=self.types)[0].function.arguments
        self.assertEqual(assembled[0]["args"], expected)
        self.assertEqual(json.loads(expected)["path"], "123")
        # The content arrived in many fragments, not one piece at the close tag
        self.assertGreater(len(self.argument_frames(frames)), 20)

    def test_untyped_value_is_held_until_it_cannot_be_json(self):
        content = "2024 report " + "y" * 200
        text = qwen_call("write_file", [("content", content)])
        streamer, frames, assembled = stream(text, None)
        expected = qwen3_coder.parse_toolcalls(text)[0].function.arguments
        self.assertEqual(assembled[0]["args"], expected)
        # Starts with a digit: without a schema the whole value waits for the close tag
        self.assertLessEqual(len(self.argument_frames(frames)), 4)

    def test_typed_non_string_is_emitted_whole(self):
        text = qwen_call("write_file", [("mode", "644"), ("meta", '{"a": [1, 2]}')])
        streamer, frames, assembled = stream(text, self.types)
        expected = qwen3_coder.parse_toolcalls(text, param_types=self.types)[0].function.arguments
        self.assertEqual(assembled[0]["args"], expected)
        self.assertEqual(json.loads(expected), {"mode": 644, "meta": {"a": [1, 2]}})

    def test_declared_string_streams_its_whitespace(self):
        for content in WHITESPACE_VALUES:
            text = qwen_call("write_file", [("content", content)])
            for n in (1, 3, len(text)):
                with self.subTest(content=content, chunk=n):
                    _, _, assembled = stream(text, self.types, n)
                    self.assertEqual(json.loads(assembled[0]["args"]), {"content": content})

    def test_verify_agrees_with_the_typed_parse(self):
        text = qwen_call("write_file", [("path", "123"), ("mode", "7")])
        streamer, frames, assembled = stream(text, self.types)
        errors = []
        import endpoints.OAI.utils.toolcall_stream as tcs

        original = tcs.xlogger.error
        tcs.xlogger.error = lambda *a, **k: errors.append(a)
        try:
            streamer.verify(text, "test")
        finally:
            tcs.xlogger.error = original
        self.assertEqual(errors, [])

    def test_factory(self):
        self.assertIsInstance(make_delta_streamer("qwen3_5", self.types), QwenToolCallDeltaStreamer)
        self.assertIsNone(make_delta_streamer("hermes", self.types))
        self.assertIsNone(make_delta_streamer(None, self.types))


class WiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_schema_reaches_the_streamer(self):
        import test_tool_delta_streaming as wiring

        content = "2024 report " + "z" * 120
        text = (
            wiring.TC_S
            + f"{LT}function=get_weather{GT}"
            + f"{LT}parameter=city{GT}\n{content}{LT}/parameter{GT}"
            + f"{LT}/function{GT}"
            + wiring.TC_E
        )
        chunks = wiring.pieces(wiring.RS + "thinking" + wiring.RE) + wiring.pieces(text)
        frames, _ = await wiring.run_collector(wiring.make_mc(chunks), wiring.make_request())
        tool_frames = [f for f in frames if isinstance(f, dict) and f.get("delta_tool_calls")]
        # The city parameter is declared string in the request, so the digit-led
        # value streams in fragments instead of arriving whole at the close tag
        self.assertGreater(len(tool_frames), 10)
        args = "".join(
            d["function"].get("arguments", "") for f in tool_frames for d in f["delta_tool_calls"]
        )
        self.assertEqual(json.loads(args), {"city": content})


if __name__ == "__main__":
    unittest.main()
