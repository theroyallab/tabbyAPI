"""Argument names in Gemma 4 tool calls, which the template writes without quotes."""

import json
import unittest

from endpoints.OAI.utils.toolcall_formats import gemma4

Q = '<|"|>'


def parse_args(raw_args):
    calls = gemma4.parse_toolcalls(f"<|tool_call>call:search{{{raw_args}}}<tool_call|>")
    return [json.loads(call.function.arguments) for call in calls]


class Gemma4ArgumentNameTests(unittest.TestCase):
    def test_names_with_other_characters(self):
        for name in ("start-date", "user.id", "$filter", "@type", "gr\u00f6\u00dfe", "first name"):
            with self.subTest(name=name):
                self.assertEqual(parse_args(f"{name}:{Q}a{Q},limit:5"), [{name: "a", "limit": 5}])

    def test_nested_names(self):
        raw = (
            f"headers:{{Accept:{Q}*/*{Q},Content-Type:{Q}text/plain{Q}}},"
            f"items:[{{item-id:1}},{{item-id:2}}],on:true"
        )
        self.assertEqual(
            parse_args(raw),
            [
                {
                    "headers": {"Accept": "*/*", "Content-Type": "text/plain"},
                    "items": [{"item-id": 1}, {"item-id": 2}],
                    "on": True,
                }
            ],
        )

    def test_quoted_names_and_plain_names(self):
        raw = f'"start-date": "a", {Q}end-date{Q}: 2,\n  url: {Q}http://x/?a={{b:1,c-d:2}}{Q}'
        self.assertEqual(
            parse_args(raw),
            [{"start-date": "a", "end-date": 2, "url": "http://x/?a={b:1,c-d:2}"}],
        )
        self.assertEqual(parse_args(""), [{}])


if __name__ == "__main__":
    unittest.main()
