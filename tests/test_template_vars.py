import unittest
from types import SimpleNamespace

from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.utils.chat_completion import PRESERVE_REASONING_VARS, resolve_template_vars


def request(**kwargs):
    return ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], **kwargs)


def request_with_reasoning(reasoning="thoughts", **kwargs):
    return ChatCompletionRequest(
        messages=[
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello", "reasoning": reasoning},
            {"role": "user", "content": "more"},
        ],
        **kwargs,
    )


def container(default=None, force=None):
    return SimpleNamespace(
        template_vars_default=default or {},
        template_vars_force=force or {},
    )


class ResolveTemplateVarsTests(unittest.TestCase):
    def test_defaults_applied(self):
        out = resolve_template_vars(request(), container(default={"reasoning_effort": "high"}))
        self.assertEqual(out["reasoning_effort"], "high")

    def test_client_template_vars_override_defaults(self):
        out = resolve_template_vars(
            request(template_vars={"reasoning_effort": "no_think"}),
            container(default={"reasoning_effort": "high"}),
        )
        self.assertEqual(out["reasoning_effort"], "no_think")

    def test_top_level_reasoning_effort_mapped(self):
        out = resolve_template_vars(request(reasoning_effort="low"), container())
        self.assertEqual(out["reasoning_effort"], "low")

    def test_top_level_reasoning_effort_overrides_defaults(self):
        out = resolve_template_vars(
            request(reasoning_effort="low"),
            container(default={"reasoning_effort": "high"}),
        )
        self.assertEqual(out["reasoning_effort"], "low")

    def test_explicit_template_var_beats_top_level(self):
        out = resolve_template_vars(
            request(
                reasoning_effort="low",
                template_vars={"reasoning_effort": "high"},
            ),
            container(),
        )
        self.assertEqual(out["reasoning_effort"], "high")

    def test_force_overrides_client(self):
        out = resolve_template_vars(
            request(
                reasoning_effort="no_think",
                template_vars={"enable_thinking": False},
            ),
            container(force={"reasoning_effort": "high", "enable_thinking": True}),
        )
        self.assertEqual(out["reasoning_effort"], "high")
        self.assertTrue(out["enable_thinking"])

    def test_chat_template_kwargs_alias(self):
        out = resolve_template_vars(
            request(chat_template_kwargs={"reasoning_effort": "high"}), container()
        )
        self.assertEqual(out["reasoning_effort"], "high")

    def test_unrelated_vars_pass_through(self):
        out = resolve_template_vars(
            request(template_vars={"custom": 1}),
            container(default={"other": 2}, force={"third": 3}),
        )
        self.assertEqual(out, {"custom": 1, "other": 2, "third": 3})

    def test_enable_thinking_mapped(self):
        out = resolve_template_vars(request(enable_thinking=False), container())
        self.assertIs(out["enable_thinking"], False)

    def test_verbosity_mapped(self):
        out = resolve_template_vars(request(verbosity="low"), container())
        self.assertEqual(out["verbosity"], "low")

    def test_reasoning_object_mapped(self):
        out = resolve_template_vars(
            request(reasoning={"effort": "high", "enabled": True}), container()
        )
        self.assertEqual(out["reasoning_effort"], "high")
        self.assertIs(out["enable_thinking"], True)

    def test_flat_fields_beat_reasoning_object(self):
        out = resolve_template_vars(
            request(
                reasoning={"effort": "high", "enabled": True},
                reasoning_effort="no_think",
                enable_thinking=False,
            ),
            container(),
        )
        self.assertEqual(out["reasoning_effort"], "no_think")
        self.assertIs(out["enable_thinking"], False)

    def test_reasoning_object_max_tokens_ignored(self):
        out = resolve_template_vars(request(reasoning={"max_tokens": 4096}), container())
        self.assertNotIn("reasoning_effort", out)
        self.assertNotIn("enable_thinking", out)
        self.assertNotIn("max_tokens", out)

    def test_reasoning_object_unknown_keys_ignored(self):
        out = resolve_template_vars(
            request(reasoning={"effort": "low", "exclude": True}), container()
        )
        self.assertEqual(out["reasoning_effort"], "low")
        self.assertNotIn("exclude", out)

    def test_template_vars_beat_flat_fields(self):
        out = resolve_template_vars(
            request(
                enable_thinking=False,
                verbosity="low",
                template_vars={"enable_thinking": True, "verbosity": "high"},
            ),
            container(),
        )
        self.assertIs(out["enable_thinking"], True)
        self.assertEqual(out["verbosity"], "high")

    def test_reasoning_in_the_request_is_preserved(self):
        out = resolve_template_vars(request_with_reasoning(), container())
        self.assertEqual(out, PRESERVE_REASONING_VARS)

    def test_nothing_to_preserve_changes_nothing(self):
        self.assertEqual(resolve_template_vars(request(), container()), {})

    def test_empty_reasoning_is_nothing_to_preserve(self):
        self.assertEqual(resolve_template_vars(request_with_reasoning(""), container()), {})

    def test_model_default_overrides_preserving(self):
        out = resolve_template_vars(
            request_with_reasoning(), container(default={"preserve_thinking": False})
        )
        self.assertIs(out["preserve_thinking"], False)
        self.assertIs(out["clear_thinking"], False)

    def test_request_overrides_preserving(self):
        out = resolve_template_vars(
            request_with_reasoning(template_vars={"clear_thinking": True}), container()
        )
        self.assertIs(out["clear_thinking"], True)

    def test_forced_value_overrides_preserving(self):
        out = resolve_template_vars(
            request_with_reasoning(template_vars={"preserve_thinking": True}),
            container(force={"preserve_thinking": False}),
        )
        self.assertIs(out["preserve_thinking"], False)

    def test_response_format_json_schema_unwrapped_for_template(self):
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        out = resolve_template_vars(
            request(
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "person", "schema": schema},
                }
            ),
            container(),
        )
        self.assertEqual(out["json_schema"], schema)

    def test_response_format_json_object_maps_to_object_schema(self):
        out = resolve_template_vars(
            request(response_format={"type": "json_object"}),
            container(),
        )
        self.assertEqual(out["json_schema"], {"type": "object"})

    def test_top_level_json_schema_mapped(self):
        schema = {"type": "object", "properties": {"x": {"type": "integer"}}}
        out = resolve_template_vars(request(json_schema=schema), container())
        self.assertEqual(out["json_schema"], schema)

    def test_template_vars_json_schema_beats_response_format(self):
        override = {"type": "object", "properties": {"custom": {"type": "boolean"}}}
        out = resolve_template_vars(
            request(
                response_format={"type": "json_object"},
                template_vars={"json_schema": override},
            ),
            container(),
        )
        self.assertEqual(out["json_schema"], override)


if __name__ == "__main__":
    unittest.main()
