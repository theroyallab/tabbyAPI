import asyncio
import pathlib
import tempfile
import unittest
from types import SimpleNamespace

from common import model
from common.config_models import ModelConfig
from common.tabby_config import config
from endpoints.core.types.model import ModelCard, ModelLoadRequest
from endpoints.core.utils.model import (
    get_current_model,
    get_current_model_list,
    get_load_option_schema,
)
from endpoints.OAI.utils.common_ import _is_loaded_model


class ServedModelNameTests(unittest.TestCase):
    """Per-load served_model_name replaces the folder name clients see for the loaded model."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.tmp.name)
        self.model_dir = root / "gemma-4-12B-it-exl3-4.00bpw"
        self.model_dir.mkdir()

        self.original_container = model.container
        self.original_model_dir = config.model.model_dir
        self.original_served = config.model.served_model_name
        self.original_defaults = dict(config.model_defaults)
        config.model.model_dir = str(root)
        config.model.served_model_name = None
        config.model_defaults = {}
        model.container = SimpleNamespace(
            model_dir=self.model_dir.resolve(),
            loaded=True,
            max_seq_len=4096,
            served_model_name=None,
            model_info=lambda: ModelCard(id=self.model_dir.name),
        )

    def tearDown(self):
        model.container = self.original_container
        config.model.model_dir = self.original_model_dir
        config.model.served_model_name = self.original_served
        config.model_defaults = self.original_defaults
        self.tmp.cleanup()

    def test_defaults_to_folder_name(self):
        self.assertEqual(model.get_served_model_name(), self.model_dir.name)
        self.assertEqual(get_current_model().id, self.model_dir.name)

    def test_served_name_replaces_folder_name(self):
        model.container.served_model_name = "My Model 1.1"
        self.assertEqual(model.get_served_model_name(), "My Model 1.1")
        self.assertEqual(model.get_served_model_name(self.model_dir), "My Model 1.1")
        self.assertEqual(get_current_model().id, "My Model 1.1")

    def test_current_model_list_uses_served_name(self):
        model.container.served_model_name = "My Model 1.1"
        models = asyncio.run(get_current_model_list())
        self.assertEqual([m.id for m in models.data], ["My Model 1.1"])

    def test_swap_without_served_name_does_not_leak_config_value(self):
        config.model.served_model_name = "Startup Alias"
        # Loaded container has served_model_name=None (e.g., swapped via /v1/model/load)
        self.assertEqual(model.get_served_model_name(), self.model_dir.name)
        self.assertEqual(get_current_model().id, self.model_dir.name)
        models = asyncio.run(get_current_model_list())
        self.assertEqual([m.id for m in models.data], [self.model_dir.name])
        self.assertFalse(_is_loaded_model("Startup Alias"))

    def test_no_container_returns_none_even_if_config_set(self):
        model.container = None
        self.assertIsNone(model.get_served_model_name())
        config.model.served_model_name = "Startup Alias"
        self.assertIsNone(model.get_served_model_name())

    def test_whitespace_only_served_name_normalizes_to_none(self):
        self.assertIsNone(ModelConfig(served_model_name="   ").served_model_name)
        self.assertEqual(ModelConfig(served_model_name="  foo  ").served_model_name, "foo")
        self.assertIsNone(
            ModelLoadRequest(model_name="m", served_model_name="   ").served_model_name
        )
        self.assertEqual(
            ModelLoadRequest(model_name="m", served_model_name="  bar  ").served_model_name,
            "bar",
        )
        model.container.served_model_name = "   "
        self.assertEqual(model.get_served_model_name(), self.model_dir.name)
        self.assertFalse(_is_loaded_model("   "))

    def test_requests_naming_served_name_are_the_loaded_model(self):
        self.assertFalse(_is_loaded_model("My Model 1.1"))
        model.container.served_model_name = "My Model 1.1"
        self.assertTrue(_is_loaded_model("My Model 1.1"))
        self.assertTrue(_is_loaded_model(self.model_dir.name))
        self.assertFalse(_is_loaded_model("other-model"))

    def test_per_load_precedence_with_tabby_config_and_request(self):
        (self.model_dir / model.MODEL_CONFIG_FILE).write_text(
            "model:\n  served_model_name: FromTabbyConfig\n",
            encoding="utf8",
        )
        config.model_defaults = {"served_model_name": "FromDefaults"}

        # Startup load: tabby_config.yml overrides config.yml
        startup = asyncio.run(
            model.apply_load_defaults(
                self.model_dir, request_wins=False, served_model_name="FromConfig"
            )
        )
        self.assertEqual(startup["served_model_name"], "FromTabbyConfig")

        # API load omitting served_model_name: tabby_config.yml beats use_as_default
        api_default = asyncio.run(model.apply_load_defaults(self.model_dir, request_wins=True))
        self.assertEqual(api_default["served_model_name"], "FromTabbyConfig")

        # API load specifying served_model_name: request wins over tabby_config.yml
        api_override = asyncio.run(
            model.apply_load_defaults(
                self.model_dir, request_wins=True, served_model_name="FromRequest"
            )
        )
        self.assertEqual(api_override["served_model_name"], "FromRequest")

    def test_load_option_schema_exposes_served_model_name(self):
        fields = {f.name: f for g in get_load_option_schema().groups for f in g.fields}
        self.assertIn("served_model_name", fields)
        self.assertEqual(fields["served_model_name"].type, "string")


if __name__ == "__main__":
    unittest.main()
