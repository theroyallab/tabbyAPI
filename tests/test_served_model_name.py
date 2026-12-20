import asyncio
import pathlib
import tempfile
import unittest
from types import SimpleNamespace

from common import model
from common.tabby_config import config
from endpoints.core.types.model import ModelCard
from endpoints.core.utils.model import get_current_model, get_current_model_list
from endpoints.OAI.utils.common_ import _is_loaded_model


class ServedModelNameTests(unittest.TestCase):
    """model.served_model_name replaces the folder name clients see for the loaded model."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.tmp.name)
        self.model_dir = root / "gemma-4-12B-it-exl3-4.00bpw"
        self.model_dir.mkdir()

        self.original_container = model.container
        self.original_model_dir = config.model.model_dir
        self.original_served = config.model.served_model_name
        config.model.model_dir = str(root)
        config.model.served_model_name = None
        model.container = SimpleNamespace(
            model_dir=self.model_dir.resolve(),
            loaded=True,
            max_seq_len=4096,
            model_info=lambda: ModelCard(id=self.model_dir.name),
        )

    def tearDown(self):
        model.container = self.original_container
        config.model.model_dir = self.original_model_dir
        config.model.served_model_name = self.original_served
        self.tmp.cleanup()

    def test_defaults_to_folder_name(self):
        self.assertEqual(model.get_served_model_name(), self.model_dir.name)
        self.assertEqual(get_current_model().id, self.model_dir.name)

    def test_served_name_replaces_folder_name(self):
        config.model.served_model_name = "My Model 1.1"
        self.assertEqual(model.get_served_model_name(), "My Model 1.1")
        self.assertEqual(model.get_served_model_name(self.model_dir), "My Model 1.1")
        self.assertEqual(get_current_model().id, "My Model 1.1")

    def test_current_model_list_uses_served_name(self):
        config.model.served_model_name = "My Model 1.1"
        models = asyncio.run(get_current_model_list())
        self.assertEqual([m.id for m in models.data], ["My Model 1.1"])

    def test_no_container(self):
        model.container = None
        self.assertIsNone(model.get_served_model_name())

    def test_requests_naming_served_name_are_the_loaded_model(self):
        self.assertFalse(_is_loaded_model("My Model 1.1"))
        config.model.served_model_name = "My Model 1.1"
        self.assertTrue(_is_loaded_model("My Model 1.1"))
        self.assertTrue(_is_loaded_model(self.model_dir.name))
        self.assertFalse(_is_loaded_model("other-model"))


if __name__ == "__main__":
    unittest.main()
