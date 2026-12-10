import unittest

from common.config_models import ModelConfig
from endpoints.core.types.model import ModelLoadRequest


class TestPrefillControlsConfig(unittest.TestCase):
    def test_defaults_are_none(self):
        cfg = ModelConfig()
        self.assertIsNone(cfg.shared_chunk_size)
        self.assertIsNone(cfg.prefill_cooldown)

    def test_valid_values(self):
        cfg = ModelConfig(chunk_size=2048, shared_chunk_size=2048, prefill_cooldown=0)
        self.assertEqual(cfg.shared_chunk_size, 2048)
        self.assertEqual(cfg.prefill_cooldown, 0)

        req = ModelLoadRequest(model_name="m", shared_chunk_size=1024, prefill_cooldown=2)
        self.assertEqual(req.shared_chunk_size, 1024)
        self.assertEqual(req.prefill_cooldown, 2)

    def test_validation_rejects_bad_values(self):
        with self.assertRaises(Exception):
            ModelConfig(shared_chunk_size=300)
        with self.assertRaises(Exception):
            ModelConfig(prefill_cooldown=-1)


if __name__ == "__main__":
    unittest.main()
