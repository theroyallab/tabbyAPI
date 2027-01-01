import unittest

from fastapi import HTTPException

from common import model  # noqa: F401 - initialize backend imports before the core router
from common.sampling import BaseSamplerRequest, overrides_container, overrides_from_dict
from endpoints.core import router
from endpoints.core.types.sampler_overrides import SamplerOverrideSwitchRequest


class SamplerOverrideSwitchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.addCleanup(overrides_from_dict, {})

    async def switch(self, overrides):
        await router.switch_sampler_override(SamplerOverrideSwitchRequest(overrides=overrides))

    async def test_valid_overrides_are_applied(self):
        await self.switch(
            {
                "temperature": {"override": 0.5, "force": True},
                "reasoning_override": {"temperature": {"override": 0.2}},
            }
        )

        self.assertEqual(BaseSamplerRequest(temperature=1.0).temperature, 0.5)
        self.assertEqual(
            overrides_container.effective_reasoning(), {"temperature": {"override": 0.2}}
        )

    async def test_malformed_overrides_are_rejected_and_keep_the_active_ones(self):
        active = {"temperature": {"override": 0.5}}
        malformed = (
            {"temperature": 0.7},
            {"temperature": {"force": True}},
            {"top_k": {"override": 40}, "temperature": [0.7]},
            {"reasoning_override": {"temperature": 0.7}},
        )

        for overrides in malformed:
            with self.subTest(overrides=overrides):
                overrides_from_dict(active)

                with self.assertRaises(HTTPException) as error:
                    await self.switch(overrides)

                self.assertEqual(error.exception.status_code, 400)
                self.assertEqual(overrides_container.overrides, active)
                self.assertEqual(BaseSamplerRequest().temperature, 0.5)


if __name__ == "__main__":
    unittest.main()
