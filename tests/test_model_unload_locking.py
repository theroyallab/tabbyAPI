"""Model load and unload calls serialize through common.model.load_lock."""

import asyncio
from contextlib import ExitStack
import pathlib
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from common import model, sampling
from endpoints.core.router import unload_model as unload_endpoint


class FakeContainer:
    draft_loads_separately = use_vision = False
    loaded = True

    def __init__(self, path, on_step, served_name=None):
        self.model_dir, self.model = path, object()
        self.served_model_name, self._on_step = served_name, on_step

    async def load_gen(self, progress_cb, **kwargs):
        yield 0, 1
        await self._on_step("load")
        yield 1, 1

    async def unload(self, **kwargs):
        await self._on_step("unload", self, kwargs)


class ModelUnloadLockingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.events, self.gates = [], {}
        self.overrides = sampling.SamplerOverridesContainer()
        self.model_a, self.model_b = pathlib.Path("/models/a"), pathlib.Path("/models/b")
        stack = ExitStack()
        self.addCleanup(stack.close)
        create = AsyncMock(side_effect=lambda path, *args, **kw: FakeContainer(path, self.on_step))
        hf_dir = AsyncMock(return_value=SimpleNamespace(generation_config=None))
        for target, attr, value in (
            (model, "container", None),
            (model, "load_lock", asyncio.Lock()),
            (model, "validate_backend", lambda *args, **kwargs: None),
            (model, "ExllamaV3Container", SimpleNamespace(create=create)),
            (model.HFModel, "from_directory", hf_dir),
            (sampling, "overrides_container", self.overrides),
        ):
            stack.enter_context(patch.object(target, attr, value, create=True))

    async def on_step(self, name, container=None, kwargs=None):
        self.events.append(name if kwargs is None else ("unload", kwargs.get("skip_wait")))
        if isinstance(gate := self.gates.pop(name, None), tuple):
            gate[0].set()
            await gate[1].wait()
        if container is not None:
            assert container.model is not None
            container.model = None
        if isinstance(gate, BaseException):
            raise gate

    async def run_blocked(self, first, tag, second=None, check=None):
        started, release = asyncio.Event(), asyncio.Event()
        self.gates[tag] = (started, release)
        first_task = asyncio.create_task(first)
        await asyncio.wait_for(started.wait(), 2)
        if second is None:
            first_task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(first_task, 2)
            return
        second_task = asyncio.create_task(second)
        await asyncio.sleep(0)
        assert not second_task.done() and (check is None or check())
        release.set()
        await asyncio.wait_for(asyncio.gather(first_task, second_task), 2)

    async def test_concurrent_unload_endpoint_serializes(self):
        container = FakeContainer(self.model_a, self.on_step, "alias-a")
        model.container = container
        self.overrides.model_overrides["temperature"] = 0.15

        def during_drain():
            return model.container is container and model.get_served_model_name() == "alias-a"

        await self.run_blocked(unload_endpoint(), "unload", unload_endpoint(), during_drain)
        assert self.events == [("unload", True)]
        assert model.container is None and not self.overrides.model_overrides

    async def test_queued_unload_skips_replacement_container(self):
        old = FakeContainer(self.model_a, self.on_step)
        replacement = FakeContainer(self.model_b, self.on_step)
        model.container = old
        async with model.load_lock:
            queued = asyncio.create_task(unload_endpoint())
            await asyncio.sleep(0)
            model.container = replacement
        await asyncio.wait_for(queued, 2)
        assert model.container is replacement and old.model is not None and self.events == []

    async def test_unload_waits_for_in_flight_load(self):
        load = model.load_model(self.model_b, inherit_defaults=False)
        unload = model.unload_model(skip_wait=True)
        await self.run_blocked(load, "load", unload, lambda: model.container is None)
        assert self.events == ["load", ("unload", True)] and model.container is None

    async def test_unload_drain_cancel_and_partial_teardown(self):
        container = FakeContainer(self.model_a, self.on_step)
        model.container = container
        self.overrides.model_overrides["temperature"] = 0.15
        await self.run_blocked(model.load_model(self.model_b, inherit_defaults=False), "unload")
        assert model.container is container and container.model and self.overrides.model_overrides
        self.gates["unload"] = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await model.unload_model(skip_wait=True)
        assert model.container is None and not (container.model or self.overrides.model_overrides)
