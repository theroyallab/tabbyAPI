"""Tests for how the API process handles errors and the death of the EngineCore process."""

import asyncio
import multiprocessing as mp
from types import SimpleNamespace

import pytest

pytest.importorskip("exllamav3")

from backends.exllamav3.mp_engine import MPExllamaV3Container  # noqa: E402
from common.errors import GrammarParseError  # noqa: E402
from common.health import HealthManager  # noqa: E402
from common.sampling import BaseSamplerRequest  # noqa: E402


@pytest.fixture(autouse=True)
def clean_health():
    HealthManager.issues.clear()
    yield
    HealthManager.issues.clear()


class Engine:
    """A loaded container wired to real pipes, with the test acting as the engine process."""

    def __init__(self):
        self.cmd_rx, cmd_tx = mp.Pipe(duplex=False)
        res_rx, self.res_tx = mp.Pipe(duplex=False)
        c = MPExllamaV3Container.__new__(MPExllamaV3Container)
        c.loaded = True
        c.hf_model = SimpleNamespace(add_bos_token=lambda: False, eos_tokens=lambda: [2])
        c.tokenizer = SimpleNamespace(eos_token_id=2)
        c.encode_tokens = lambda *a, **k: [1, 2, 3]
        c.bos_token_id = None
        c.eos_token_id_list = [2]
        c.max_seq_len = 1024
        c.max_rq_tokens = None
        c.reasoning = False
        c.reasoning_end_token = None
        c.active_job_ids = {}
        c._queues = {}
        c._cmd_tx = cmd_tx
        c._res_rx = res_rx
        c._proc = None
        c._loop = asyncio.get_running_loop()
        self.reads = 0
        on_msg = c._on_engine_msg

        def counted():
            self.reads += 1
            on_msg()

        c._loop.add_reader(res_rx.fileno(), counted)
        self.container = c

    def request(self, request_id="r"):
        return asyncio.ensure_future(
            self.container.generate(request_id, "hi", BaseSamplerRequest())
        )

    async def started(self, count=1):
        """Wait until `count` requests have reached the engine's command pipe."""
        for _ in range(count):
            assert await asyncio.to_thread(self.cmd_rx.poll, 5)
            assert self.cmd_rx.recv()[0] == "enqueue"

    def die(self):
        self.cmd_rx.close()
        self.res_tx.close()


def error(request_id, error_type, message):
    return {
        "req_id": request_id,
        "stage": "error",
        "eos": True,
        "error_type": error_type,
        "error_msg": message,
    }


def run(test):
    async def main():
        await asyncio.wait_for(test(Engine()), 20)

    asyncio.run(main())


def test_engine_error_reaches_the_client_and_stays_contained():
    async def test(engine):
        task = engine.request()
        await engine.started()
        engine.res_tx.send(("batch", [error("r", "ValueError", "bad job")]))
        with pytest.raises(RuntimeError, match="ValueError: bad job"):
            await task
        assert engine.container.loaded
        assert not HealthManager.issues

    run(test)


def test_error_behind_queued_text_reaches_the_client():
    async def test(engine):
        task = engine.request()
        await engine.started()
        text = {"req_id": "r", "stage": "streaming", "eos": False, "text": "a", "token_ids": [5]}
        engine.res_tx.send(("batch", [text, error("r", "ValueError", "bad job")]))
        with pytest.raises(RuntimeError, match="ValueError: bad job"):
            await task

    run(test)


def test_request_errors_keep_their_type():
    """The endpoints answer 400 for these by type, so they must survive the process boundary."""

    async def test(engine):
        task = engine.request()
        await engine.started()
        engine.res_tx.send(("batch", [error("r", "GrammarParseError", "bad schema")]))
        with pytest.raises(GrammarParseError, match="^bad schema$"):
            await task

    run(test)


def test_engine_death_fails_requests_and_marks_unhealthy():
    async def test(engine):
        tasks = [engine.request("a"), engine.request("b")]
        await engine.started(2)
        engine.die()
        for result in await asyncio.gather(*tasks, return_exceptions=True):
            assert isinstance(result, RuntimeError) and "EngineCore" in str(result)
        await asyncio.sleep(0.2)
        assert not engine.container.loaded
        assert len(HealthManager.issues) == 1
        # A closed pipe stays readable, so a reader left in place would spin
        assert engine.reads == 1
        with pytest.raises(RuntimeError, match="not loaded"):
            await engine.request("c")
        assert not engine.container._queues and not engine.container.active_job_ids

    run(test)


def test_fatal_message_marks_unhealthy_with_the_cause():
    async def test(engine):
        task = engine.request()
        await engine.started()
        engine.res_tx.send(("fatal", "RuntimeError: CUDA out of memory\nTraceback: ..."))
        engine.die()
        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            await task
        await asyncio.sleep(0.2)
        assert not engine.container.loaded
        assert len(HealthManager.issues) == 1
        description = HealthManager.issues[0].description
        assert "CUDA out of memory" in description and "Traceback" not in description

    run(test)


def test_death_noticed_first_by_a_send():
    async def test(engine):
        engine.container._loop.remove_reader(engine.container._res_rx.fileno())
        engine.die()
        with pytest.raises(RuntimeError, match="EngineCore"):
            await engine.request()
        await asyncio.sleep(0)
        assert not engine.container.loaded
        assert len(HealthManager.issues) == 1
        assert not engine.container._queues and not engine.container.active_job_ids

    run(test)


def test_unload_after_death_and_normal_unload():
    async def test(engine):
        engine.die()
        await asyncio.sleep(0.2)
        await engine.container.unload()
        assert len(HealthManager.issues) == 1

        HealthManager.issues.clear()
        other = Engine()
        await other.container.unload()
        other.die()
        await asyncio.sleep(0.2)
        assert not HealthManager.issues

    run(test)


def test_unsupported_features_and_empty_mm_wrapper():
    async def run():
        eng = Engine()
        c = eng.container
        try:
            with pytest.raises(NotImplementedError, match="LoRAs"):
                await c.load_loras("/loras", loras=[{"name": "my-lora", "scaling": 1.0}])
            assert await c.load_loras("/loras", loras=[]) == {}

            with pytest.raises(NotImplementedError, match="multimodal"):
                async for _ in c.stream_generate(
                    "r_mm",
                    "hi",
                    BaseSamplerRequest(),
                    mm_embeddings=SimpleNamespace(content=[object()]),
                ):
                    pass

            with pytest.raises(NotImplementedError, match="return_logits"):
                async for _ in c.stream_generate(
                    "r_rl", "hi", BaseSamplerRequest(), return_logits=True
                ):
                    pass

            # Empty MultimodalEmbeddingWrapper (created on text-only chats when vision is on) must pass
            fut = asyncio.ensure_future(
                c.generate(
                    "r_empty_mm",
                    "hi",
                    BaseSamplerRequest(),
                    mm_embeddings=SimpleNamespace(content=[]),
                )
            )
            await asyncio.sleep(0)
            op, req_id, spec = eng.cmd_rx.recv()
            assert op == "enqueue" and req_id == "r_empty_mm"
            assert spec["max_new_tokens"] == c.max_seq_len - 3 - 1
            assert spec["token_healing"] is False
            eng.res_tx.send(
                (
                    "batch",
                    [
                        {
                            "req_id": "r_empty_mm",
                            "stage": "streaming",
                            "text": "ok",
                            "token_ids": [1],
                            "eos": True,
                        }
                    ],
                )
            )
            res = await fut
            assert res["text"] == "ok"
        finally:
            await c.unload()

    asyncio.run(run())


def test_token_healing_and_logprobs_passthrough():
    import math
    import torch
    from backends.exllamav3.mp_engine import _pack_result

    async def run():
        eng = Engine()
        c = eng.container
        c.tokenizer = SimpleNamespace(
            eos_token_id=2, get_id_to_piece_list=lambda _=True: ["<pad>", "hi", "bye", "!"]
        )
        try:
            chunks = []

            async def collect():
                async for ch in c.stream_generate(
                    "r_lp",
                    "hi",
                    BaseSamplerRequest(logprobs=True, top_logprobs=2, token_healing=True),
                ):
                    chunks.append(ch)

            task = asyncio.ensure_future(collect())
            await asyncio.sleep(0)
            op, req_id, spec = eng.cmd_rx.recv()
            assert op == "enqueue" and req_id == "r_lp"
            assert spec["token_healing"] is True

            packed = _pack_result(
                "r_lp",
                {
                    "stage": "streaming",
                    "text": "hi",
                    "token_ids": torch.tensor([[1]], dtype=torch.long),
                    "token_probs": torch.tensor([[0.5]], dtype=torch.float),
                    "top_k_tokens": torch.tensor([[[1, 2]]], dtype=torch.long),
                    "top_k_probs": torch.tensor([[[0.5, 0.25]]], dtype=torch.float),
                    "eos": True,
                },
            )
            eng.res_tx.send(("batch", [packed]))
            await task
            lp = chunks[0]["logprobs_content"]
            assert len(lp) == 1
            assert lp[0].token == "hi" and lp[0].token_id == 1
            assert math.isclose(lp[0].logprob, math.log(0.5), rel_tol=1e-5)
            assert len(lp[0].top_logprobs) == 2
            assert lp[0].top_logprobs[1].token == "bye"
        finally:
            await c.unload()

    asyncio.run(run())


def test_max_rq_tokens_reservation_when_max_tokens_missing():
    async def run():
        eng = Engine()
        c = eng.container
        c.max_seq_len = 4096
        c.max_rq_tokens = 512
        try:
            # Missing max_tokens -> fills context (4092), must chunk-reserve 512 (not None)
            fut1 = asyncio.ensure_future(c.generate("r_auto", "hi", BaseSamplerRequest()))
            await asyncio.sleep(0)
            _, _, spec1 = eng.cmd_rx.recv()
            assert spec1["max_new_tokens"] == 4096 - 3 - 1
            assert spec1["max_rq_tokens"] == 512
            eng.res_tx.send(
                (
                    "batch",
                    [
                        {
                            "req_id": "r_auto",
                            "stage": "streaming",
                            "text": "a",
                            "token_ids": [1],
                            "eos": True,
                        }
                    ],
                )
            )
            await fut1

            # Explicit small max_tokens <= max_rq_tokens -> reserve exact (None)
            fut2 = asyncio.ensure_future(
                c.generate("r_small", "hi", BaseSamplerRequest(max_tokens=100))
            )
            await asyncio.sleep(0)
            cmd = eng.cmd_rx.recv()
            while cmd[0] != "enqueue":
                cmd = eng.cmd_rx.recv()
            _, _, spec2 = cmd
            assert spec2["max_new_tokens"] == 100
            assert spec2["max_rq_tokens"] is None
            eng.res_tx.send(
                (
                    "batch",
                    [
                        {
                            "req_id": "r_small",
                            "stage": "streaming",
                            "text": "b",
                            "token_ids": [1],
                            "eos": True,
                        }
                    ],
                )
            )
            await fut2
        finally:
            await c.unload()

    asyncio.run(run())


def test_token_healing_respects_can_heal():
    async def run():
        eng = Engine()
        c = eng.container
        try:
            # Prompt ends in stop token (2) -> healing must be disabled
            c.encode_tokens = lambda *a, **k: [1, 2]
            fut1 = asyncio.ensure_future(
                c.generate("r_stop", "hi", BaseSamplerRequest(token_healing=True))
            )
            await asyncio.sleep(0)
            _, _, spec1 = eng.cmd_rx.recv()
            assert spec1["token_healing"] is False
            eng.res_tx.send(
                (
                    "batch",
                    [
                        {
                            "req_id": "r_stop",
                            "stage": "streaming",
                            "text": "a",
                            "token_ids": [1],
                            "eos": True,
                        }
                    ],
                )
            )
            await fut1

            # Prompt ends in non-stop token (3) -> healing enabled
            c.encode_tokens = lambda *a, **k: [1, 3]
            fut2 = asyncio.ensure_future(
                c.generate("r_ok", "hi", BaseSamplerRequest(token_healing=True))
            )
            await asyncio.sleep(0)
            cmd = eng.cmd_rx.recv()
            while cmd[0] != "enqueue":
                cmd = eng.cmd_rx.recv()
            _, _, spec2 = cmd
            assert spec2["token_healing"] is True
            eng.res_tx.send(
                (
                    "batch",
                    [
                        {
                            "req_id": "r_ok",
                            "stage": "streaming",
                            "text": "b",
                            "token_ids": [1],
                            "eos": True,
                        }
                    ],
                )
            )
            await fut2
        finally:
            await c.unload()

    asyncio.run(run())


def test_load_model_fallback_for_vision_and_config_loras(monkeypatch, tmp_path):
    import common.model as cm
    from backends.exllamav3 import model as exl3_model
    from backends.exllamav3 import mp_engine

    calls = []

    class _DummyContainer:
        model = None
        use_vision = False
        draft_loads_separately = False

        async def load_gen(self, callback, **kwargs):
            yield 0, 1
            yield 1, 1

    async def fake_sp_create(*args, **kwargs):
        calls.append("single")
        return _DummyContainer()

    async def fake_mp_create(*args, **kwargs):
        calls.append("mp")
        return _DummyContainer()

    monkeypatch.setenv("TABBY_MP_ENGINE", "1")
    monkeypatch.setattr(cm, "ExllamaV3Container", SimpleNamespace(create=fake_sp_create))
    monkeypatch.setattr(mp_engine.MPExllamaV3Container, "create", staticmethod(fake_mp_create))

    async def fake_from_dir(p):
        return SimpleNamespace(quant_method=lambda: "exl3", generation_config=None)

    monkeypatch.setattr(cm.HFModel, "from_directory", staticmethod(fake_from_dir))
    monkeypatch.setattr(cm, "unload_model", lambda: asyncio.sleep(0))

    model_dir = tmp_path / "m"
    model_dir.mkdir()
    orig_loras = cm.config.lora.loras

    async def run():
        # 1. Vision configured -> falls back to single-process
        cm.config.lora.loras = None
        calls.clear()
        await cm.load_model(model_dir, vision=True)
        assert calls == ["single"]

        # 2. Startup LoRAs in config.lora.loras -> falls back to single-process
        cm.config.lora.loras = [SimpleNamespace(name="l1", scaling=1.0)]
        calls.clear()
        await cm.load_model(model_dir, vision=False)
        assert calls == ["single"]

        # 3. Neither vision nor LoRAs -> uses MPExllamaV3Container
        cm.config.lora.loras = None
        calls.clear()
        await cm.load_model(model_dir, vision=False)
        assert calls == ["mp"]

    try:
        asyncio.run(run())
    finally:
        cm.config.lora.loras = orig_loras
        cm.container = None


def test_http_400_on_unsupported_mp_routes(monkeypatch, tmp_path):
    from fastapi import HTTPException
    import common.model as cm
    from endpoints.core import router as core_router
    from endpoints.OAI.utils import chat_completion as cc

    async def run():
        eng = Engine()
        c = eng.container
        try:
            # 1. POST /v1/lora/load -> HTTP 400 (not unhandled 500)
            monkeypatch.setattr(cm, "container", c)
            lora_dir = tmp_path / "loras"
            lora_dir.mkdir()
            monkeypatch.setattr(core_router.config.lora, "lora_dir", str(lora_dir))
            req = core_router.LoraLoadRequest(loras=[{"name": "adapter1", "scaling": 1.0}])
            with pytest.raises(HTTPException) as exc_lora:
                await core_router.load_lora(req)
            assert exc_lora.value.status_code == 400
            assert "TABBY_MP_ENGINE=1" in str(exc_lora.value.detail)

            # 2. Chat completion catching NotImplementedError -> HTTP 400 (not 503)
            async def fake_collector(*args, **kwargs):
                return NotImplementedError(
                    "TABBY_MP_ENGINE=1 does not support multimodal/vision inputs"
                )

            monkeypatch.setattr(cc, "_chat_stream_collector", fake_collector)
            monkeypatch.setattr(cc, "_resolve_start_in_reasoning", lambda prompt, data: False)
            dummy_req = SimpleNamespace(state=SimpleNamespace(id="req1", request_id="req1"))
            dummy_data = SimpleNamespace(
                n=1,
                model_dump=lambda **k: {},
                model_copy=lambda **k: SimpleNamespace(),
            )
            dummy_dh = SimpleNamespace(cleanup=lambda: asyncio.sleep(0))
            with pytest.raises(HTTPException) as exc_chat:
                await cc.generate_chat_completion(
                    prompt="hi",
                    embeddings=None,
                    data=dummy_data,
                    request=dummy_req,
                    model_path=tmp_path,
                    disconnect_handler=dummy_dh,
                )
            assert exc_chat.value.status_code == 400
            assert "TABBY_MP_ENGINE=1" in str(exc_chat.value.detail)
        finally:
            cm.container = None
            await c.unload()

    asyncio.run(run())
