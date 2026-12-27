"""Tests for LoRA loading and unloading on the ExLlamaV3 container."""

import asyncio
import pathlib
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

pytest.importorskip("exllamav3")

import backends.exllamav3.model as model_module  # noqa: E402
from backends.exllamav3.model import ExllamaV3Container, LoadedLora  # noqa: E402
from common import auth, model as common_model  # noqa: E402
from common.tabby_config import config  # noqa: E402
from endpoints.core.utils.lora import get_active_loras, get_lora_list  # noqa: E402
from endpoints.server import setup_app  # noqa: E402


class FakeAdapter:
    def __init__(self, name, scaling, target_modules):
        self.name = name
        # The effective factor differs from the requested scaling in real adapters
        self.lora_scaling = scaling * 0.5
        self.target_modules = target_modules
        self.unloads = 0

    def unload(self):
        self.unloads += 1


class FakeGenerator:
    def __init__(self, **kwargs):
        self.closed = False
        self.error = None
        self.generator = SimpleNamespace(max_batch_size=4, recurrent_cache=None)

    async def close(self):
        self.closed = True


@pytest.fixture
def fake_lora(monkeypatch):
    class FakeLoRA:
        missing = set()
        no_match = set()
        calls = []
        adapters = {}

        @staticmethod
        def from_directory(model, directory, lora_scaling):
            name = pathlib.PurePath(directory).name
            FakeLoRA.calls.append((model, directory, lora_scaling))
            if name in FakeLoRA.missing:
                raise FileNotFoundError(directory)

            target_modules = [] if name in FakeLoRA.no_match else ["q_proj"]
            adapter = FakeAdapter(name, lora_scaling, target_modules)
            FakeLoRA.adapters[name] = adapter
            return adapter

    monkeypatch.setattr(model_module, "LoRA", FakeLoRA)
    return FakeLoRA


@pytest.fixture
def built(monkeypatch):
    """The generators constructed by create_generator, in order."""

    generators = []

    class RecordingGenerator(FakeGenerator):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            generators.append(self)

    monkeypatch.setattr(model_module, "AsyncGenerator", RecordingGenerator)
    return generators


def make_container():
    container = ExllamaV3Container.__new__(ExllamaV3Container)
    container.loaded = True
    container.load_lock = asyncio.Lock()
    container.load_condition = asyncio.Condition()
    container.active_job_ids = {}
    container.generator = FakeGenerator()
    container.model = SimpleNamespace(unloads=0)
    container.model.unload = lambda: setattr(
        container.model, "unloads", container.model.unloads + 1
    )
    container.cache = None
    container.draft_model = None
    container.draft_cache = None
    container.tokenizer = None
    container.max_batch_size = 4
    container.chunk_size = 1024
    container.draft_num_tokens = None
    container.dynamic_draft = False
    container.ngram_match_min = 0
    container.hybrid_draft_tokens = 0
    container.draft_max_rows = 0
    container.sparse_draft_head = 0
    container.recurrent_checkpoint_interval = None
    container.recurrent_checkpoint_interval_pp = None
    container.use_tp = False
    container.disk_cache_kwargs = {}
    container.loras = []
    container.initial_loras = []
    container.lora_dir = None
    container.model_dir = pathlib.Path("/models/fake")
    container.warmup_enabled = False
    return container


def test_load_two_loras_rebuilds_the_generator_once(tmp_path, fake_lora, built, monkeypatch):
    container = make_container()
    old = container.generator
    monkeypatch.setattr(common_model, "container", container)

    result = asyncio.run(
        container.load_loras(
            tmp_path,
            loras=[{"name": "alpha", "scaling": 0.8}, {"name": "beta"}],
        )
    )

    assert result == {"success": ["alpha", "beta"], "failure": []}

    # The adapters are loaded from their own folders at the requested scaling
    assert fake_lora.calls == [
        (container.model, str(tmp_path / "alpha"), 0.8),
        (container.model, str(tmp_path / "beta"), 1.0),
    ]

    # The API reports what was requested, not the adapter's effective factor
    cards = get_active_loras().data
    assert [(card.id, card.scaling) for card in cards] == [("alpha", 0.8), ("beta", 1.0)]

    # One rebuild for the whole batch, with the old generator retired
    assert len(built) == 1
    assert container.generator is built[0]
    assert old.closed
    assert not built[0].closed
    assert not container.load_lock.locked()


def test_partial_failure_keeps_only_the_good_adapter(tmp_path, fake_lora, built):
    fake_lora.missing = {"gone"}
    fake_lora.no_match = {"other-base"}
    container = make_container()

    result = asyncio.run(
        container.load_loras(
            tmp_path,
            loras=[
                {"name": "good", "scaling": 1.0},
                {"name": "gone"},
                {"scaling": 1.0},
                {"name": "other-base"},
            ],
        )
    )

    # The nameless entry is skipped, not reported as a failed None
    assert result == {"success": ["good"], "failure": ["gone", "other-base"]}
    assert [lora.name for lora in container.get_loras()] == ["good"]

    # An adapter that matched no layers is detached from the model again
    assert fake_lora.adapters["other-base"].unloads == 1
    assert fake_lora.adapters["good"].unloads == 0
    assert len(built) == 1
    assert not container.load_lock.locked()


def test_all_failed_leaves_the_generator_and_its_cache_alone(tmp_path, fake_lora, built):
    fake_lora.missing = {"gone"}
    container = make_container()
    old = container.generator

    result = asyncio.run(container.load_loras(tmp_path, loras=[{"name": "gone"}]))

    assert result == {"success": [], "failure": ["gone"]}
    assert container.generator is old
    assert not old.closed
    assert built == []
    assert not container.load_lock.locked()


@pytest.mark.parametrize(
    "attribute, value",
    [("use_tp", True), ("disk_cache_kwargs", {"disk_cache_dir": "/tmp/cache"})],
)
def test_unsupported_configurations_fail_every_lora(tmp_path, fake_lora, built, attribute, value):
    container = make_container()
    old = container.generator
    setattr(container, attribute, value)

    result = asyncio.run(
        container.load_loras(
            tmp_path,
            loras=[{"name": "alpha"}, {"scaling": 1.0}, {"name": "beta", "scaling": 0.5}],
        )
    )

    assert result == {"success": [], "failure": ["alpha", "beta"]}
    assert fake_lora.calls == []
    assert container.get_loras() == []
    assert container.generator is old
    assert not old.closed
    assert built == []
    assert not container.load_lock.locked()


def test_unload_loras_detaches_every_adapter_and_keeps_the_model(fake_lora, built):
    container = make_container()
    old = container.generator
    adapters = [FakeAdapter("alpha", 1.0, ["q_proj"]), FakeAdapter("beta", 1.0, ["q_proj"])]
    container.loras = [LoadedLora(name=a.name, scaling=1.0, lora=a) for a in adapters]

    asyncio.run(container.unload(loras_only=True))

    assert [adapter.unloads for adapter in adapters] == [1, 1]
    assert container.get_loras() == []
    assert container.model is not None
    assert container.model.unloads == 0
    assert container.loaded

    # The prompt cache goes with the adapters
    assert len(built) == 1
    assert container.generator is built[0]
    assert old.closed
    assert not container.load_lock.locked()

    # Nothing left to unload: no adapter is touched twice, no needless rebuild
    asyncio.run(container.unload(loras_only=True))

    assert [adapter.unloads for adapter in adapters] == [1, 1]
    assert len(built) == 1
    assert container.generator is built[0]
    assert not built[0].closed
    assert not container.load_lock.locked()


def test_waiting_requests_are_released_once_loras_are_loaded(tmp_path, fake_lora, built):
    container = make_container()

    async def scenario():
        # A running request keeps the load waiting for it, with the lock held
        container.active_job_ids["req"] = None
        loading = asyncio.create_task(container.load_loras(tmp_path, loras=[{"name": "alpha"}]))
        await asyncio.sleep(0.05)
        assert container.load_lock.locked()

        # What stream_generate does before it accepts a request
        async def request():
            async with container.load_condition:
                await container.load_condition.wait_for(lambda: not container.load_lock.locked())

        waiting = asyncio.create_task(request())
        await asyncio.sleep(0.05)
        assert not waiting.done()

        container.active_job_ids.clear()
        result = await loading
        await asyncio.wait_for(waiting, timeout=1)
        return result

    result = asyncio.run(scenario())

    assert result == {"success": ["alpha"], "failure": []}
    assert not container.load_lock.locked()


def test_load_loras_replaces_existing_atomically_with_one_rebuild(
    tmp_path, fake_lora, built, monkeypatch
):
    container = make_container()
    old_gen = container.generator
    old_adapter = FakeAdapter("alpha", 1.0, ["q_proj"])
    container.loras = [LoadedLora(name="alpha", scaling=1.0, lora=old_adapter)]
    monkeypatch.setattr(common_model, "container", container)

    cancelled = []

    class FakeJob:
        async def cancel(self):
            cancelled.append(True)
            container.active_job_ids.clear()

    container.active_job_ids["req-1"] = FakeJob()

    result = asyncio.run(
        common_model.load_loras(
            tmp_path,
            loras=[{"name": "beta", "scaling": 0.6}],
            skip_wait=True,
        )
    )

    assert result == {"success": ["beta"], "failure": []}
    assert cancelled == [True]
    assert old_adapter.unloads == 1
    assert [(l.name, l.scaling) for l in container.get_loras()] == [("beta", 0.6)]
    # Single generator rebuild for the entire swap
    assert len(built) == 1
    assert old_gen.closed
    assert container.generator is built[0]
    assert not container.load_lock.locked()


@pytest.mark.parametrize(
    "attribute, value",
    [("use_tp", True), ("disk_cache_kwargs", {"disk_cache_dir": "/tmp/cache"})],
)
def test_incompatible_load_preserves_existing_loras(
    tmp_path, fake_lora, built, monkeypatch, attribute, value
):
    container = make_container()
    old_gen = container.generator
    existing = FakeAdapter("alpha", 1.0, ["q_proj"])
    container.loras = [LoadedLora(name="alpha", scaling=1.0, lora=existing)]
    setattr(container, attribute, value)
    monkeypatch.setattr(common_model, "container", container)

    result = asyncio.run(common_model.load_loras(tmp_path, loras=[{"name": "beta"}]))

    assert result == {"success": [], "failure": ["beta"]}
    assert existing.unloads == 0
    assert [l.name for l in container.get_loras()] == ["alpha"]
    assert container.generator is old_gen
    assert not old_gen.closed
    assert built == []


def test_all_failed_replacement_rebuilds_generator_after_clearing_previous(
    tmp_path, fake_lora, built
):
    fake_lora.missing = {"gone"}
    container = make_container()
    old_gen = container.generator
    existing = FakeAdapter("alpha", 1.0, ["q_proj"])
    container.loras = [LoadedLora(name="alpha", scaling=1.0, lora=existing)]

    result = asyncio.run(container.load_loras(tmp_path, loras=[{"name": "gone"}]))

    assert result == {"success": [], "failure": ["gone"]}
    assert existing.unloads == 1
    assert container.get_loras() == []
    # Previous adapted cache must still be dropped
    assert len(built) == 1
    assert old_gen.closed
    assert container.generator is built[0]


def test_path_traversal_and_absolute_paths_are_rejected(tmp_path, fake_lora, built):
    container = make_container()
    outside_abs = str((tmp_path.parent / "secret").resolve())

    result = asyncio.run(
        container.load_loras(
            tmp_path,
            loras=[
                {"name": "../outside"},
                {"name": "sub/../../outside"},
                {"name": outside_abs},
                {"name": "."},
                {"name": "nested/good", "scaling": 0.75},
            ],
        )
    )

    assert result == {
        "success": ["nested/good"],
        "failure": ["../outside", "sub/../../outside", outside_abs, "."],
    }
    assert fake_lora.calls == [
        (container.model, str((tmp_path / "nested" / "good").resolve()), 0.75)
    ]
    assert [(l.name, l.scaling) for l in container.get_loras()] == [("nested/good", 0.75)]
    assert len(built) == 1


def test_load_gen_attaches_initial_loras_before_warmup_and_generator(tmp_path, built, monkeypatch):
    events = []

    class OrderTrackingLoRA:
        @staticmethod
        def from_directory(model, directory, lora_scaling):
            name = pathlib.PurePath(directory).name
            events.append(f"lora:{name}:{lora_scaling}")
            return FakeAdapter(name, lora_scaling, ["q_proj"])

    monkeypatch.setattr(model_module, "LoRA", OrderTrackingLoRA)

    container = make_container()
    container.loaded = False
    container.generator = None
    container.warmup_enabled = True
    container.lora_dir = tmp_path
    container.initial_loras = [{"name": "alpha", "scaling": 0.5}]

    def fake_load_model_sync(progress_callback=None):
        events.append("load_model")
        yield (1, 1)

    async def fake_warmup_gen():
        events.append("warmup")
        yield (1, 1)

    orig_create_gen = container.create_generator

    async def tracking_create_gen(*args, **kwargs):
        events.append("create_generator")
        await orig_create_gen(*args, **kwargs)

    container.load_model_sync = fake_load_model_sync
    container.warmup_gen = fake_warmup_gen
    container.create_generator = tracking_create_gen

    async def run():
        progress = []
        async for item in container.load_gen():
            progress.append(item)
        return progress

    progress = asyncio.run(run())

    assert progress == [(1, 1), (1, 1)]
    assert events == ["load_model", "lora:alpha:0.5", "warmup", "create_generator"]
    assert [(l.name, l.scaling) for l in container.get_loras()] == [("alpha", 0.5)]
    assert len(built) == 1
    assert container.loaded


def test_get_lora_list_handles_missing_dir_and_filters_peft_folders(tmp_path):
    missing = tmp_path / "does_not_exist"
    assert get_lora_list(missing).data == []

    lora_root = tmp_path / "loras"
    (lora_root / "flat_lora").mkdir(parents=True)
    (lora_root / "flat_lora" / "adapter_config.json").write_text("{}")

    (lora_root / "group" / "nested_lora").mkdir(parents=True)
    (lora_root / "group" / "nested_lora" / "adapter_config.json").write_text("{}")
    # Sub-checkpoints inside an adapter folder must not be listed separately
    (lora_root / "group" / "nested_lora" / "checkpoint-100").mkdir(parents=True)
    (lora_root / "group" / "nested_lora" / "checkpoint-100" / "adapter_config.json").write_text(
        "{}"
    )

    # Non-PEFT folders and hidden folders are ignored
    (lora_root / "notes").mkdir(parents=True)
    (lora_root / "notes" / "readme.txt").write_text("hi")
    (lora_root / ".hidden").mkdir(parents=True)
    (lora_root / ".hidden" / "adapter_config.json").write_text("{}")

    listed = get_lora_list(lora_root)
    assert [card.id for card in listed.data] == ["flat_lora", "group/nested_lora"]


def _make_peft_dir(root: pathlib.Path, rel: str):
    path = root / rel
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_config.json").write_text("{}")


def test_lora_http_endpoints_and_status(tmp_path, fake_lora, built, monkeypatch):
    container = make_container()
    monkeypatch.setattr(common_model, "container", container)
    monkeypatch.setattr(auth, "DISABLE_AUTH", True)

    missing_dir = tmp_path / "missing_loras"
    monkeypatch.setattr(config.lora, "lora_dir", str(missing_dir))
    client = TestClient(setup_app())

    # Missing lora_dir returns empty list cleanly (no 500)
    resp = client.get("/v1/loras")
    assert resp.status_code == 200
    assert resp.json()["data"] == []

    lora_root = tmp_path / "loras"
    _make_peft_dir(lora_root, "alpha")
    _make_peft_dir(lora_root, "group/beta")
    monkeypatch.setattr(config.lora, "lora_dir", str(lora_root))

    resp = client.get("/v1/loras")
    assert resp.status_code == 200
    assert [item["id"] for item in resp.json()["data"]] == ["alpha", "group/beta"]

    # Load and inspect via /v1/lora and /v1/status
    load_resp = client.post(
        "/v1/lora/load",
        json={"loras": [{"name": "alpha", "scaling": 0.8}]},
    )
    assert load_resp.status_code == 200
    assert load_resp.json() == {"success": ["alpha"], "failure": []}

    active_resp = client.get("/v1/lora")
    assert active_resp.status_code == 200
    assert [(i["id"], i["scaling"]) for i in active_resp.json()["data"]] == [("alpha", 0.8)]

    status_resp = client.get("/v1/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["loras"] == [{"name": "alpha", "scaling": 0.8}]

    # Empty-body POST /v1/lora/unload stays backwards-compatible
    unload_resp = client.post("/v1/lora/unload")
    assert unload_resp.status_code == 200
    assert client.get("/v1/status").json()["loras"] == []

    # JSON body with skip_queue is forwarded to container.unload
    seen_skip_wait = []
    orig_unload = container.unload

    async def spy_unload(*args, **kwargs):
        seen_skip_wait.append(kwargs.get("skip_wait"))
        return await orig_unload(*args, **kwargs)

    container.unload = spy_unload
    assert client.post("/v1/lora/unload", json={"skip_queue": True}).status_code == 200
    assert seen_skip_wait == [True]


def test_llama_lora_adapters_endpoints_and_permissions(tmp_path, fake_lora, built, monkeypatch):
    lora_root = tmp_path / "loras"
    _make_peft_dir(lora_root, "alpha")
    _make_peft_dir(lora_root, "group/beta")

    container = make_container()
    monkeypatch.setattr(common_model, "container", container)
    monkeypatch.setattr(config.lora, "lora_dir", str(lora_root))
    monkeypatch.setattr(auth, "DISABLE_AUTH", False)
    monkeypatch.setattr(auth, "AUTH_KEYS", auth.AuthKeys(api_key="api", admin_key="admin"))

    client = TestClient(setup_app())
    api_headers = {"Authorization": "Bearer api"}
    admin_headers = {"Authorization": "Bearer admin"}

    # Admin sees full deterministic catalog with scale 0.0
    resp = client.get("/lora-adapters", headers=admin_headers)
    assert resp.status_code == 200
    assert resp.json() == [
        {"id": 0, "path": "alpha", "scale": 0.0},
        {"id": 1, "path": "group/beta", "scale": 0.0},
    ]

    # Non-admin only sees active adapters (none yet) and cannot POST
    assert client.get("/lora-adapters", headers=api_headers).json() == []
    assert client.post("/lora-adapters", headers=api_headers, json=[]).status_code == 401

    # Enable adapter 1 by id
    resp = client.post(
        "/lora-adapters",
        headers=admin_headers,
        json=[{"id": 1, "scale": 0.75}],
    )
    assert resp.status_code == 200
    assert resp.json() == [
        {"id": 0, "path": "alpha", "scale": 0.0},
        {"id": 1, "path": "group/beta", "scale": 0.75},
    ]
    assert client.get("/lora-adapters", headers=api_headers).json() == [
        {"id": 0, "path": "group/beta", "scale": 0.75},
    ]

    # Stack both adapters atomically (one additional generator rebuild)
    before_builds = len(built)
    resp = client.post(
        "/lora-adapters",
        headers=admin_headers,
        json=[{"id": 0, "scale": 1.0}, {"id": 1, "scale": 0.5}],
    )
    assert resp.status_code == 200
    assert resp.json() == [
        {"id": 0, "path": "alpha", "scale": 1.0},
        {"id": 1, "path": "group/beta", "scale": 0.5},
    ]
    assert len(built) == before_builds + 1

    # Scale 0.0 (or empty array) disables all adapters
    resp = client.post(
        "/lora-adapters",
        headers=admin_headers,
        json=[{"id": 0, "scale": 0.0}],
    )
    assert resp.status_code == 200
    assert resp.json() == [
        {"id": 0, "path": "alpha", "scale": 0.0},
        {"id": 1, "path": "group/beta", "scale": 0.0},
    ]
    assert container.get_loras() == []

    # Invalid adapter id returns 400
    bad = client.post(
        "/lora-adapters",
        headers=admin_headers,
        json=[{"id": 99, "scale": 1.0}],
    )
    assert bad.status_code == 400
