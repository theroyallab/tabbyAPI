"""
2-process EngineCore split for TabbyAPI + ExLlamaV3 (vLLM-style APIServer <-> EngineCore).

Parent process (APIServer): FastAPI, uvicorn/uvloop, SSE streaming, chat templates,
Pydantic validation, prompt tokenization (CPU-only, 0 CUDA context, ~200 MB RAM).

Child process (EngineCore): owns CUDA, Model, Cache, DraftModel, and runs a pure
synchronous `while True: generator.iterate()` loop on its own dedicated CPU core
and Python GIL — zero FastAPI/uvicorn/SSE/GIL interference.
"""

from __future__ import annotations

import asyncio
import multiprocessing as mp
import pathlib
import traceback
from typing import Any, AsyncIterator, Dict, List, Optional

import common.errors
from common.health import HealthManager
from common.logger import xlogger
from common.sampling import BaseSamplerRequest
from endpoints.core.types.model import ModelCard
from common.transformers_utils import HFModel
from common.utils import unwrap


def _pack_result(req_id: str, r: dict) -> dict:
    stage = r.get("stage")
    out = {"req_id": req_id, "stage": stage, "eos": bool(r.get("eos", False))}
    if stage == "streaming":
        txt = r.get("text")
        if txt:
            out["text"] = txt
        tids = r.get("token_ids")
        if tids is not None:
            if hasattr(tids, "flatten"):
                out["token_ids"] = tids.flatten().tolist()
            elif isinstance(tids, tuple) and tids:
                first = tids[0]
                out["token_ids"] = (
                    first.flatten().tolist() if hasattr(first, "flatten") else list(first)
                )
            else:
                out["token_ids"] = list(tids)
        tprobs = r.get("token_probs")
        if tprobs is not None:
            out["token_probs"] = (
                tprobs.detach().cpu().flatten().tolist()
                if hasattr(tprobs, "flatten")
                else list(tprobs)
            )
        tkt = r.get("top_k_tokens")
        tkp = r.get("top_k_probs")
        if tkt is not None and tkp is not None:
            tkt_c = tkt.detach().cpu()
            tkp_c = tkp.detach().cpu()
            out["top_k_tokens"] = (tkt_c[0] if tkt_c.dim() == 3 else tkt_c).tolist()
            out["top_k_probs"] = (tkp_c[0] if tkp_c.dim() == 3 else tkp_c).tolist()
        if out["eos"]:
            for k in (
                "eos_reason",
                "eos_triggering_token_str",
                "eos_triggering_string",
                "prompt_tokens",
                "cached_tokens",
                "new_tokens",
                "time_enqueued",
                "time_prefill",
                "time_generate",
                "accepted_draft_tokens",
                "rejected_draft_tokens",
            ):
                if k in r:
                    out[k] = r[k]
    elif stage == "started":
        job = r.get("job")
        if job is not None:
            out["cached_tokens"] = sum(
                getattr(s, "cached_tokens", 0) for s in getattr(job, "sequences", [])
            )
    elif stage == "prefill":
        out["curr_progress"] = r.get("curr_progress", 0)
        out["max_progress"] = r.get("max_progress", 0)
    elif stage == "error":
        err = r.get("error")
        out["error_type"] = type(err).__name__ if err is not None else "RuntimeError"
        out["error_msg"] = str(err) if err is not None else "Unknown generator error"
    return out


def _engine_worker_main(cmd_rx, res_tx, model_dir_str: str, load_kwargs: dict, mem_cfg: dict):
    """Child process entrypoint: owns CUDA + Model + Cache + synchronous Generator."""
    try:
        import torch
        from exllamav3 import Generator, Job
        from backends.exllamav3.model import ExllamaV3Container, JobPhases
        from backends.exllamav3.sampler import ExllamaV3SamplerBuilder
        from backends.exllamav3.grammar import ExLlamaV3Grammar

        model_dir = pathlib.Path(model_dir_str)

        async def _init_container():
            hf_model = await HFModel.from_directory(model_dir)
            container = await ExllamaV3Container.create(model_dir, hf_model, **load_kwargs)
            for _ in container.load_model_sync():
                pass
            return container

        container = asyncio.run(_init_container())

        # Build raw synchronous Generator (NO asyncio, NO uvloop!)
        ck = {}
        if container.recurrent_checkpoint_interval is not None:
            ck["recurrent_checkpoint_interval"] = container.recurrent_checkpoint_interval
        if container.recurrent_checkpoint_interval_pp is not None:
            ck["recurrent_checkpoint_interval_pp"] = container.recurrent_checkpoint_interval_pp

        gen_kwargs = dict(
            model=container.model,
            cache=container.cache,
            draft_model=container.draft_model,
            draft_cache=container.draft_cache,
            tokenizer=container.tokenizer,
            max_batch_size=container.max_batch_size,
            max_chunk_size=container.chunk_size,
            shared_chunk_size=container.shared_chunk_size,
            prefill_cooldown=container.prefill_cooldown,
            recurrent_cache_size=mem_cfg["recurrent_cache_size"],
            cpu_cache_size=mem_cfg["cpu_cache_size"],
            num_draft_tokens=container.draft_num_tokens,
            dynamic_draft_tokens=container.dynamic_draft,
            draft_confidence=container.draft_confidence,
            ngram_match_min=container.ngram_match_min,
            hybrid_draft_tokens=container.hybrid_draft_tokens,
            draft_max_rows=container.draft_max_rows,
            sparse_draft_head=container.sparse_draft_head,
            **ck,
            **container.disk_cache_kwargs,
        )
        # Filter to kwargs accepted by Generator.__init__
        import inspect

        sig = inspect.signature(Generator.__init__)
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            gen_kwargs = {k: v for k, v in gen_kwargs.items() if k in sig.parameters}

        gen = Generator(**gen_kwargs)
        tok = container.tokenizer

        meta = {
            "max_seq_len": container.max_seq_len,
            "cache_max_num_tokens": container.cache.max_num_tokens,
            "max_draft_tokens": getattr(gen, "max_draft_tokens", 0),
            "max_rq_tokens": getattr(container, "max_rq_tokens", None),
            "bos_token_id": container.bos_token_id,
            "eos_token_id_list": list(getattr(container.config, "eos_token_id_list", []) or []),
            "inkling": bool(getattr(container, "inkling", False)),
            "muse_glimmer": bool(getattr(container, "muse_glimmer", False)),
            "reasoning_budget_message": getattr(container, "reasoning_budget_message", None),
            "reasoning_budget_tokens": getattr(container, "reasoning_budget_tokens", None),
            "start_in_reasoning": bool(getattr(container, "start_in_reasoning", False)),
            "tool_calls_in_reasoning": bool(getattr(container, "tool_calls_in_reasoning", False)),
            "tool_format": getattr(container, "tool_format", None),
            "reasoning": bool(getattr(container, "reasoning", False)),
            "reasoning_start_token": getattr(container, "reasoning_start_token", None),
            "reasoning_end_token": getattr(container, "reasoning_end_token", None),
            "template_vars_default": getattr(container, "template_vars_default", None),
            "template_vars_force": getattr(container, "template_vars_force", None),
            "use_vision": bool(getattr(container, "use_vision", False)),
            "draft_loads_separately": bool(getattr(container, "draft_loads_separately", False)),
            "draft_model_dir": str(container.draft_model_dir)
            if getattr(container, "draft_model_dir", None)
            else None,
            "model_card": container.model_info().model_dump(),
        }
        res_tx.send(("ready", meta))

        import queue as _queue
        import threading as _threading

        req_to_job: Dict[str, Job] = {}
        job_to_req: Dict[Job, str] = {}
        req_phases: Dict[str, JobPhases] = {}

        # Background SendWorker: offloads result pickling + Pipe write off the GPU loop thread
        # so the next gen.iterate() launches immediately without waiting on IPC serialization.
        send_q: "_queue.SimpleQueue" = _queue.SimpleQueue()

        def _send_worker():
            while True:
                item = send_q.get()
                if item is None:
                    break
                try:
                    res_tx.send(item)
                except Exception:
                    break

        send_thread = _threading.Thread(target=_send_worker, name="EngineCore-Send", daemon=True)
        send_thread.start()

        # Background CmdWorker: receives IPC commands and builds Sampler / LLGuidanceFilter / Job
        # off the GPU loop thread (preserving strict FIFO order across enqueue/cancel/set_phase).
        cmd_q: "_queue.SimpleQueue" = _queue.SimpleQueue()

        def _cmd_worker():
            while True:
                try:
                    cmd = cmd_rx.recv()
                except EOFError:
                    cmd_q.put(("shutdown",))
                    break
                op = cmd[0]
                if op == "shutdown":
                    cmd_q.put(("shutdown",))
                    break
                if op == "enqueue":
                    req_id, spec = cmd[1], cmd[2]
                    try:
                        params = spec["params"]
                        ids_list = spec["input_ids"]
                        input_ids = torch.tensor([ids_list], dtype=torch.long)

                        sb = ExllamaV3SamplerBuilder.from_params(params, tok, container.max_seq_len)
                        sampler = sb.build(params.temperature == 0)
                        reasoning_phase = spec.get("reasoning_phase")
                        r_params = (
                            params.reasoning_params() if reasoning_phase is not None else None
                        )
                        r_sampler = sampler
                        if r_params is not None:
                            r_sampler = ExllamaV3SamplerBuilder.from_params(
                                r_params, tok, container.max_seq_len
                            ).build(r_params.temperature == 0)

                        gh = ExLlamaV3Grammar()
                        trigger_id = spec.get("trigger_token_id")
                        if params.json_schema:
                            gh.add_json_schema_filter(
                                params.json_schema,
                                tok,
                                trigger_token_id=trigger_id,
                                allow_leading_whitespace=bool(
                                    spec.get("allow_leading_whitespace", False)
                                ),
                            )
                        if params.regex_pattern:
                            gh.add_regex_filter(
                                params.regex_pattern, tok, trigger_token_id=trigger_id
                            )
                        if params.grammar_string:
                            gh.add_grammar_filter(
                                params.grammar_string, tok, trigger_token_id=trigger_id
                            )

                        content_banned = list(params.banned_strings or [])
                        r_banned = (
                            list(r_params.banned_strings or [])
                            if r_params is not None
                            else content_banned
                        )

                        phases = None
                        if reasoning_phase is not None:
                            phases = JobPhases(
                                job=None,
                                content_sampler=sampler,
                                reasoning_sampler=r_sampler,
                                content_banned=content_banned,
                                reasoning_banned=r_banned,
                                content_filters=list(gh.filters),
                                reasoning=reasoning_phase,
                                engine_trigger=trigger_id is not None,
                                gated=False,
                            )
                            if not phases.differ():
                                phases = None

                        in_reasoning = phases is not None and phases.reasoning
                        job = Job(
                            input_ids=input_ids,
                            max_new_tokens=spec["max_new_tokens"],
                            min_new_tokens=spec["min_new_tokens"],
                            sampler=r_sampler if in_reasoning else sampler,
                            token_healing=spec["token_healing"],
                            decode_special_tokens=True,
                            stop_conditions=spec["stop_conditions"],
                            banned_strings=r_banned if in_reasoning else content_banned,
                            return_top_tokens=params.top_logprobs,
                            return_probs=bool(params.logprobs) or bool(params.top_logprobs),
                            max_rq_tokens=spec["max_rq_tokens"],
                            stop_on_loop=bool(params.loop_detect),
                            cache_salt=getattr(params, "cache_salt", None),
                            filters=[]
                            if (in_reasoning and not phases.engine_trigger)
                            else gh.filters,
                        )
                        cmd_q.put(("enqueue_ready", req_id, job, phases))
                    except Exception as exc:
                        send_q.put(
                            (
                                "batch",
                                [
                                    {
                                        "req_id": req_id,
                                        "stage": "error",
                                        "eos": True,
                                        "error_type": type(exc).__name__,
                                        "error_msg": str(exc),
                                    }
                                ],
                            )
                        )
                else:
                    cmd_q.put(cmd)

        cmd_thread = _threading.Thread(target=_cmd_worker, name="EngineCore-Cmd", daemon=True)
        cmd_thread.start()

        def _apply_cmd(cmd):
            op = cmd[0]
            if op == "shutdown":
                return False
            if op == "enqueue_ready":
                req_id, job, phases = cmd[1], cmd[2], cmd[3]
                gen.enqueue(job)
                req_to_job[req_id] = job
                job_to_req[job] = req_id
                if phases is not None:
                    phases.job = job
                    req_phases[req_id] = phases
            elif op == "cancel":
                req_id = cmd[1]
                job = req_to_job.pop(req_id, None)
                req_phases.pop(req_id, None)
                if job is not None:
                    job_to_req.pop(job, None)
                    try:
                        gen.cancel(job)
                    except Exception:
                        pass
            elif op == "set_phase":
                req_id, reasoning = cmd[1], cmd[2]
                ph = req_phases.get(req_id)
                if ph is not None and ph.job is not None and ph.reasoning != reasoning:
                    ph.reasoning = reasoning
                    ph.job.set_sampler(ph.reasoning_sampler if reasoning else ph.content_sampler)
                    ph.job.set_banned_strings(
                        ph.reasoning_banned if reasoning else ph.content_banned
                    )
                    if not ph.engine_trigger:
                        ph.job.set_filters([] if reasoning else ph.content_filters)
            elif op == "constrain":
                req_id, text = cmd[1], cmd[2]
                job = req_to_job.get(req_id)
                if job is not None:
                    job.constrain_output_now(text)
            return True

        running = True
        while running:
            while True:
                try:
                    cmd = cmd_q.get_nowait()
                except _queue.Empty:
                    break
                running = _apply_cmd(cmd)
                if not running:
                    break
            if not running:
                break
            if gen.num_remaining_jobs() == 0:
                timeout = 0.25 if gen.has_idle_work() else 0.5
                try:
                    cmd = cmd_q.get(timeout=timeout)
                    running = _apply_cmd(cmd)
                except _queue.Empty:
                    if gen.has_idle_work():
                        gen.idle_work()
                continue

            results = gen.iterate()
            if results:
                batch = []
                for r in results:
                    job = r.get("job")
                    req_id = job_to_req.get(job)
                    if req_id is None:
                        continue
                    packed = _pack_result(req_id, r)
                    batch.append(packed)
                    if packed["eos"] or packed["stage"] == "error":
                        req_to_job.pop(req_id, None)
                        job_to_req.pop(job, None)
                        req_phases.pop(req_id, None)
                if batch:
                    send_q.put(("batch", batch))

        send_q.put(None)
        send_thread.join(timeout=2.0)

        gen.close()
    except Exception as exc:
        try:
            res_tx.send(("fatal", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))
        except Exception:
            pass


def _engine_error(item: dict) -> Exception:
    """
    Rebuild an error reported by the engine process. Request errors (the ValueErrors in
    common.errors, such as GrammarParseError) keep their type, because the endpoints answer
    them with a 400. Anything else is a RuntimeError naming the original type.
    """
    name = item.get("error_type")
    message = item.get("error_msg")
    cls = getattr(common.errors, name or "", None)
    if isinstance(cls, type) and issubclass(cls, ValueError):
        return cls(message)
    return RuntimeError(f"{name}: {message}")


class MPExllamaV3Container:
    """
    Parent-process (APIServer) proxy for ExllamaV3Container.
    Holds ZERO CUDA context and ZERO model weights; talks to the spawned
    EngineCore child process over a Pipe watched by asyncio epoll.
    """

    def __init__(self, model_directory: pathlib.Path, hf_model: HFModel, load_kwargs: dict):
        self.model_dir = model_directory
        self.hf_model = hf_model
        self._load_kwargs = load_kwargs
        self.loaded = False
        self.use_vision = False
        self.draft_loads_separately = False
        self.draft_model_dir = None
        self.warmup_enabled = False
        self.max_seq_len = load_kwargs.get("max_seq_len", 32768)
        self.cache_max_num_tokens = self.max_seq_len
        self.max_draft_tokens = 0
        self.max_rq_tokens: Optional[int] = None
        self.bos_token_id = None
        self.eos_token_id_list: List[int] = []
        self.reasoning = False
        self.reasoning_start_token = None
        self.reasoning_end_token = None
        self.effective_reasoning = None
        self.harmony = None
        self.inkling = False
        self.muse_glimmer = False
        self.reasoning_budget_message = None
        self.reasoning_budget_tokens = None
        self.start_in_reasoning = False
        self.tool_calls_in_reasoning = False
        self.tool_format = None
        self.reasoning_format = None
        self.model_preset = None
        self.model_overrides = None
        self.overrides = None
        self.selected_preset = None
        self.engine = "exllamav3"
        self.prompt_template = None
        self.template_vars_default = {}
        self.template_vars_force = {}
        self._model_card_dict: dict = {}
        self.active_job_ids: Dict[str, Any] = {}
        self._queues: Dict[str, asyncio.Queue] = {}
        self._cmd_tx = None
        self._res_rx = None
        self._proc = None
        self._loop = None

        # CPU-only tokenizer + config (no CUDA!)
        from exllamav3 import Config, Tokenizer

        self.config = Config.from_directory(str(model_directory))
        self.tokenizer = Tokenizer.from_config(self.config)

    @classmethod
    async def create(cls, model_directory: pathlib.Path, hf_model: HFModel, **kwargs):
        return cls(model_directory, hf_model, kwargs)

    async def load_gen(self, progress_callback=None, **kwargs):
        yield 0, 1
        ctx = mp.get_context("spawn")
        cmd_rx, cmd_tx = ctx.Pipe(duplex=False)
        res_rx, res_tx = ctx.Pipe(duplex=False)
        self._cmd_tx = cmd_tx
        self._res_rx = res_rx
        from common.tabby_config import config as _tcfg

        mem_cfg = {
            "recurrent_cache_size": _tcfg.memory.sysmem_recurrent_cache * 1024**2,
            "cpu_cache_size": _tcfg.memory.sysmem_kv_cache * 1024**2,
        }
        self._proc = ctx.Process(
            target=_engine_worker_main,
            args=(cmd_rx, res_tx, str(self.model_dir), self._load_kwargs, mem_cfg),
            name="exl3-engine-core",
            daemon=True,
        )
        self._proc.start()
        cmd_rx.close()
        res_tx.close()

        # Wait asynchronously for EngineCore child to finish loading model
        msg = await asyncio.to_thread(res_rx.recv)
        if msg[0] == "fatal":
            raise RuntimeError(f"EngineCore startup failed:\n{msg[1]}")
        assert msg[0] == "ready", f"Unexpected EngineCore msg: {msg[0]}"
        meta = msg[1]
        self.max_seq_len = meta["max_seq_len"]
        self.cache_max_num_tokens = meta["cache_max_num_tokens"]
        self.max_draft_tokens = meta["max_draft_tokens"]
        self.max_rq_tokens = meta.get("max_rq_tokens")
        self.bos_token_id = meta["bos_token_id"]
        self.eos_token_id_list = meta["eos_token_id_list"]
        self.inkling = meta.get("inkling", False)
        self.muse_glimmer = meta.get("muse_glimmer", False)
        self.reasoning_budget_message = meta.get("reasoning_budget_message")
        self.reasoning_budget_tokens = meta.get("reasoning_budget_tokens")
        self.start_in_reasoning = meta.get("start_in_reasoning", False)
        self.tool_calls_in_reasoning = meta.get("tool_calls_in_reasoning", False)
        self.tool_format = meta.get("tool_format")
        self.reasoning = meta["reasoning"]
        self.reasoning_start_token = meta["reasoning_start_token"]
        self.reasoning_end_token = meta["reasoning_end_token"]
        from common.templating import find_prompt_template

        self.prompt_template = await find_prompt_template(
            self._load_kwargs.get("prompt_template"), self.model_dir
        )
        self.template_vars_default = meta.get("template_vars_default") or {}
        self.template_vars_force = meta.get("template_vars_force") or {}
        self.use_vision = meta["use_vision"]
        self.draft_loads_separately = meta["draft_loads_separately"]
        self.draft_model_dir = meta["draft_model_dir"]
        self._model_card_dict = meta["model_card"]

        self._loop = asyncio.get_running_loop()
        self._loop.add_reader(self._res_rx.fileno(), self._on_engine_msg)
        self.loaded = True
        xlogger.info(
            f"[MP-Engine] EngineCore PID={self._proc.pid} ready "
            f"(max_seq_len={self.max_seq_len}, cache={self.cache_max_num_tokens})"
        )
        yield 1, 1

    def _on_engine_msg(self):
        try:
            while self._res_rx is not None and self._res_rx.poll(0):
                msg = self._res_rx.recv()
                kind = msg[0]
                if kind == "batch":
                    for item in msg[1]:
                        q = self._queues.get(item["req_id"])
                        if q is not None:
                            q.put_nowait(item)
                elif kind == "fatal":
                    self._engine_died(f"EngineCore failed: {msg[1]}")
        except Exception as exc:
            # EOFError when the process is gone, OSError when it died partway through a
            # message. Anything else means the stream can't be decoded any more.
            self._engine_died(f"EngineCore exited unexpectedly ({type(exc).__name__})")

    def _engine_died(self, reason: str):
        """
        Stop using an engine process that is gone. Fails every request in flight, refuses new
        ones, and reports the service as unhealthy so that a supervisor polling /health can
        restart it. The process is not respawned here.
        """
        if self._cmd_tx is None:
            return

        self.loaded = False
        # A closed pipe always polls as readable, so the reader would spin the event loop
        self._loop.remove_reader(self._res_rx.fileno())
        self._cmd_tx.close()
        self._cmd_tx = None
        self._res_rx.close()
        self._res_rx = None

        xlogger.error(f"[MP-Engine] {reason}")
        # A fatal error carries its traceback, which belongs in the log only
        reason = reason.splitlines()[0]
        for q in self._queues.values():
            q.put_nowait(
                {"stage": "error", "eos": True, "error_type": "RuntimeError", "error_msg": reason}
            )
        self._health_task = self._loop.create_task(HealthManager.add_unhealthy_event(reason))

    def _send(self, cmd: tuple) -> bool:
        """Send a command to the engine process. False if it isn't running."""
        if self._cmd_tx is None:
            return False
        try:
            self._cmd_tx.send(cmd)
            return True
        except OSError as exc:
            self._engine_died(f"EngineCore exited unexpectedly ({type(exc).__name__})")
            return False

    def model_info(self) -> ModelCard:
        return ModelCard(**self._model_card_dict)

    def get_loras(self) -> List[Any]:
        return []

    async def load_loras(self, lora_dir=None, *args, **kwargs):
        loras = kwargs.get("loras")
        if loras:
            raise NotImplementedError(
                "TABBY_MP_ENGINE=1 does not support LoRAs; set TABBY_MP_ENGINE=0 to use LoRAs."
            )
        return {}

    def get_special_tokens(self, add_bos_token: bool = True, ban_eos_token: bool = False):
        return {
            "bos_token": (
                self.tokenizer.bos_token if add_bos_token and self.bos_token_id is not None else ""
            ),
            "eos_token": self.tokenizer.eos_token if not ban_eos_token else "",
            "pad_token": self.tokenizer.pad_token,
            "unk_token": self.tokenizer.unk_token,
        }

    def encode_tokens(self, text: str, **kwargs) -> List[int]:
        t = self.tokenizer.encode(
            text,
            add_bos=kwargs.get("add_bos", False),
            encode_special_tokens=kwargs.get("encode_special_tokens", True),
        )
        return t.flatten().tolist()

    def decode_tokens(self, ids: List[int], **kwargs) -> str:
        import torch

        return self.tokenizer.decode(
            torch.tensor(ids, dtype=torch.long),
            decode_special_tokens=kwargs.get("decode_special_tokens", True),
        )

    def job_max_rq_tokens(self, max_tokens: int) -> Optional[int]:
        if self.max_rq_tokens is None or max_tokens <= 0:
            return self.max_rq_tokens
        if max_tokens <= self.max_rq_tokens:
            return None
        return self.max_rq_tokens

    def validate_context_length(self, prompt: str, params: BaseSamplerRequest, mm_embeddings=None):
        from common.errors import EmptyPromptError
        from backends.exllamav3.model import validate_context_requirements

        add_bos = unwrap(params.add_bos_token, self.hf_model.add_bos_token())
        context_len = len(
            self.encode_tokens(
                prompt,
                add_bos=bool(add_bos and self.bos_token_id is not None),
                encode_special_tokens=True,
            )
        )
        if context_len == 0:
            raise EmptyPromptError("The prompt is empty.")
        validate_context_requirements(
            context_len, self.max_seq_len, self.cache_max_num_tokens, self.max_draft_tokens
        )

    def set_generation_phase(self, request_id: str, reasoning: bool) -> bool:
        return request_id in self._queues and self._send(("set_phase", request_id, reasoning))

    def constrain_generation_output(self, request_id: str, text: str) -> bool:
        return request_id in self._queues and self._send(("constrain", request_id, text))

    async def unload(self, loras_only: bool = False, **kwargs):
        if loras_only:
            return
        self.loaded = False
        if self._cmd_tx is not None:
            if self._loop is not None:
                try:
                    self._loop.remove_reader(self._res_rx.fileno())
                except Exception:
                    pass
            try:
                self._cmd_tx.send(("shutdown",))
            except Exception:
                pass
            self._cmd_tx.close()
            self._cmd_tx = None
            if self._res_rx is not None:
                self._res_rx.close()
                self._res_rx = None
        if self._proc is not None:
            await asyncio.to_thread(self._proc.join, 10.0)
            if self._proc.is_alive():
                self._proc.terminate()
            self._proc = None

    async def generate(self, request_id: str, prompt: str, params: BaseSamplerRequest, **kwargs):
        from backends.exllamav3.model import _merge_stream_results

        chunks = []
        async for ch in self.stream_generate(request_id, prompt, params, **kwargs):
            chunks.append(ch)
        if not chunks:
            return {}
        return _merge_stream_results(chunks)

    async def stream_generate(
        self,
        request_id: str,
        prompt: str,
        params: BaseSamplerRequest,
        disconnect_handler=None,
        mm_embeddings=None,
        reasoning_phase: Optional[bool] = None,
        channel_parser=None,
        label: Optional[str] = None,
        return_logits: bool = False,
    ) -> AsyncIterator[Dict[str, Any]]:
        if not self.loaded:
            raise RuntimeError("Model is not loaded")
        if getattr(mm_embeddings, "content", mm_embeddings):
            raise NotImplementedError(
                "TABBY_MP_ENGINE=1 does not support multimodal/vision inputs; "
                "set TABBY_MP_ENGINE=0."
            )
        if return_logits:
            raise NotImplementedError(
                "TABBY_MP_ENGINE=1 does not support return_logits; set TABBY_MP_ENGINE=0."
            )

        add_bos = unwrap(params.add_bos_token, self.hf_model.add_bos_token())
        add_bos = bool(add_bos and self.bos_token_id is not None)
        ids_list = self.encode_tokens(prompt, add_bos=add_bos, encode_special_tokens=True)
        context_len = len(ids_list)

        max_tokens = unwrap(params.max_tokens, 0)
        if max_tokens <= 0:
            max_tokens = max(1, self.max_seq_len - context_len - 1)
        elif context_len + max_tokens > self.max_seq_len:
            max_tokens = max(1, self.max_seq_len - context_len)

        eos_tokens = self.hf_model.eos_tokens() or [self.tokenizer.eos_token_id]
        stop_conditions = list(
            set(list(params.stop or []) + list(eos_tokens) + list(self.eos_token_id_list))
        )

        trigger_token_id = None
        constrained = bool(params.json_schema or params.regex_pattern or params.grammar_string)
        if constrained and reasoning_phase and self.reasoning and self.reasoning_end_token:
            trigger_token_id = self.tokenizer.single_id(self.reasoning_end_token)

        q: asyncio.Queue = asyncio.Queue()
        self._queues[request_id] = q
        self.active_job_ids[request_id] = q

        cancelled = False

        async def _cancel():
            nonlocal cancelled
            if not cancelled:
                cancelled = True
                self._send(("cancel", request_id))

        if disconnect_handler is not None:
            await disconnect_handler.add_cleanup_task(id(q), _cancel, ())

        spec = {
            "params": params,
            "input_ids": ids_list,
            "max_new_tokens": max_tokens,
            "min_new_tokens": unwrap(params.min_tokens, 0),
            "token_healing": bool(unwrap(params.token_healing, False))
            and bool(ids_list)
            and (ids_list[-1] not in stop_conditions),
            "stop_conditions": stop_conditions,
            "max_rq_tokens": self.job_max_rq_tokens(max_tokens),
            "reasoning_phase": reasoning_phase,
            "trigger_token_id": trigger_token_id,
            "allow_leading_whitespace": bool(reasoning_phase),
        }
        generated_tokens = 0
        full_response = ""
        try:
            if not self._send(("enqueue", request_id, spec)):
                raise RuntimeError("EngineCore is not running")
            while True:
                item = await q.get()
                if disconnect_handler is not None:
                    await disconnect_handler.poll()
                stage = item.get("stage")
                if stage == "error":
                    raise _engine_error(item)
                if stage != "streaming":
                    continue

                # Drain any extra queued streaming chunks in one shot
                text_parts = []
                tid_parts = []
                prob_parts = []
                topk_tok_parts = []
                topk_prob_parts = []
                eos_item = None
                if item.get("text"):
                    text_parts.append(item["text"])
                if item.get("token_ids"):
                    tid_parts.extend(item["token_ids"])
                if item.get("token_probs"):
                    prob_parts.extend(item["token_probs"])
                if item.get("top_k_tokens") and item.get("top_k_probs"):
                    topk_tok_parts.extend(item["top_k_tokens"])
                    topk_prob_parts.extend(item["top_k_probs"])
                if item.get("eos"):
                    eos_item = item
                else:
                    while not q.empty():
                        nxt = q.get_nowait()
                        if nxt.get("stage") == "error":
                            raise _engine_error(nxt)
                        if nxt.get("stage") != "streaming":
                            continue
                        if nxt.get("text"):
                            text_parts.append(nxt["text"])
                        if nxt.get("token_ids"):
                            tid_parts.extend(nxt["token_ids"])
                        if nxt.get("token_probs"):
                            prob_parts.extend(nxt["token_probs"])
                        if nxt.get("top_k_tokens") and nxt.get("top_k_probs"):
                            topk_tok_parts.extend(nxt["top_k_tokens"])
                            topk_prob_parts.extend(nxt["top_k_probs"])
                        if nxt.get("eos"):
                            eos_item = nxt
                            break

                chunk = "".join(text_parts)
                if chunk:
                    full_response += chunk
                    generated_tokens += len(tid_parts) if tid_parts else 1
                    out_chunk = {
                        "request_id": request_id,
                        "text": chunk,
                        "token_ids": tid_parts,
                        "prompt_tokens": context_len,
                        "generated_tokens": generated_tokens,
                        "offset": len(full_response),
                    }
                    if prob_parts and tid_parts:
                        import torch
                        from backends.exllamav3.model import ExllamaV3Container

                        lp_res = {
                            "token_ids": torch.tensor([tid_parts], dtype=torch.long),
                            "token_probs": torch.tensor([prob_parts], dtype=torch.float),
                        }
                        if topk_tok_parts and topk_prob_parts:
                            lp_res["top_k_tokens"] = torch.tensor(
                                [topk_tok_parts], dtype=torch.long
                            )
                            lp_res["top_k_probs"] = torch.tensor(
                                [topk_prob_parts], dtype=torch.float
                            )
                        ExllamaV3Container.handle_logprobs(self, lp_res, out_chunk)
                    yield out_chunk

                if eos_item is not None:
                    if disconnect_handler is not None:
                        await disconnect_handler.finish(id(q))
                    eos_reason = eos_item.get("eos_reason")
                    finish_reason = (
                        "length"
                        if eos_reason == "max_new_tokens"
                        else "abort"
                        if eos_reason == "cancelled"
                        else "repetition"
                        if eos_reason == "loop_detected"
                        else "stop"
                    )
                    pt = eos_item.get("prompt_tokens", context_len)
                    ct = round(eos_item.get("cached_tokens", 0), 2)
                    ptime = round(eos_item.get("time_prefill", 0.0), 2)
                    gt = eos_item.get("new_tokens", generated_tokens)
                    gtime = eos_item.get("time_generate", 0.0)
                    qtime = eos_item.get("time_enqueued", 0.0)
                    yield {
                        "request_id": request_id,
                        "prompt_tokens": pt,
                        "prompt_time": ptime,
                        "prompt_tokens_per_sec": "Indeterminate"
                        if ptime == 0
                        else round((pt - ct) / ptime, 2),
                        "gen_tokens": gt,
                        "gen_time": round(gtime, 2),
                        "gen_tokens_per_sec": "Indeterminate"
                        if gtime == 0
                        else round(gt / gtime, 2),
                        "total_time": round(qtime + ptime + gtime, 2),
                        "queue_time": round(qtime, 2),
                        "cached_tokens": ct,
                        "finish_reason": finish_reason,
                        "eos_reason": eos_reason,
                        "stop_str": eos_item.get("eos_triggering_string")
                        or eos_item.get("eos_triggering_token_str"),
                        "full_text": full_response,
                    }
                    break
        finally:
            self._queues.pop(request_id, None)
            self.active_job_ids.pop(request_id, None)
            if not cancelled:
                await _cancel()
