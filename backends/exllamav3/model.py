import asyncio
from collections import OrderedDict
from dataclasses import dataclass
import gc
import inspect
import os
import pathlib
import re
import time
from asyncio import CancelledError

import torch
from itertools import zip_longest
from typing import (
    Any,
    AsyncIterator,
    Dict,
    List,
    Optional,
    Tuple,
)
from exllamav3.constants import PAGE_SIZE
from exllamav3.model.lora import LoRA
from exllamav3 import (
    AsyncGenerator,
    AsyncJob,
    Cache,
    Config,
    Generator,
    Model,
    Tokenizer,
)
from exllamav3.cache import CacheLayer_quant
from backends.exllamav3.grammar import ExLlamaV3Grammar, MessageGate

from backends.exllamav3.sampler import (
    ExllamaV3SamplerBuilder,
    SS_Candidates,
    SS_HealedCandidates,
    SS_OnlyPath,
)
from backends.exllamav3.utils import exllama_supports_nccl
from backends.exllamav3.vision import clear_image_embedding_cache, image_embedding_cache
from common.concurrency import iterate_in_threadpool
from common.gen_logging import (
    format_settings,
    log_generation_params,
    log_metrics,
    log_prompt,
    log_request_start,
)
from common.hardware import hardware_supports_exllamav3, torch_gpu_problem
from common.health import HealthManager
from common.errors import (
    ContextLengthExceededError,
    EmptyPromptError,
    LoopDetectedError,
    validate_context_requirements,
)
from loguru import logger
from common.metrics import MetricsManager
from common.model_meta import read_model_meta
from common.multimodal import MultimodalEmbeddingWrapper
from common.networking import DisconnectHandler
from common.sampling import BaseSamplerRequest
from common.status_display import status_display
from common.tabby_config import config
from common.templating import PromptTemplate, find_prompt_template
from common.transformers_utils import HFModel
from common.utils import unwrap
from endpoints.OAI.types.chat_completion import ChatCompletionLogprob, ChatCompletionLogprobLeaf
from endpoints.core.types.model import ModelCard, ModelCardParameters
from endpoints.OAI.utils.tools import (
    canonical_format_name,
    detect_reasoning_tags,
    detect_tool_format,
    is_supported_format,
)


# Recent prompt encodings kept per container. The same text is routinely
# encoded twice in a row: a streaming request measures its prompt before the
# response commits to HTTP 200 and then encodes it again for the job, and clients
# commonly measure a context with /v1/token/encode before sending it. At about
# a microsecond per token that is half a second twice over for a 500k-token
# prompt, against a few milliseconds of engine work when the pages are cached.
# An entry holds the prompt text and its ids (8 bytes per token), so the cache
# tops out around 100 MB with twenty 500k-token prompts
ENCODE_CACHE_ENTRIES = 20

# Prompts at or above this character length are tokenized on a worker thread
# so Rust's tokenizers backend (which releases the GIL) doesn't block the event
# loop or stall active generations while encoding large contexts.
ENCODE_THREAD_THRESHOLD_CHARS = 4096


def _merge_stream_results(results: List[dict]) -> dict:
    """
    Merge consecutive streaming results from a job into a single result.

    The last result provides all scalar fields (including EOS metrics when
    present); text and per-token tensors are concatenated in order.
    """

    merged = dict(results[-1])
    merged["text"] = "".join(unwrap(r.get("text"), "") for r in results)

    # Concatenate per-token tensors along their token dimension
    for key, dim in (
        ("token_ids", -1),
        ("token_probs", -1),
        ("top_k_tokens", 1),
        ("top_k_probs", 1),
    ):
        tensors = [r[key] for r in results if r.get(key) is not None]
        if len(tensors) > 1 and isinstance(tensors[0], torch.Tensor):
            merged[key] = torch.cat(tensors, dim=dim)
        elif tensors:
            merged[key] = tensors[0]

    return merged


@dataclass
class JobPhases:
    """
    The two sets of swappable settings of a running job: one for the model's
    reasoning block, one for the rest of the response. Grammar filters belong
    to the content phase only, so reasoning stays free-form.
    """

    job: Any
    content_sampler: Any
    reasoning_sampler: Any
    content_banned: List[str]
    reasoning_banned: List[str]
    content_filters: list
    reasoning: bool

    # The content filters are on the job already, armed by the end-of-reasoning
    # token: the engine activates them on the exact token, where a switch made
    # from here lands a few tokens late (see set_generation_phase)
    engine_trigger: bool = False

    # The content filters are on the job already, and open themselves on the
    # header of the first content message (see GatedFilter)
    gated: bool = False

    def differ(self) -> bool:
        return bool(
            self.content_filters
            or self.reasoning_sampler is not self.content_sampler
            or self.reasoning_banned != self.content_banned
        )


@dataclass
class LoadedLora:
    """
    A LoRA applied to the model. The requested name and scaling are kept
    because LoRA.lora_scaling is the effective factor (alpha and rank folded in).
    """

    name: str
    scaling: float
    lora: LoRA


def reasoning_tag_conflicts(end_tag: Optional[str], strings: list) -> List[str]:
    """
    Stop strings and banned strings that contain the end-of-reasoning tag.
    Text matching such a string is held back or rewound by the generator, so
    the switch to the content settings can come late or not at all.
    """

    if not end_tag:
        return []
    tag = end_tag.lower()
    return [s for s in strings if isinstance(s, str) and tag in s.lower()]


def engine_supports_disk_cache() -> bool:
    """
    Whether the installed engine has the persistent disk cache tier
    (exllamav3 1.6.2). Checked by attribute so a development checkout of the
    engine qualifies regardless of its version string.
    """

    return hasattr(Generator, "flush_cache_to_disk")


def engine_supports_sparse_kv_sysmem() -> bool:
    """
    Whether the installed engine can keep sparse-attention (QSA/DSA) cache
    layers in pinned system RAM (exllamav3 1.7.3). Checked by signature so a
    development checkout of the engine qualifies regardless of its version.
    """

    return "sysmem_num_layers" in inspect.signature(Cache.__init__).parameters


def disk_cache_kwargs(memory_config) -> dict:
    """
    The generator arguments for the persistent disk cache tier configured
    under memory:, or an empty dict when it is disabled or can't be used.
    The tier writes through from the system memory K/V tier, so it needs one.
    """

    directory = memory_config.disk_cache_dir
    if not directory:
        return {}

    if not engine_supports_disk_cache():
        logger.warning(
            "disk_cache_dir needs ExLlamaV3 1.6.2 or later; the installed version "
            "has no disk cache tier. Continuing without it."
        )
        return {}

    if not memory_config.sysmem_kv_cache:
        logger.warning(
            "disk_cache_dir is set but sysmem_kv_cache is 0. The disk cache writes "
            "through from the system memory K/V cache, so it needs one. "
            "Continuing without the disk cache."
        )
        return {}

    return {
        "disk_cache_dir": str(pathlib.Path(directory).expanduser()),
        "disk_cache_size": memory_config.disk_cache_size * 1024**2,
        "disk_cache_flush_on_idle": bool(memory_config.disk_cache_flush_on_idle),
        "disk_cache_checkpoint_interval": memory_config.disk_cache_checkpoint_interval,
        # The engine defaults to writing behind every 2 seconds; off unless configured
        "disk_cache_write_interval": float(memory_config.disk_cache_write_interval or 0.0),
    }


def _describe_reasoning_settings(reasoning_params: BaseSamplerRequest) -> str:
    """The reasoning-phase overrides as "name: value (source)" items."""

    parts = []
    for name, value, source in reasoning_params.reasoning_settings():
        if isinstance(value, (list, dict)):
            unit = "tokens" if name in ("banned_tokens", "logit_bias") else "strings"
            value = f"{len(value)} {unit}"
        parts.append(f"{name}: {value} ({source})")
    return ", ".join(parts)


class JobGroup:
    """The jobs of a single request, cancelled together."""

    def __init__(self):
        self.jobs = []
        self.cancelled = False

    def add(self, job):
        self.jobs.append(job)

    async def cancel(self):
        self.cancelled = True
        for job in self.jobs:
            if not job.cancelled:
                await job.cancel()


class ExllamaV3Container:
    """Model container for the ExLlamaV3 backend."""

    # Exposed model information
    model_dir: pathlib.Path = pathlib.Path("models")
    draft_model_dir: Optional[pathlib.Path] = None
    prompt_template: Optional[PromptTemplate] = None
    tool_format: Optional[str] = None
    harmony: bool = False
    muse_glimmer: bool = False
    inkling: bool = False
    reasoning_budget_tokens: Optional[int] = None
    reasoning_budget_message: Optional[str] = None

    # Optional features
    use_draft_model: bool = False
    use_vision: bool = False

    # HF Model instance
    hf_model: HFModel

    # Load synchronization
    # The bool is a master switch for accepting requests
    # The lock keeps load tasks sequential
    # The condition notifies any waiting tasks
    active_job_ids: Dict[str, Any]
    job_phases: Dict[str, JobPhases]
    recreate_task: Optional[asyncio.Task] = None
    loaded: bool = False
    load_lock: asyncio.Lock
    load_condition: asyncio.Condition

    # Exl3 vars
    model: Optional[Model] = None
    cache: Optional[Cache] = None
    draft_model: Optional[Model] = None
    draft_cache: Optional[Cache] = None
    tokenizer: Optional[Tokenizer] = None
    bos_token_id: Optional[int] = None
    config: Optional[Config] = None
    draft_config: Optional[Config] = None
    generator: Optional[AsyncGenerator] = None
    vision_model: Optional[Model] = None
    loras: List[LoadedLora]

    # Class-specific vars
    served_model_name: Optional[str] = None
    gpu_split: Optional[List[float]] = None
    gpu_split_auto: bool = True
    draft_gpu_split: Optional[List[float]] = None
    autosplit_reserve: Optional[List[float]]
    use_tp: bool = False
    tp_backend: str = "native"
    max_seq_len: int = 4096
    cache_size: int = 4096
    cache_mode: str = "FP16"
    recurrent_state_fp32: bool = False
    sparse_kv_sysmem_layers: int = 0
    draft_cache_mode: str = "FP16"
    chunk_size: int = 2048
    shared_chunk_size: Optional[int] = None
    prefill_cooldown: Optional[int] = None
    max_rq_tokens: Optional[int] = 2048
    max_batch_size: Optional[int] = None
    draft_num_tokens: Optional[int] = None
    dynamic_draft: Optional[bool] = False
    draft_confidence: float = 0.4
    ngram_match_min: int = 0
    hybrid_draft_tokens: int = 0
    draft_max_rows: int = 0
    sparse_draft_head: int = 0
    recurrent_checkpoint_interval: Optional[int] = None
    recurrent_checkpoint_interval_pp: Optional[int] = None
    # Generator arguments for the persistent disk cache tier, resolved per load
    # from memory.disk_cache_* (empty when disabled); never mutated in place
    disk_cache_kwargs: dict = {}

    def __init__(self):
        # Mutable state must be created per instance. A class-level default
        # would be a single object shared by every container.
        self.active_job_ids = {}
        self.job_phases = {}
        self.loras = []
        self.initial_loras = []
        self.lora_dir = None
        self.load_lock = asyncio.Lock()
        self.load_condition = asyncio.Condition()
        self.autosplit_reserve = [96 / 1024]
        self.encode_cache = OrderedDict()

    # Required methods
    @classmethod
    async def create(cls, model_directory: pathlib.Path, hf_model: HFModel, **kwargs):
        """
        Asynchronously creates and initializes a model container instance.

        Args:
            model_directory: Path to the model files.
            hf_model: HF config.json wrapper.
            **kwargs: Backend-specific configuration options.

        Returns:
            An instance of the implementing class.
        """

        _hf = hf_model.hf_config
        _tok = hf_model.tokenizer_config
        _gen = hf_model.generation_config
        logger.debug("Creating ExLlamaV3 model instance")

        self = cls()

        self.model_dir = model_directory
        self.hf_model = hf_model
        served = kwargs.get("served_model_name")
        self.served_model_name = served.strip() or None if isinstance(served, str) else None
        # Optional RYS layer map (list of layer indices or a string spec such
        # as "0..6,4..6"); must be set when the config is created so the model
        # is built with the mapped layer order
        self.config = Config.from_directory(
            str(model_directory.resolve()),
            layer_map=kwargs.get("layer_map"),
        )
        self.model = Model.from_config(self.config)
        self.tokenizer = Tokenizer.from_config(self.config)
        self.bos_token_id = self.find_bos_token()

        # Set CPU offload layers
        self.config.infer_params.moe_cpu_offload = unwrap(kwargs.get("cpu_moe_offload_layers"), 0)

        # Per-layer expert split: the tail N routed experts of every eligible
        # MoE layer run on the CPU, with dynamic placement keeping hot experts
        # in VRAM
        cpu_moe_split_experts = unwrap(kwargs.get("cpu_moe_split_experts"), 0)
        if cpu_moe_split_experts:
            if self.config.infer_params.moe_cpu_offload:
                raise ValueError(
                    "cpu_moe_split_experts and cpu_moe_offload_layers are "
                    "mutually exclusive: the split offloads part of every MoE "
                    "layer instead of whole layers."
                )
            if unwrap(kwargs.get("tensor_parallel"), False):
                raise ValueError("cpu_moe_split_experts is not supported with tensor parallelism.")
            self.config.infer_params.moe_cpu_split = cpu_moe_split_experts

        # Worker thread count for both CPU MoE modes; None defers to the
        # EXL3_MOE_CPU_THREADS env variable, then half the CPU core count
        cpu_moe_threads = kwargs.get("cpu_moe_threads")
        if cpu_moe_threads is not None:
            self.config.infer_params.moe_cpu_threads = cpu_moe_threads

        # Experimental: back the CPU MoE worker's expert arena with shared,
        # page-locked memory, so streamed prefill DMAs experts straight from
        # it and the expert split can promote experts into spare VRAM slots.
        # None defers to the EXL3_MOE_PINNED_ARENA env variable
        cpu_moe_pinned_arena = kwargs.get("cpu_moe_pinned_arena")
        if cpu_moe_pinned_arena is not None:
            self.config.infer_params.moe_cpu_pinned_arena = cpu_moe_pinned_arena
        if getattr(self.config.infer_params, "moe_cpu_pinned_arena", False):
            # The drafter's worker uses the arena too (see configure_draft_cpu_moe)
            draft_cpu_args = unwrap(kwargs.get("draft_model"), {})
            draft_offloads = draft_cpu_args.get("draft_mode") != "disabled" and (
                draft_cpu_args.get("draft_cpu_moe_offload_layers")
                or draft_cpu_args.get("draft_cpu_moe_split_experts")
            )
            if (
                self.config.infer_params.moe_cpu_offload
                or self.config.infer_params.moe_cpu_split
                or draft_offloads
            ):
                logger.info("Using a pinned expert arena for CPU MoE (cpu_moe_pinned_arena).")
            elif cpu_moe_pinned_arena:
                logger.warning(
                    "cpu_moe_pinned_arena has no effect without cpu_moe_offload_layers, "
                    "cpu_moe_split_experts or their draft_* counterparts."
                )

        # Load an n-gram embedding table (PLE models) fully into system RAM
        # instead of streaming rows from disk per forward. Must be set before
        # the model weights are loaded
        if unwrap(kwargs.get("ngram_ram"), False):
            self.config.infer_params.ngram_stream_from_disk = False
            logger.info("Loading n-gram embeddings into system RAM (ngram_ram).")

        # Stream token embedding rows from disk per forward instead of holding
        # the table in system RAM. Must be set before the weights are loaded
        if unwrap(kwargs.get("embed_stream_from_disk"), False):
            self.config.infer_params.embed_stream_from_disk = True
            logger.info("Streaming token embeddings from disk (embed_stream_from_disk).")

        # Prepare vision model if requested in config
        self.vision_model = None
        self.use_vision = kwargs.get("vision", False)
        # Must be set before the vision component is loaded
        self.config.infer_params.vision_pinned = unwrap(kwargs.get("vision_offload"), False)
        if self.use_vision:
            if "vision" in self.config.model_classes:
                self.vision_model = Model.from_config(self.config, component="vision")
                if self.config.infer_params.vision_pinned:
                    logger.info("Keeping vision model weights in system RAM (vision_offload).")
                image_embedding_cache.configure(config.memory.sysmem_multimodal_cache)
            else:
                logger.warning(
                    "The provided model does not have vision capabilities that are "
                    "supported by ExllamaV3. Vision input is disabled."
                )
                self.use_vision = False
        else:
            if "vision" in self.config.model_classes:
                logger.info(
                    "The provided model has vision capabilities, vision is disabled in config."
                )

        # Prepare the draft model config if necessary
        draft_args = unwrap(kwargs.get("draft_model"), {})
        draft_mode = unwrap(draft_args.get("draft_mode"), "model")
        if draft_mode not in {"model", "disabled", "mtp", "ngram"}:
            raise ValueError(f"Unknown exllamav3 draft mode: {draft_mode}")
        draft_model_name = draft_args.get("draft_model_name")
        self.use_draft_model = draft_mode == "mtp" or (
            draft_mode == "model" and bool(draft_model_name)
        )
        self.ngram_match_min = (
            unwrap(draft_args.get("ngram_match_min"), 2) if draft_mode == "ngram" else 0
        )
        if draft_mode == "ngram" and self.ngram_match_min <= 0:
            raise ValueError("ngram_match_min must be greater than 0 for n-gram drafting")
        self.draft_num_tokens = (
            draft_args.get("draft_num_tokens")
            if self.use_draft_model or self.ngram_match_min
            else None
        )
        self.dynamic_draft = draft_args.get("dynamic_draft", False)
        self.draft_confidence = unwrap(draft_args.get("draft_confidence"), 0.4)
        if not 0.0 < self.draft_confidence < 1.0:
            raise ValueError("draft_confidence must be between 0 and 1")

        # Long suffix-match drafting on top of whichever drafting mode is
        # active, or on its own: a job repeating its own context verbatim gets
        # this many tokens of the earlier continuation as the round's draft
        self.hybrid_draft_tokens = unwrap(draft_args.get("hybrid_draft_tokens"), 0)
        if self.hybrid_draft_tokens < 0:
            raise ValueError("hybrid_draft_tokens must be 0 (off) or greater")

        # Ceiling on the decoding rows of a speculative round, bsz * (1 + draft
        # tokens): the draft window shrinks as the batch grows so that verifying
        # the drafts doesn't cost more than the drafting saves
        self.draft_max_rows = unwrap(draft_args.get("draft_max_rows"), 0)
        if self.draft_max_rows < 0:
            raise ValueError("draft_max_rows must be 0 (off) or greater")

        # Draft through a sparse LM head of this many vocabulary columns (MTP and
        # DFlash drafters share the target's head; verification keeps the full head)
        self.sparse_draft_head = unwrap(draft_args.get("sparse_draft_head"), 0)
        if self.sparse_draft_head < 0:
            raise ValueError("sparse_draft_head must be 0 (off) or greater")

        # Always disable draft if params are incorrectly configured
        if draft_mode == "model" and draft_args and draft_model_name is None:
            logger.warning(
                "Draft model is disabled because a model name "
                "wasn't provided. Please check your config.yml!"
            )

        if self.use_draft_model:
            self.draft_gpu_split = unwrap(draft_args.get("draft_gpu_split"), [])
            if draft_mode == "mtp":
                self.draft_model_dir = self.model_dir
                self.draft_config = self.config
                self.draft_model = Model.from_config(self.draft_config, component="mtp")
                logger.info("Using main model MTP component for drafting")
            else:
                draft_model_path = pathlib.Path(unwrap(draft_args.get("draft_model_dir"), "models"))
                draft_model_path = draft_model_path / draft_model_name
                self.draft_model_dir = draft_model_path
                self.draft_config = Config.from_directory(str(draft_model_path.resolve()))
                self.draft_config.infer_params.moe_cpu_pinned_arena = getattr(
                    self.config.infer_params, "moe_cpu_pinned_arena", False
                )
                self.draft_model = Model.from_config(self.draft_config)
                logger.info(f"Using draft model: {str(draft_model_path.resolve())}")

            # Such a drafter (a Gemma4 assistant, Hy4-Flash's MTP head) loads
            # inside the target's load, next to the layers it reads, so it has
            # no split of its own
            if self.draft_model.caps.get("load_with_target") and self.draft_gpu_split:
                logger.warning(
                    "draft_gpu_split is ignored for this draft model, which loads "
                    "alongside its target model."
                )
                self.draft_gpu_split = []

            self.configure_draft_cpu_moe(draft_args, kwargs)
        else:
            self.draft_model = None
            self.draft_cache = None
            if self.ngram_match_min:
                logger.info(
                    f"Using n-gram drafting with minimum match length {self.ngram_match_min}"
                )
        if self.hybrid_draft_tokens:
            logger.info(
                f"Using hybrid drafting: {self.hybrid_draft_tokens} tokens drafted from a "
                "matching earlier passage of the context."
            )
        if self.draft_max_rows:
            logger.info(
                f"Draft windows are trimmed to keep speculative rounds within "
                f"{self.draft_max_rows} decoding rows (draft_max_rows)."
            )
        if self.sparse_draft_head and not self.use_draft_model:
            logger.warning("sparse_draft_head needs a draft model or MTP drafting and is ignored.")
            self.sparse_draft_head = 0

        # Turn off GPU split if the user is using 1 GPU
        gpu_count = torch.cuda.device_count()
        gpu_split_auto = unwrap(kwargs.get("gpu_split_auto"), True)
        gpu_split = unwrap(kwargs.get("gpu_split"), None)
        gpu_device_list = list(range(0, gpu_count))
        use_tp = unwrap(kwargs.get("tensor_parallel"), False)

        # Reserve VRAM per GPU. Read for every split mode
        default_reserve = [96]
        autosplit_reserve_megabytes = unwrap(kwargs.get("autosplit_reserve"), default_reserve)
        if isinstance(autosplit_reserve_megabytes, (int, float)) and not isinstance(
            autosplit_reserve_megabytes, bool
        ):
            autosplit_reserve_megabytes = [autosplit_reserve_megabytes]
        self.autosplit_reserve = [value / 1024 for value in autosplit_reserve_megabytes]

        # Set GPU split options
        if gpu_count == 1:
            self.gpu_split_auto = False
            logger.info("Disabling GPU split because one GPU is in use.")
        else:
            # Set tensor parallel
            if use_tp:
                self.use_tp = True
                tp_backend = unwrap(kwargs.get("tensor_parallel_backend"), "native")

                if tp_backend == "nccl" and not exllama_supports_nccl():
                    unsupported_message = "NCCL is not available. Falling back to native backend."
                    logger.warning(unsupported_message)
                    tp_backend = "native"

                self.tp_backend = tp_backend

                # TP has its own autosplit loader
                self.gpu_split_auto = False

                # The sparse drafting head only exists for layer-split loads
                if self.sparse_draft_head:
                    logger.warning(
                        "sparse_draft_head is not available in tensor parallel mode and is ignored."
                    )
                    self.sparse_draft_head = 0

            # Set GPU split options
            # Enable manual GPU split if provided
            if gpu_split:
                self.gpu_split_auto = False
                self.gpu_split = gpu_split

                gpu_device_list = [
                    device_idx for device_idx, memory in enumerate(self.gpu_split) if memory > 0
                ]
            elif gpu_split_auto and not self.use_tp:
                # Otherwise fallback to autosplit settings
                self.gpu_split_auto = gpu_split_auto

        # A manual split states how much of each GPU to use, and exllamav3 takes
        # either a reserve or a split, so the reserve is dropped for that model
        if autosplit_reserve_megabytes != default_reserve:
            if self.gpu_split:
                logger.warning("autosplit_reserve is ignored when gpu_split is set.")
            if self.draft_gpu_split:
                logger.warning(
                    "autosplit_reserve is ignored for the draft model when draft_gpu_split is set."
                )

        # A CPU-only PyTorch or a GPU build without devices can't load anything
        gpu_problem = torch_gpu_problem()
        if gpu_problem:
            raise RuntimeError(gpu_problem)

        if not hardware_supports_exllamav3(gpu_device_list):
            gpu_unsupported_message = (
                "Unable to run ExllamaV3 because an unsupported GPU is "
                "found in this configuration. \n"
                "All NVIDIA GPUs must be turing (20 series) or newer."
            )

            logger.warning(gpu_unsupported_message)

            raise RuntimeError(gpu_unsupported_message)

        # Determine max_seq_len and cache_size
        max_seq_len_user = kwargs.get("max_seq_len")
        max_seq_len_model = self.hf_model.hf_config.get_max_position_embeddings(default=None)
        max_seq_len_default = 8192

        if max_seq_len_model and not max_seq_len_user:
            max_seq_len_source = "model default"
            max_seq_len = max_seq_len_model
        elif max_seq_len_user:
            max_seq_len_source = "configured"
            max_seq_len = max_seq_len_user
        else:
            logger.warning(f"max_seq_len is undefined. Defaulting to {max_seq_len_default} tokens.")
            max_seq_len = max_seq_len_default
            max_seq_len_source = "fallback"

        cache_size_user = kwargs.get("cache_size")
        cache_size_default = max_seq_len

        if cache_size_user:
            cache_size = self.adjust_cache_size(cache_size_user)
        else:
            logger.warning(
                f"cache_size is undefined. Defaulting to {cache_size_default} tokens. "
                f"You should ideally configure cache_size explicitly."
            )
            cache_size = cache_size_default

        if max_seq_len > cache_size:
            logger.warning(
                f"The given max_seq_len ({max_seq_len}) is larger than the cache size "
                f"and will be limited to {cache_size} tokens."
            )
            max_seq_len = cache_size

        self.max_seq_len = max_seq_len
        self.cache_size = cache_size

        logger.info(
            f"Context: max_seq_len {max_seq_len:,} tokens ({max_seq_len_source}), "
            f"cache_size {cache_size:,} tokens"
        )

        # Max batch size
        default_mbs = 4 if self.model.caps.get("recurrent_states") else 128
        self.max_batch_size = unwrap(kwargs.get("max_batch_size"), default_mbs)

        # Recurrent checkpoint intervals (None = engine defaults)
        self.recurrent_checkpoint_interval = kwargs.get("recurrent_checkpoint_interval")
        self.recurrent_checkpoint_interval_pp = kwargs.get("recurrent_checkpoint_interval_pp")
        if (
            self.recurrent_checkpoint_interval is not None
            or self.recurrent_checkpoint_interval_pp is not None
        ) and not self.model.caps.get("recurrent_states"):
            logger.warning(
                "recurrent_checkpoint_interval settings are ignored because "
                "the model has no recurrent layers."
            )

        # Persistent disk cache tier (resolved once per load, so the warnings
        # don't repeat when the generator is recreated)
        self.disk_cache_kwargs = disk_cache_kwargs(config.memory)

        # Create cache
        cache_mode_default = "FP16"
        self.cache_mode = unwrap(kwargs.get("cache_mode"), cache_mode_default)
        self.recurrent_state_fp32 = unwrap(kwargs.get("recurrent_state_fp32"), False)
        logger.info(f"Recurrent state storage: {'fp32' if self.recurrent_state_fp32 else 'fp16'}")
        self.sparse_kv_sysmem_layers = unwrap(kwargs.get("sparse_kv_sysmem_layers"), 0)
        if self.sparse_kv_sysmem_layers and not engine_supports_sparse_kv_sysmem():
            logger.warning(
                "sparse_kv_sysmem_layers needs ExLlamaV3 1.7.3 or later; the installed "
                "version keeps the whole cache in VRAM."
            )
            self.sparse_kv_sysmem_layers = 0
        self.cache = self.create_cache(self.cache_mode, self.model)
        self.log_sparse_kv_sysmem()

        # Draft cache
        if self.use_draft_model:
            # Set draft cache mode
            self.draft_cache_mode = unwrap(draft_args.get("draft_cache_mode"), "FP16")
            self.draft_cache = self.create_cache(self.draft_cache_mode, self.draft_model)

        # Make sure chunk size is >= 256, keep near or below max seq len
        user_chunk_size = unwrap(kwargs.get("chunk_size"), 2048)
        self.chunk_size = self.adjust_chunk_size(user_chunk_size)
        self.shared_chunk_size = self.adjust_shared_chunk_size(kwargs.get("shared_chunk_size"))
        self.prefill_cooldown = kwargs.get("prefill_cooldown")

        # Output chunking
        output_chunking = unwrap(kwargs.get("output_chunking"), True)
        self.max_rq_tokens = self.chunk_size if output_chunking else None

        # Warm up kernels and graphs after loading, sized from the settings above
        self.warmup_enabled = unwrap(kwargs.get("warmup"), False)

        # Optional LoRAs to attach once weights are loaded, before warmup and
        # generator creation
        self.initial_loras = list(unwrap(kwargs.get("loras"), []))
        lora_dir = kwargs.get("lora_dir")
        self.lora_dir = pathlib.Path(lora_dir) if lora_dir else pathlib.Path(config.lora.lora_dir)

        # Template setup
        self.prompt_template = await find_prompt_template(
            kwargs.get("prompt_template"), model_directory
        )

        # Tool calling. "auto" resolves the format from the model itself: the
        # literal markers its chat template renders around a tool call, the
        # special tokens in its tokenizer and, as a tie-breaker, its architecture
        template_text = self.prompt_template.raw_template if self.prompt_template else None
        architecture = (self.hf_model.hf_config.architectures or [None])[0]

        def has_token(token: str) -> bool:
            return self.tokenizer.single_id(token) is not None

        self.tool_format = kwargs.get("tool_format", "auto") or None
        self.tool_format_evidence = "config"
        if self.tool_format == "auto":
            detection = detect_tool_format(template_text, has_token, architecture)
            self.tool_format = detection.tool_format
            self.tool_format_evidence = ", ".join(detection.evidence)
            if detection.ambiguous:
                logger.warning(
                    "Could not auto-detect the tool call format: the model matches "
                    + ", ".join(detection.ambiguous)
                    + " equally. Set tool_format in the model config to choose one."
                )
            elif self.tool_format is None:
                if template_text and "tools" in template_text:
                    logger.warning(
                        "No known tool call format matches this model's chat template, so "
                        "tool calls will not be parsed. Set tool_format (and the reasoning "
                        "tokens) manually in config.yml or the model's tabby_config.yml; "
                        "see the Tool Calling docs for the supported formats."
                    )
                elif template_text:
                    logger.info(
                        "The chat template has no tool support; tool calls won't be parsed."
                    )
        elif not is_supported_format(self.tool_format):
            logger.warning(f"Unrecognized tool_format in config: {self.tool_format}")
            self.tool_format = None
        if self.tool_format:
            self.tool_format = canonical_format_name(self.tool_format)

        # Catch all for template lookup errors
        if self.prompt_template:
            logger.info(f'Using template "{self.prompt_template.name}" for chat completions.')
        else:
            logger.warning(
                "Chat completions are disabled because a prompt "
                "template wasn't provided or auto-detected."
            )

        # Reasoning mode. "auto" tokens are resolved below, once the message
        # format (Harmony, Glimmer or tags) is settled
        self.reasoning = kwargs.get("reasoning", True)
        self.reasoning_start_token = kwargs.get("reasoning_start_token", "auto")
        self.reasoning_end_token = kwargs.get("reasoning_end_token", "auto")
        self.reasoning_explicit = "auto" not in (
            self.reasoning_start_token,
            self.reasoning_end_token,
        )
        self.tool_calls_in_reasoning = kwargs.get("tool_calls_in_reasoning", True)

        # Reasoning budget defaults, overridable per request
        self.reasoning_budget_tokens = kwargs.get("reasoning_budget_tokens")
        self.reasoning_budget_message = kwargs.get("reasoning_budget_message")

        # Default and forced chat template variables
        self.template_vars_default = kwargs.get("template_vars_default") or {}
        self.template_vars_force = kwargs.get("template_vars_force") or {}
        if kwargs.get("force_enable_thinking"):
            logger.warning(
                "force_enable_thinking is deprecated; use "
                "template_vars_force: {enable_thinking: true} instead."
            )
            self.template_vars_force = {
                "enable_thinking": True,
                **self.template_vars_force,
            }

        self.start_in_reasoning = kwargs.get("start_in_reasoning", "auto")
        if self.start_in_reasoning not in {"auto", "always", "never"}:
            logger.warning(
                f"Invalid start_in_reasoning value '{self.start_in_reasoning}', using 'auto'."
            )
            self.start_in_reasoning = "auto"

        # Harmony message format (gpt-oss). The channel structure is baked
        # into the checkpoint's special tokens, so auto-detect from the
        # tokenizer unless overridden in config. Supersedes the reasoning
        # and tool format settings above.
        harmony = kwargs.get("harmony")
        if self.tool_format == "harmony":
            # Harmony isn't a tag-based tool format; selecting it as one
            # enables full Harmony parsing
            if harmony is False:
                logger.warning(
                    "tool_format: harmony has no effect when harmony is set to "
                    "false; tool calls will not be parsed."
                )
            else:
                harmony = True
        if harmony is None:
            harmony = all(
                self.tokenizer.single_id(token) is not None
                for token in ("<|channel|>", "<|message|>", "<|call|>", "<|return|>")
            )
        self.harmony = bool(harmony)
        if self.harmony:
            logger.info("Using the Harmony format for reasoning and tool call parsing.")
            if self.reasoning_explicit or (self.tool_format and self.tool_format != "harmony"):
                logger.warning(
                    "Harmony supersedes the reasoning and tool format settings "
                    "in the model config; they will be ignored."
                )

        # Muse Glimmer message format. Like Harmony, the message structure is
        # baked into the checkpoint's special tokens, so auto-detect from the
        # tokenizer unless overridden in config. The token sets are disjoint
        # (Glimmer has no <|channel|>, Harmony no <|eom|>/<|eot|>), so the
        # two auto-detections cannot both trigger.
        glimmer = kwargs.get("muse_glimmer")
        if self.tool_format in ("muse_glimmer", "glimmer"):
            # Glimmer isn't a tag-based tool format; selecting it as one
            # enables full Glimmer parsing
            if glimmer is False:
                logger.warning(
                    f"tool_format: {self.tool_format} has no effect when "
                    "muse_glimmer is set to false; tool calls will not be parsed."
                )
            else:
                glimmer = True
        if glimmer is None:
            glimmer = not self.harmony and all(
                self.tokenizer.single_id(token) is not None
                for token in ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>")
            )
        if glimmer and self.harmony:
            logger.warning(
                "Both harmony and muse_glimmer are enabled; using Harmony "
                "and ignoring muse_glimmer."
            )
            glimmer = False
        self.muse_glimmer = bool(glimmer)
        if self.muse_glimmer:
            logger.info("Using the Muse Glimmer format for reasoning and tool call parsing.")
            if self.reasoning_explicit or (
                self.tool_format and self.tool_format not in ("muse_glimmer", "glimmer")
            ):
                logger.warning(
                    "Muse Glimmer supersedes the reasoning and tool format "
                    "settings in the model config; they will be ignored."
                )

        # Inkling 2 message format: likewise baked into the special tokens,
        # none of which the other two formats share
        inkling = kwargs.get("inkling")
        if self.tool_format in ("inkling", "inkling2"):
            # Inkling isn't a tag-based tool format; selecting it as one
            # enables full Inkling parsing
            if inkling is False:
                logger.warning(
                    f"tool_format: {self.tool_format} has no effect when "
                    "inkling is set to false; tool calls will not be parsed."
                )
            else:
                inkling = True
        if inkling is None:
            inkling = all(
                self.tokenizer.single_id(token) is not None
                for token in (
                    "<|message_model|>",
                    "<|content_text|>",
                    "<|end_message|>",
                    "<|content_model_end_sampling|>",
                )
            )
        if inkling and (self.harmony or self.muse_glimmer):
            logger.warning(
                "inkling is enabled along with another message format; using "
                f"{'Harmony' if self.harmony else 'Muse Glimmer'} and ignoring inkling."
            )
            inkling = False
        self.inkling = bool(inkling)
        if self.inkling:
            logger.info("Using the Inkling 2 format for reasoning and tool call parsing.")
            if self.reasoning_explicit or (
                self.tool_format and self.tool_format not in ("inkling", "inkling2")
            ):
                logger.warning(
                    "Inkling supersedes the reasoning and tool format settings "
                    "in the model config; they will be ignored."
                )

        # Resolve "auto" reasoning tokens. Harmony, Glimmer and Inkling carry
        # reasoning in their message structure, so tags don't apply there
        reasoning_evidence = "config"
        if self.harmony or self.muse_glimmer or self.inkling:
            self.reasoning_start_token = None
            self.reasoning_end_token = None
        elif self.reasoning and not self.reasoning_explicit:
            tags, reasoning_evidence = detect_reasoning_tags(
                template_text, has_token, self.tool_format
            )
            if tags:
                self.reasoning_start_token, self.reasoning_end_token = tags
            else:
                self.reasoning = False
                self.reasoning_start_token = None
                self.reasoning_end_token = None
        elif not self.reasoning:
            self.reasoning_start_token = None
            self.reasoning_end_token = None

        # One line saying what the server will parse and why
        if self.harmony:
            summary = "Harmony message format"
        elif self.muse_glimmer:
            summary = "Muse Glimmer message format"
        elif self.inkling:
            summary = "Inkling 2 message format"
        else:
            parts = []
            if self.tool_format:
                parts.append(f"tool format {self.tool_format} ({self.tool_format_evidence})")
            else:
                parts.append("no tool call parsing")
            if self.reasoning:
                parts.append(
                    f"reasoning tags {self.reasoning_start_token} {self.reasoning_end_token} "
                    f"({reasoning_evidence})"
                )
            else:
                parts.append("no reasoning parsing")
            summary = ", ".join(parts)
        logger.info(f"Response parsing: {summary}")

        return self

    def configure_draft_cpu_moe(self, draft_args: dict, kwargs: dict):
        """
        CPU MoE settings of the drafter, separate from the main model's since
        exllamav3 1.6.8: the drafter wants low latency, and its layers needn't
        have as many routed experts as the target's. It stays in VRAM unless
        given settings of its own. An MTP head shares the main model's config
        and reads the draft_* fields there; a draft model has a config of its
        own, whose main-model fields are its settings.
        """

        layers = unwrap(draft_args.get("draft_cpu_moe_offload_layers"), 0)
        split = unwrap(draft_args.get("draft_cpu_moe_split_experts"), 0)
        threads = unwrap(draft_args.get("draft_cpu_moe_threads"), kwargs.get("cpu_moe_threads"))

        if layers and split:
            raise ValueError(
                "draft_cpu_moe_split_experts and draft_cpu_moe_offload_layers are "
                "mutually exclusive: the split offloads part of every MoE layer "
                "instead of whole layers."
            )
        if (layers or split) and unwrap(kwargs.get("tensor_parallel"), False):
            raise ValueError("The draft CPU MoE options are not supported with tensor parallelism.")
        if (layers or split) and self.draft_model.caps.get("load_with_target"):
            logger.warning(
                "The draft CPU MoE options are ignored for this draft model, which "
                "loads alongside its target model."
            )
            layers = split = 0

        params = self.draft_config.infer_params
        if self.draft_config is self.config:
            params.draft_moe_cpu_offload = layers
            params.draft_moe_cpu_split = split
            if threads is not None:
                params.draft_moe_cpu_threads = threads
        else:
            # Set even when 0, so the EXL3_MOE_CPU_* environment defaults meant
            # for the main model don't carry over to the draft model
            params.moe_cpu_offload = layers
            params.moe_cpu_split = split
            if threads is not None:
                params.moe_cpu_threads = threads

        if layers:
            logger.info(f"Running {layers} MoE layers of the draft model on the CPU.")
        elif split:
            logger.info(
                f"Running {split} routed experts per MoE layer of the draft model on the CPU."
            )

    @property
    def draft_loads_separately(self) -> bool:
        """
        True when the draft model has a load of its own, ahead of the main
        model's. A drafter that reads the target's cache layers in place (Hy4
        Flash's DFly MTP head, the Gemma4 assistants) loads inside the target's
        load instead and reports no progress of its own.
        """

        return bool(
            self.use_draft_model
            and self.draft_model is not None
            and not self.draft_model.caps.get("load_with_target")
        )

    # Enforce a multiple of 256 for cache size
    # Overestimate to ensure that the cache isn't below max_seq_len
    def adjust_cache_size(self, cache_size):
        cache_remainder = cache_size % 256
        if cache_remainder != 0:
            rounded_cache_size = int(256 * ((cache_size - cache_remainder) / 256 + 1))
            logger.warning(
                f"The given cache size ({cache_size}) is "
                "not a multiple of 256.\n"
                "Overriding cache_size with an overestimated value of "
                f"{rounded_cache_size} tokens."
            )

            cache_size = rounded_cache_size

        return cache_size

    def adjust_chunk_size(self, user_chunk_size: int):
        chunk_size = max(256, user_chunk_size)
        rounded_chunk_size = (chunk_size + 255) // 256 * 256
        if chunk_size != rounded_chunk_size:
            logger.warning(
                f"The given chunk size ({chunk_size}) is "
                "not a multiple of 256.\n"
                "Overriding chunk_size with an overestimated value of "
                f"{rounded_chunk_size} tokens."
            )

            chunk_size = rounded_chunk_size

        return chunk_size

    def adjust_shared_chunk_size(self, user_shared_chunk_size: Optional[int]) -> Optional[int]:
        """
        Prefill chunk size while other jobs generate, rounded like chunk_size and
        capped at it, since the engine rejects a larger one. None keeps the
        engine default.
        """

        if user_shared_chunk_size is None:
            return None

        shared_chunk_size = self.adjust_chunk_size(user_shared_chunk_size)
        if shared_chunk_size > self.chunk_size:
            logger.warning(
                f"shared_chunk_size ({shared_chunk_size}) is larger than "
                f"chunk_size ({self.chunk_size}); using {self.chunk_size}."
            )
            shared_chunk_size = self.chunk_size

        return shared_chunk_size

    def job_max_rq_tokens(self, max_tokens: int) -> Optional[int]:
        """
        Output chunk size for a job, or None to allocate the whole completion up front.

        ExLlamaV3 reserves cache pages for prompt + max_rq_tokens per round, aligned up
        to a page (or recurrent checkpoint) boundary, regardless of max_new_tokens. A
        completion that fits inside a single chunk never requeues, so chunking it would
        only over-reserve pages and reduce concurrency. Reserve exactly what it needs.
        """

        if self.max_rq_tokens is None or max_tokens <= 0:
            return self.max_rq_tokens

        if max_tokens <= self.max_rq_tokens:
            return None

        return self.max_rq_tokens

    def create_cache(self, raw_cache_mode: str, model: Model):
        # Cast exl2 types to exl3
        match raw_cache_mode:
            case "Q4":
                raw_cache_mode = "4,4"
            case "Q6":
                raw_cache_mode = "6,6"
            case "Q8":
                raw_cache_mode = "8,8"

        split_cache_mode = re.search(r"^([2-8])\s*,\s*([2-8])$", raw_cache_mode)

        if self.draft_model:
            default_draft_tokens = self.draft_model.caps.get("default_draft_size", 4)
        elif self.ngram_match_min:
            default_draft_tokens = 4
        else:
            default_draft_tokens = 0
        # A recurrent model's rollback window (max_history) has to cover the
        # widest verification pass a round can take, a hybrid draft included
        draft_tokens = unwrap(self.draft_num_tokens, default_draft_tokens)
        batch_draft_args = {
            "max_batch_size": self.max_batch_size,
            "max_history": max(draft_tokens, self.hybrid_draft_tokens),
            "recurrent_dtype": torch.float if self.recurrent_state_fp32 else torch.half,
        }

        batch_draft_args.update(self.sparse_kv_sysmem_args(model))

        if split_cache_mode:
            draft_k_bits = int(split_cache_mode.group(1))
            draft_v_bits = int(split_cache_mode.group(2))
            cache = Cache(
                model,
                max_num_tokens=self.cache_size,
                layer_type=CacheLayer_quant,
                k_bits=draft_k_bits,
                v_bits=draft_v_bits,
                **batch_draft_args,
            )
        else:
            cache = Cache(
                model,
                max_num_tokens=self.cache_size,
                **batch_draft_args,
            )

        return cache

    def sparse_kv_sysmem_args(self, model: Model) -> dict:
        """
        Cache arguments for keeping sparse-attention cache layers in system RAM.
        With the option at 0 nothing is passed, so the engine's
        EXL3_SPARSE_KV_SYSMEM_LAYERS environment variable still applies. A
        drafter's cache always stays in VRAM, where drafting latency matters most.
        """

        if not engine_supports_sparse_kv_sysmem():
            return {}
        if model is not self.model:
            return {"sysmem": False}
        if self.sparse_kv_sysmem_layers > 0:
            return {"sysmem_num_layers": self.sparse_kv_sysmem_layers}
        return {}

    def log_sparse_kv_sysmem(self):
        offloaded = getattr(self.cache, "sysmem_num_layers", 0) or 0
        if offloaded:
            logger.info(f"Sparse attention cache: {offloaded} layers in system RAM")
        elif self.sparse_kv_sysmem_layers > 0:
            logger.warning(
                "sparse_kv_sysmem_layers is set, but this model has no sparse attention "
                "(QSA or DSA) cache layers to offload."
            )

    def model_info(self) -> ModelCard:
        """
        Returns a dictionary of the current model's configuration parameters.

        Returns:
            Model parameters provided by the backend
        """

        model_params = ModelCardParameters(
            max_seq_len=self.max_seq_len,
            cache_size=self.cache_size,
            max_batch_size=self.max_batch_size,
            cache_mode=self.cache_mode,
            chunk_size=self.chunk_size,
            use_vision=self.use_vision,
        )

        if self.prompt_template:
            model_params.prompt_template = self.prompt_template.name
            model_params.prompt_template_content = self.prompt_template.raw_template

        model_card = ModelCard(
            id=self.served_model_name or self.model_dir.name,
            parameters=model_params,
            meta=read_model_meta(self.model_dir, n_ctx=self.max_seq_len, include_size=True),
            max_model_len=self.max_seq_len,
        )

        return model_card

    async def wait_for_jobs(self, skip_wait: bool = False):
        """
        Polling to wait for any active generation jobs to complete.

        Args:
            skip_wait: If True, cancel jobs immediately instead of waiting.
        """

        if not self.generator:
            return

        # Immediately abort all jobs if asked (and say so only if there are any)
        if skip_wait and self.active_job_ids:
            logger.warning(
                "Immediately terminating all jobs. Clients will have their requests cancelled.\n"
            )

            for job in list(self.active_job_ids.values()):
                if job:
                    await job.cancel()

        while len(self.active_job_ids) > 0:
            await asyncio.sleep(0.01)

    @staticmethod
    def _resolve_lora_path(lora_directory: pathlib.Path, name: str) -> Optional[pathlib.Path]:
        """
        Resolve a LoRA folder name relative to lora_directory, rejecting
        absolute paths or '..' segments that escape the directory.
        """

        if not isinstance(name, str) or not name.strip():
            return None
        if pathlib.Path(name).is_absolute():
            return None

        root = pathlib.Path(os.path.abspath(os.path.normpath(lora_directory)))
        candidate = pathlib.Path(os.path.abspath(os.path.normpath(root / name)))
        if candidate == root or not candidate.is_relative_to(root):
            return None

        return candidate

    def _check_lora_compatibility(self) -> Optional[str]:
        """Return an error reason if this container cannot load LoRAs, else None."""

        if self.use_tp:
            return (
                "LoRAs can't be loaded with tensor parallelism: ExLlamaV3 doesn't apply "
                "them to tensor-parallel sliced layers, so they would have no effect."
            )

        if self.disk_cache_kwargs:
            return (
                "LoRAs can't be loaded with the disk cache enabled: its fingerprint doesn't "
                "cover runtime adapters, so base model and adapter K/V pages would be mixed. "
                "Unset disk_cache_dir to use LoRAs."
            )

        return None

    async def _attach_loras(
        self, lora_directory: pathlib.Path, loras: List[dict]
    ) -> Tuple[List[str], List[str]]:
        """
        Attach each LoRA in `loras` onto self.model. Caller must hold load_lock.
        """

        success: List[str] = []
        failure: List[str] = []

        for lora in loras:
            name = lora.get("name") if isinstance(lora, dict) else getattr(lora, "name", None)
            if not name:
                logger.warning(
                    "One of your loras does not have a name. "
                    "Please check your config.yml! Skipping lora load."
                )
                continue

            adapter_path = self._resolve_lora_path(lora_directory, name)
            if adapter_path is None:
                logger.error(f"Lora path {name!r} escapes the lora directory; skipping.")
                failure.append(name)
                continue

            raw_scaling = (
                lora.get("scaling") if isinstance(lora, dict) else getattr(lora, "scaling", None)
            )
            scaling = unwrap(raw_scaling, 1.0)
            logger.info(f"Adding lora: {name} at scaling {scaling}")

            try:
                # Reads and applies the weights, off the event loop
                adapter = await asyncio.to_thread(
                    LoRA.from_directory, self.model, str(adapter_path), scaling
                )
            except Exception as exc:
                logger.error(f"Failed to load lora {name}: {exc}")
                failure.append(name)
                continue

            if not adapter.target_modules:
                adapter.unload()
                logger.error(
                    f"Lora {name} matched no layers of this model. "
                    "Is it an adapter for a different base model?"
                )
                failure.append(name)
                continue

            self.loras.append(LoadedLora(name=name, scaling=scaling, lora=adapter))
            success.append(name)
            logger.info(f"Lora successfully added: {name}")

        return success, failure

    async def load_loras(self, lora_directory: pathlib.Path, **kwargs) -> Dict[str, List[str]]:
        """
        Atomically replaces active LoRA adapters on the model and rebuilds the generator.

        Waits for running jobs (or cancels them with skip_wait) first. Existing
        adapters are unloaded and new ones are applied under a single load_lock
        acquisition, so no request runs against a half-switched state and the
        generator (and its prompt cache) is rebuilt at most once.

        Args:
            lora_directory: Directory holding one PEFT adapter folder per lora.
            **kwargs: loras (list of dicts with a name and an optional scaling)
                and skip_wait.

        Returns:
            The names of the loras that loaded and of those that failed.
        """

        loras = unwrap(kwargs.get("loras"), [])
        names = [
            name
            for lora in loras
            if (
                name := (
                    lora.get("name") if isinstance(lora, dict) else getattr(lora, "name", None)
                )
            )
        ]

        incompatible = self._check_lora_compatibility()
        if incompatible:
            logger.error(incompatible)
            return {"success": [], "failure": names}

        success: List[str] = []
        failure: List[str] = []

        try:
            await self.load_lock.acquire()

            # Wait for existing generation jobs to finish
            await self.wait_for_jobs(kwargs.get("skip_wait"))

            had_loras = bool(self.loras)
            if had_loras:
                for loaded in self.loras:
                    loaded.lora.unload()
                self.loras = []

            success, failure = await self._attach_loras(lora_directory, loras)

            # The weights changed under the prompt cache: its pages and recurrent
            # checkpoints would be reused for prompts they no longer match
            if success or had_loras:
                await self.create_generator(lock_held=True)
        finally:
            self.load_lock.release()

            async with self.load_condition:
                self.load_condition.notify_all()

        return {"success": success, "failure": failure}

    def get_loras(self) -> List[LoadedLora]:
        """The LoRAs currently applied to the model, in load order."""

        return list(self.loras)

    async def load_gen(self, progress_callback=None, **kwargs):
        """
        Loads the model into memory, yielding progress updates.

        Args:
            progress_callback: Optional callback for progress updates.
            **kwargs: Additional loading options.

        Yields:
            Progress updates
        """

        try:
            await self.load_lock.acquire()

            # Wait for existing generation jobs to finish
            await self.wait_for_jobs(kwargs.get("skip_wait"))

            load_start = time.perf_counter()
            generator = self.load_model_sync(progress_callback)
            async for value in iterate_in_threadpool(generator):
                yield value

            # Attach startup / per-load LoRAs before warmup and generator creation
            # so warmup captures the adapted graphs and the generator is built once
            initial_loras = getattr(self, "initial_loras", None)
            if initial_loras:
                incompatible = self._check_lora_compatibility()
                if incompatible:
                    logger.error(incompatible)
                else:
                    lora_dir = getattr(self, "lora_dir", None) or pathlib.Path(config.lora.lora_dir)
                    await self._attach_loras(lora_dir.resolve(), initial_loras)

            # Warm up before the generator attaches to the cache: the passes
            # write into its leading pages and borrow recurrent-state slots
            if self.warmup_enabled:
                async for value in self.warmup_gen():
                    yield value

            # Create async generator
            await self.create_generator()

            # Clean up any extra vram usage from torch and cuda
            # (Helps reduce VRAM bottlenecking on Windows)
            gc.collect()
            torch.cuda.empty_cache()

            # Cleanup and update model load state
            self.loaded = True
            logger.info(f"Model loaded in {time.perf_counter() - load_start:.1f} s")
        finally:
            self.load_lock.release()

            async with self.load_condition:
                self.load_condition.notify_all()

    async def warmup_gen(self):
        """
        Run exllamav3's warmup on the loaded model in a worker thread, yielding
        (passes done, total passes) as it progresses so the caller can show a
        bar. Pays kernel compilation, autotuning and graph capture up front for
        the shapes this container will actually use. A failing pass is reported
        by the engine and skipped; a failure of the whole routine is logged and
        loading continues, since warmup is only an optimization.
        """

        loop = asyncio.get_running_loop()
        progress: asyncio.Queue = asyncio.Queue()

        def callback(done: int, total: int):
            loop.call_soon_threadsafe(progress.put_nowait, (done, total))

        # Match the decode step lengths the generator will run: single tokens,
        # or draft windows plus the verified token when drafting is on
        draft_tokens = 0
        if self.use_draft_model or self.ngram_match_min:
            draft_tokens = unwrap(self.draft_num_tokens, 4)
        draft_tokens = max(draft_tokens, self.hybrid_draft_tokens)
        max_q_len = max(8, draft_tokens + 1)

        finished = object()

        @torch.inference_mode()
        def run():
            try:
                return self.model.warmup(
                    cache=self.cache,
                    max_chunk_size=self.chunk_size,
                    max_batch_size=self.max_batch_size,
                    max_q_len=max_q_len,
                    callback=callback,
                )
            finally:
                # Queued after every progress callback, so the consumer below
                # sees all of them before it stops
                loop.call_soon_threadsafe(progress.put_nowait, finished)

        started = time.perf_counter()
        task = loop.run_in_executor(None, run)
        announced = False
        while True:
            item = await progress.get()
            if item is finished:
                break
            done, total = item
            if not announced:
                announced = True
                yield 0, total
            yield done, total

        # The sentinel is queued from the worker before the executor future
        # resolves, so wait for the result rather than reading it
        try:
            failures = await task
        except Exception as exc:
            logger.warning(f"Warmup failed and was skipped: {exc}")
            return

        elapsed = time.perf_counter() - started
        if failures:
            logger.warning(
                f"Warmup finished in {elapsed:.1f} s with {len(failures)} failed pass(es): "
                + ", ".join(failures)
            )
        else:
            logger.info(f"Warmup finished in {elapsed:.1f} s")

    @torch.inference_mode()
    def load_model_sync(self, progress_callback=None):
        # exllamav3 asserts on reserve_per_device and use_per_device together,
        # so a model with a manual split gets the split and not the reserve
        if self.use_vision:
            for value in self.vision_model.load_gen(
                reserve_per_device=None if self.gpu_split else self.autosplit_reserve,
                use_per_device=self.gpu_split or None,
                callback=progress_callback,
            ):
                if value:
                    yield value

        if self.draft_loads_separately:
            for value in self.draft_model.load_gen(
                reserve_per_device=(
                    None if (self.gpu_split or self.draft_gpu_split) else self.autosplit_reserve
                ),
                use_per_device=self.draft_gpu_split or None,
                callback=progress_callback,
            ):
                if value:
                    yield value
        elif self.use_draft_model:
            logger.info(
                f"Draft model {self.draft_model_dir} loads with its target model, "
                "skipping its standalone load"
            )

        # Without a manual split the engine autosplits with the reserve, over
        # however many devices are visible
        if self.use_tp:
            split_mode = "tensor parallel"
        elif self.gpu_split:
            split_mode = "manual GPU split"
        elif torch.cuda.device_count() == 1:
            split_mode = "single GPU"
        else:
            split_mode = "autosplit"

        logger.info(f"Loading model {self.model_dir} ({split_mode})")

        # The draft model is handed to the main load so the autosplit budgets
        # for what the drafter reads off the target (DFlash taps hidden states
        # of several layers, which stay resident on their devices during prefill)
        for value in self.model.load_gen(
            tensor_p=self.use_tp,
            tp_backend=self.tp_backend,
            reserve_per_device=None if self.gpu_split else self.autosplit_reserve,
            use_per_device=self.gpu_split,
            callback=progress_callback,
            max_chunk_size=self.chunk_size,
            max_batch_size=self.max_batch_size,
            draft_model=self.draft_model if self.use_draft_model else None,
        ):
            if value:
                yield value

    async def create_generator(self, lock_held: bool = False):
        """
        Create and save a Exllama generator class.

        When a generator already exists (recovery after a latched generation
        error) it is closed, dereferenced and garbage collected before the
        replacement is constructed. close() is what actually frees the old
        generator's host-side caches: the failed jobs and their tracebacks keep
        the object itself reachable for a while, so the collection is best-effort.

        Args:
            lock_held: The caller already holds the load lock and has emptied the
                job queue (LoRA load and unload). The lock is neither acquired
                nor released here, and running jobs are not cancelled.
        """

        try:
            # Don't acquire locks unless a model is loaded
            if self.loaded:
                if not lock_held:
                    await self.load_lock.acquire()

                    # Immediately cancel all jobs
                    await self.wait_for_jobs(skip_wait=True)

                # Retire the previous generator before replacing it. Cancelling the
                # jobs alone leaves its iteration task alive, parked on an emptied
                # job condition that nothing will ever signal again, which keeps the
                # old sync Generator reachable for the life of the process. close()
                # stops the task and wakes any consumer still parked on a job queue.
                # After a latch the task has already exited, so this is a no-op there.
                if self.generator is not None:
                    await self.generator.close()

                    # close() only releases the CPU K/V page cache tier. The old
                    # Generator still owns its recurrent checkpoint cache (up to
                    # sysmem_recurrent_cache of system RAM) and its pinned staging
                    # buffers until it is collected, and the generator/page table
                    # reference cycle keeps it alive until the cyclic GC runs. Held
                    # through the constructor below, the old and the new caches are
                    # resident at once, which on a host sized for one set means
                    # swapping or the OOM killer in the middle of recovery.
                    self.generator = None
                    gc.collect()
                    torch.cuda.empty_cache()

            # Recurrent checkpoint intervals are only passed when configured,
            # so the engine defaults apply otherwise
            checkpoint_kwargs = {}
            if self.recurrent_checkpoint_interval is not None:
                checkpoint_kwargs["recurrent_checkpoint_interval"] = (
                    self.recurrent_checkpoint_interval
                )
            if self.recurrent_checkpoint_interval_pp is not None:
                checkpoint_kwargs["recurrent_checkpoint_interval_pp"] = (
                    self.recurrent_checkpoint_interval_pp
                )

            # Create new generator
            self.generator = AsyncGenerator(
                model=self.model,
                cache=self.cache,
                draft_model=self.draft_model,
                draft_cache=self.draft_cache,
                tokenizer=self.tokenizer,
                max_batch_size=self.max_batch_size,
                max_chunk_size=self.chunk_size,
                shared_chunk_size=self.shared_chunk_size,
                prefill_cooldown=self.prefill_cooldown,
                recurrent_cache_size=config.memory.sysmem_recurrent_cache * 1024**2,
                cpu_cache_size=config.memory.sysmem_kv_cache * 1024**2,
                num_draft_tokens=self.draft_num_tokens,
                dynamic_draft_tokens=self.dynamic_draft,
                draft_confidence=self.draft_confidence,
                ngram_match_min=self.ngram_match_min,
                hybrid_draft_tokens=self.hybrid_draft_tokens,
                draft_max_rows=self.draft_max_rows,
                sparse_draft_head=self.sparse_draft_head,
                **checkpoint_kwargs,
                **self.disk_cache_kwargs,
            )

            # Update the state of the container var
            if self.max_batch_size is None:
                self.max_batch_size = self.generator.generator.max_batch_size

            # Report the effective intervals (the engine rounds the ingestion
            # interval up to a multiple of chunk_size)
            generator = self.generator.generator
            if checkpoint_kwargs and generator.recurrent_cache is not None:
                logger.info(
                    "Using recurrent checkpoint intervals: "
                    f"{generator.recurrent_checkpoint_interval} tokens (generation), "
                    f"{generator.recurrent_checkpoint_interval_pp} tokens (prompt ingestion)."
                )

            # What the disk cache directory already holds for this model and
            # cache configuration (from an earlier process, usually)
            disk_cache = getattr(generator, "disk_page_cache", None)
            if disk_cache is not None:
                stats = generator.get_cache_stats()
                logger.info(
                    f"Disk cache: {disk_cache.dir} holds {stats['disk_pages']:,} pages "
                    f"({stats['disk_cached_tokens']:,} reusable tokens) and "
                    f"{stats['disk_states']:,} recurrent checkpoints, "
                    f"{stats['disk_used_bytes'] / 1024**3:.2f} GB of "
                    f"{stats['disk_max_bytes'] / 1024**3:.2f} GB."
                )
        finally:
            # This means the generator is being recreated
            # The load lock is already released in the load function, and a
            # caller that holds it (lock_held) releases it itself
            if self.loaded and not lock_held:
                self.load_lock.release()

                async with self.load_condition:
                    self.load_condition.notify_all()

    async def unload(self, loras_only: bool = False, **kwargs):
        """
        Unloads the model and associated resources from memory.

        Args:
            loras_only: If True, only unload LoRAs.
            **kwargs: Additional unloading options (e.g., shutdown).
        """

        # LoRA-only unloads rebuild the generator, which drops its prompt cache:
        # the cached K/V pages were computed with the adapters applied
        if loras_only:
            try:
                await self.load_lock.acquire()

                # Wait for other jobs to finish
                await self.wait_for_jobs(kwargs.get("skip_wait"))

                if not self.loras:
                    return

                for loaded in self.loras:
                    loaded.lora.unload()

                self.loras = []
                await self.create_generator(lock_held=True)

                logger.info("Loras unloaded.")
            finally:
                self.load_lock.release()

                async with self.load_condition:
                    self.load_condition.notify_all()

            return

        # Used when shutting down the server
        do_shutdown = kwargs.get("shutdown")

        try:
            if not do_shutdown:
                await self.load_lock.acquire()

                # Wait for other jobs to finish
                await self.wait_for_jobs(kwargs.get("skip_wait"))

            # Clear the image embedding cache
            clear_image_embedding_cache()

            # Retire the generator while the cache tensors are still there:
            # closing it persists what is only in VRAM to the disk cache, and
            # releases the host tiers through the tensor-parallel ranks
            if self.generator is not None:
                await self.generator.close()
                self.generator = None

            self.model.unload()
            self.loras = []
            self.model = None
            self.config = None
            self.cache = None
            self.tokenizer = None

            if self.use_draft_model:
                self.draft_model.unload()
                self.draft_model = None
                self.draft_config = None
                self.draft_cache = None

            if self.use_vision:
                self.vision_model.unload()
                self.vision_model = None

            gc.collect()
            torch.cuda.empty_cache()

            logger.info("Model unloaded.")
        finally:
            if not do_shutdown:
                self.load_lock.release()

                async with self.load_condition:
                    self.load_condition.notify_all()

    def find_bos_token(self) -> Optional[int]:
        """
        The model's BOS token ID, or None if it has none. When the config files
        don't name one, the tokenizer falls back to ID 1. That's right for
        Mistral's <s>, but in GLM's vocabulary (4.7 onwards) it's a quotation
        mark, so the fallback only counts if it's a special token.
        """

        bos_id = self.tokenizer.bos_token_id
        if bos_id is None or self.hf_model.declares_bos_token():
            return bos_id

        token = self.tokenizer.tokenizer.get_added_tokens_decoder().get(bos_id)
        return bos_id if token is not None and token.special else None

    def encode_prompt(
        self,
        text: str,
        add_bos: bool,
        encode_special_tokens: bool = True,
        embeddings: Optional[list] = None,
    ) -> torch.Tensor:
        """
        Token IDs for a prompt as a (1, n) tensor, from the encode cache when the
        same text was encoded recently with the same options. The tensor is
        shared between callers and must not be modified in place (the engine
        copies it into the job's own buffer). Prompts with multimodal
        embeddings are never cached: their placeholder IDs belong to the
        embeddings passed in.
        """

        if embeddings:
            return self.tokenizer.encode(
                text,
                add_bos=add_bos,
                encode_special_tokens=encode_special_tokens,
                embeddings=embeddings,
            )

        # Containers are also built without __init__ in places
        cache = getattr(self, "encode_cache", None)
        if cache is None:
            cache = self.encode_cache = OrderedDict()

        key = (text, bool(add_bos), bool(encode_special_tokens))
        ids = cache.get(key)
        if ids is not None:
            cache.move_to_end(key)
            return ids

        ids = self.tokenizer.encode(
            text,
            add_bos=add_bos,
            encode_special_tokens=encode_special_tokens,
            embeddings=[],
        )
        cache[key] = ids
        while len(cache) > ENCODE_CACHE_ENTRIES:
            cache.popitem(last=False)
        return ids

    async def encode_prompt_async(
        self,
        text: str,
        add_bos: bool,
        encode_special_tokens: bool = True,
        embeddings: Optional[list] = None,
    ) -> torch.Tensor:
        """
        Async counterpart to encode_prompt(). Cache hits and short prompts run
        inline; cache misses for long text prompts run on a worker thread so
        Rust tokenization (which releases the GIL) does not stall the event loop.
        """

        if embeddings or len(text) < ENCODE_THREAD_THRESHOLD_CHARS:
            return self.encode_prompt(
                text,
                add_bos=add_bos,
                encode_special_tokens=encode_special_tokens,
                embeddings=embeddings,
            )

        cache = getattr(self, "encode_cache", None)
        if cache is None:
            cache = self.encode_cache = OrderedDict()

        key = (text, bool(add_bos), bool(encode_special_tokens))
        ids = cache.get(key)
        if ids is not None:
            cache.move_to_end(key)
            return ids

        ids = await asyncio.to_thread(
            self.tokenizer.encode,
            text,
            add_bos=add_bos,
            encode_special_tokens=encode_special_tokens,
            embeddings=[],
        )
        cache[key] = ids
        while len(cache) > ENCODE_CACHE_ENTRIES:
            cache.popitem(last=False)
        return ids

    def encode_tokens(self, text: str, **kwargs) -> List[int]:
        """
        Encodes a string of text into a list of token IDs.

        Args:
            text: The input text string.
            **kwargs: Backend-specific encoding options (e.g., add_bos_token).

        Returns:
            A list of integer token IDs.
        """

        mm_embeddings: MultimodalEmbeddingWrapper = kwargs.get("embeddings")
        mm_embeddings_content = mm_embeddings.content if mm_embeddings else []

        # A model without a BOS token gets none, even if the request asks
        add_bos_token = unwrap(kwargs.get("add_bos_token"), self.hf_model.add_bos_token())

        return (
            self.encode_prompt(
                text,
                add_bos=add_bos_token and self.bos_token_id is not None,
                encode_special_tokens=unwrap(kwargs.get("encode_special_tokens"), True),
                embeddings=mm_embeddings_content,
            )
            .flatten()
            .tolist()
        )

    def decode_tokens(self, ids: List[int], **kwargs) -> str:
        """
        Decodes a list of token IDs back into a string.

        Args:
            ids: A list of integer token IDs.
            **kwargs: Backend-specific decoding options (e.g., decode_special_tokens).

        Returns:
            The decoded text string.
        """

        ids = torch.tensor([ids])
        return self.tokenizer.decode(
            ids,
            decode_special_tokens=unwrap(kwargs.get("decode_special_tokens"), True),
        )[0]

    def get_special_tokens(self, add_bos_token: bool = True, ban_eos_token: bool = False):
        """
        Gets special tokens used by the model/tokenizer.

        Args:
            **kwargs: Options like add_bos_token, ban_eos_token.

        Returns:
            A dictionary mapping special token names (e.g., 'bos_token', 'eos_token')
            to their string or ID representation.
        """

        return {
            "bos_token": (
                self.tokenizer.bos_token if add_bos_token and self.bos_token_id is not None else ""
            ),
            "eos_token": self.tokenizer.eos_token if not ban_eos_token else "",
            "pad_token": self.tokenizer.pad_token,
            "unk_token": self.tokenizer.unk_token,
        }

    def validate_context_length(
        self,
        prompt: str,
        params: BaseSamplerRequest,
        mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
    ):
        # Only the count is needed, and the encoding is reused by the job
        add_bos_token = unwrap(params.add_bos_token, self.hf_model.add_bos_token())
        context_len = self.encode_prompt(
            prompt,
            add_bos=add_bos_token and self.bos_token_id is not None,
            embeddings=mm_embeddings.content if mm_embeddings else [],
        ).numel()
        if context_len == 0:
            raise EmptyPromptError(
                "The prompt is empty, and this model doesn't start with a BOS token, "
                "so there is nothing to generate from."
            )
        validate_context_requirements(
            context_len,
            self.max_seq_len,
            self.cache.max_num_tokens,
            self.generator.generator.max_draft_tokens,
        )

    async def validate_context_length_async(
        self,
        prompt: str,
        params: BaseSamplerRequest,
        mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
    ):
        add_bos_token = unwrap(params.add_bos_token, self.hf_model.add_bos_token())
        ids = await self.encode_prompt_async(
            prompt,
            add_bos=add_bos_token and self.bos_token_id is not None,
            embeddings=mm_embeddings.content if mm_embeddings else [],
        )
        context_len = ids.numel()
        if context_len == 0:
            raise EmptyPromptError(
                "The prompt is empty, and this model doesn't start with a BOS token, "
                "so there is nothing to generate from."
            )
        validate_context_requirements(
            context_len,
            self.max_seq_len,
            self.cache.max_num_tokens,
            self.generator.generator.max_draft_tokens,
        )

    async def generate(
        self,
        request_id: str,
        prompt: str,
        params: BaseSamplerRequest,
        abort_event: Optional[asyncio.Event] = None,
        mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
    ) -> Dict[str, Any]:
        """
        Generates a complete response for a given prompt and parameters.

        Args:
            request_id: Unique identifier for the generation request.
            prompt: The input prompt string.
            params: Sampling and generation parameters.
            abort_event: An asyncio Event to signal cancellation.
            mm_embeddings: Optional multimodal embeddings.

        Returns:
            A dictionary containing the generation info
        """

        generations = []
        async for generation in self.stream_generate(
            request_id,
            prompt,
            params,
            abort_event,
            mm_embeddings,
        ):
            if generation is None:
                continue
            generations.append(generation)

        joined_generation = {
            "text": "",
            "prompt_tokens": 0,
            "generation_tokens": 0,
            "offset": [],
            "token_probs": {},
            "logprobs": [],
        }

        if generations:
            # Get finish_reason first and then shift where -1 points to
            if "finish_reason" in generations[-1]:
                finish_chunk = generations.pop()
                joined_generation = {**joined_generation, **finish_chunk}
            else:
                joined_generation["finish_reason"] = "stop"

        if len(generations) > 0:
            for generation in generations:
                joined_generation["text"] += unwrap(generation.get("text"), "")
                joined_generation["offset"].append(unwrap(generation.get("offset"), -1))
                joined_generation["token_probs"].update(unwrap(generation.get("token_probs"), {}))

                # Include empty logprob dicts for index preservation
                joined_generation["logprobs"].append(unwrap(generation.get("logprobs"), {}))

            joined_generation["prompt_tokens"] = unwrap(generations[-1].get("prompt_tokens"), 0)
            joined_generation["generated_tokens"] = unwrap(
                generations[-1].get("generated_tokens"), 0
            )

        return joined_generation

    async def stream_generate(
        self,
        request_id: str,
        prompt: str,
        params: BaseSamplerRequest,
        disconnect_handler: DisconnectHandler = None,
        mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
        reasoning_phase: Optional[bool] = None,
        channel_parser=None,
        label: Optional[str] = None,
        return_logits: bool = False,
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        Generates a response iteratively (streaming) for a given prompt.

        Args:
            request_id: Unique identifier for the generation request.
            prompt: The input prompt string.
            params: Sampling and generation parameters.
            disconnect_handler: Disconnect context
            mm_embeddings: Optional multimodal embeddings.
            reasoning_phase: Whether the response starts inside a reasoning
                block, for callers that track reasoning and report changes
                through set_generation_phase(). While reasoning, the request's
                reasoning overrides apply and grammar filters are off. None
                (default) for callers that don't: one set of settings and
                filters from the first token.
            channel_parser: The caller's ChannelStreamParser, for a response
                of headed messages that has yet to reach its content, where
                grammar filters wait for the first content message.
            label: Short name for the request in console logs.
            return_logits: Attach the raw logits of each generated position to
                its chunk ("logits", shape (1, n, vocab)), for callers that read
                the next-token distribution (the decision endpoints).

        Yields:
            Generation chunks
        """

        try:
            # Wait for load lock to be freed before processing
            # Mainly used for loras and other operations where the class is available
            async with self.load_condition:
                await self.load_condition.wait_for(lambda: not self.load_lock.locked())

            # If the model is being unloaded, don't accept new requests
            if not self.loaded:
                raise RuntimeError(
                    "Model is being unloaded. Cannot process new generation requests."
                )

            # Mark that the job is running
            self.active_job_ids[request_id] = None

            # Yield from the internal generator
            async for generation_chunk in self.generate_gen(
                request_id=request_id,
                prompt=prompt,
                params=params,
                disconnect_handler=disconnect_handler,
                mm_embeddings=mm_embeddings,
                reasoning_phase=reasoning_phase,
                channel_parser=channel_parser,
                label=label,
                return_logits=return_logits,
            ):
                yield generation_chunk
        finally:
            # Clean up and remove the job from active IDs
            del self.active_job_ids[request_id]

    async def _explore_job(
        self,
        jobs: "JobGroup",
        input_ids: torch.Tensor,
        sampler,
        max_new_tokens: int,
        stop_conditions: List[int],
        disconnect_handler: DisconnectHandler,
        job_status=None,
        token_healing: bool = False,
    ) -> Optional[dict]:
        """Runs a job to its end, returning its last result, or None if it was cancelled."""

        try:
            job = AsyncJob(
                self.generator,
                sampler=sampler,
                input_ids=input_ids,
                max_new_tokens=max_new_tokens,
                decode_special_tokens=True,
                stop_conditions=stop_conditions,
                token_healing=token_healing,
                max_rq_tokens=self.job_max_rq_tokens(max_new_tokens),
            )
        except AssertionError as ex:
            if "cannot be enqueued" not in str(ex):
                raise
            raise ContextLengthExceededError(
                f"{ex}. The request exceeds the available context size."
            ) from ex

        jobs.add(job)
        await disconnect_handler.add_cleanup_task(id(job), job.cancel, ())

        async for result in job:
            await disconnect_handler.poll()

            if job_status is not None:
                stage = result.get("stage")
                if stage == "started":
                    job_status.started(self._job_cached_tokens(job))
                elif stage == "prefill":
                    job_status.prefill(
                        result.get("curr_progress", 0), result.get("max_progress", 0)
                    )

            if result.get("eos"):
                await disconnect_handler.finish(id(job))
                return result

        return None

    async def explore_continuations(
        self,
        request_id: str,
        prompt: str,
        params: BaseSamplerRequest,
        max_options: int,
        max_branch_tokens: int,
        disconnect_handler: DisconnectHandler,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Finds the ways a prompt can go on under the request's sampler settings. One job
        finds the tokens that pass truncation next, then one job per token follows it for
        as long as a single token keeps passing. Their shared prompt is deduplicated by
        the page cache, so only what differs is processed. Stop strings and banned strings
        take no part: this shows what the sampler allows.

        With token healing the prompt's last token is sampled again first, limited to
        tokens that start with it. Those that extend it are options, with its place in
        the prompt taken by the longer token. If it can also stay as it is, that isn't an
        option itself but leads to the tokens after it, which share its probability. So
        each option's probability is still that of a generation starting with its text.

        Returns the fields of a ContinuationsResponse.
        """

        label = label or f"request {request_id}"
        started_at = time.time()

        async with self.load_condition:
            await self.load_condition.wait_for(lambda: not self.load_lock.locked())
        if not self.loaded:
            raise RuntimeError("Model is being unloaded. Cannot process new generation requests.")

        add_bos_token = unwrap(params.add_bos_token, self.hf_model.add_bos_token())
        input_ids = await self.encode_prompt_async(
            prompt,
            add_bos=add_bos_token and self.bos_token_id is not None,
            encode_special_tokens=True,
            embeddings=[],
        )
        context_len = input_ids.size(dim=-1)
        validate_context_requirements(
            context_len,
            self.max_seq_len,
            self.cache.max_num_tokens,
            self.generator.generator.max_draft_tokens,
        )
        room = self.max_seq_len - context_len - 1
        if room < 1:
            raise ContextLengthExceededError(
                f"The prompt fills the context ({context_len} of {self.max_seq_len} tokens)."
            )

        greedy = params.temperature == 0
        builder = ExllamaV3SamplerBuilder.from_params(params, self.tokenizer, self.max_seq_len)
        truncated = greedy or any(
            name in ("min_p", "top_k", "top_p") for name, _ in builder.settings
        )
        settings_text = format_settings(list(builder.settings), params)
        log_request_start(label, context_len, settings_text)

        eos_tokens = self.hf_model.eos_tokens() or [self.tokenizer.eos_token_id]
        stop_tokens = {*eos_tokens, *self.config.eos_token_id_list}
        healing = unwrap(params.token_healing, False) and self._can_heal(input_ids, stop_tokens)
        # Ends a path at a branch point. Any token that doesn't end generations will do
        # as a path can only reach it by way of being the single token to pass
        branch_token = next(
            token
            for token in range(self.tokenizer.actual_vocab_size - 1, -1, -1)
            if token not in stop_tokens
        )
        stop_conditions = [*stop_tokens, branch_token]

        def decode(ids: List[int]) -> str:
            return self.decode_tokens(ids, decode_special_tokens=True) if ids else ""

        # Decoding alone can drop what a tokenizer leaves off the start of a text
        context = input_ids[0, -SS_OnlyPath.TAIL :].tolist()

        def span_text(ids: List[int], replaces_last: bool = False) -> str:
            base = context[:-1] if replaces_last else context
            return decode(base + ids)[len(decode(context)) :]

        jobs = JobGroup()
        self.active_job_ids[request_id] = jobs
        job_status = status_display.add_job(request_id, label, context_len)
        job_status.is_waiting = lambda: bool(jobs.jobs) and all(map(self._job_pending, jobs.jobs))
        job_status.set_prompt(prompt)

        async def cancel_from_status():
            job_status.cancel_requested = True
            await jobs.cancel()

        job_status.cancel = cancel_from_status

        options = []
        generated_tokens = 0
        cached_tokens = 0
        passing = 0
        tasks = []

        try:
            found = (
                SS_HealedCandidates(max_options, input_ids[0, -1].item(), branch_token)
                if healing
                else SS_Candidates(max_options)
            )
            result = await self._explore_job(
                jobs,
                input_ids,
                builder.build_explorer(greedy, found),
                1,
                stop_conditions,
                disconnect_handler,
                job_status,
                token_healing=healing,
            )
            if result is not None:
                cached_tokens = round(result.get("cached_tokens") or 0)
                generated_tokens += 1
                job_status.generated(generated_tokens)

            # (token, probability, whether it takes the place of the last token)
            candidates = []
            passing = found.count
            if healing:
                stays = 0.0
                for token, prob in found.candidates or []:
                    if token == found.last_token:
                        stays = prob
                        passing -= 1
                    else:
                        candidates.append((token, prob, True))
                if stays > 0.0:
                    passing += found.following_count
                    candidates += [
                        (token, prob * stays, False) for token, prob in found.following or []
                    ]
            else:
                candidates = [(token, prob, False) for token, prob in found.candidates or []]

            candidates = sorted(candidates, key=lambda c: c[1], reverse=True)[:max_options]

            limit = min(max_branch_tokens, room)
            paths = []
            for token, _, replaces_last in candidates:
                base_ids = input_ids[:, :-1] if replaces_last else input_ids
                path = SS_OnlyPath(base_ids.size(dim=-1), limit, branch_token, decode)
                path.span = [token]
                paths.append(path)

                # Leaves room to finish an incomplete character
                extra_tokens = min(limit - 1 + SS_OnlyPath.TAIL, room - 1)
                if token in stop_tokens:
                    path.end = "stop"
                elif extra_tokens < 1 or (limit == 1 and not decode([token]).endswith("\ufffd")):
                    path.end = "limit"
                else:
                    extended = torch.cat(
                        (base_ids, torch.tensor([[token]], dtype=input_ids.dtype)), dim=-1
                    )
                    sampler = ExllamaV3SamplerBuilder.from_params(
                        params, self.tokenizer, self.max_seq_len
                    ).build_explorer(greedy, path)
                    tasks.append(
                        asyncio.create_task(
                            self._follow_path(
                                jobs,
                                extended,
                                sampler,
                                path,
                                extra_tokens,
                                stop_conditions,
                                disconnect_handler,
                            )
                        )
                    )

            await asyncio.gather(*tasks)

            for (token, prob, replaces_last), path in zip(candidates, paths, strict=True):
                text = span_text(path.span, replaces_last)
                options.append(
                    {
                        "text": text,
                        "first": span_text([token], replaces_last).removesuffix("\ufffd"),
                        "token_ids": path.span,
                        "healed": replaces_last,
                        "prob": prob,
                        "end": path.end or "limit",
                    }
                )
                generated_tokens += len(path.span) - 1
                job_status.append_text(text + "\n")
            job_status.generated(generated_tokens)
            job_status.finish_reason = "abort" if job_status.cancel_requested else "stop"

        except CancelledError:
            for task in tasks:
                task.cancel()
            await jobs.cancel()
            raise

        except Exception as ex:
            for task in tasks:
                task.cancel()
            await self._recover_from_generation_error(ex, jobs)
            raise

        finally:
            status_display.remove_job(request_id)
            self.active_job_ids.pop(request_id, None)

        elapsed = time.time() - started_at
        logger.info(
            f"{label}: {len(options)} options, {generated_tokens} tokens in {elapsed:.2f} s"
        )

        return {
            "options": options,
            "candidates": passing,
            "truncated": truncated,
            "prompt_tokens": context_len,
            "cached_tokens": cached_tokens,
            "generated_tokens": generated_tokens,
            "time": elapsed,
        }

    async def _follow_path(
        self, jobs, input_ids, sampler, path, max_new_tokens, stop_conditions, disconnect_handler
    ):
        result = await self._explore_job(
            jobs, input_ids, sampler, max_new_tokens, stop_conditions, disconnect_handler
        )
        if path.end is None and result is not None:
            path.end = "stop" if result.get("eos_reason") == "stop_token" else "limit"

    def set_generation_phase(self, request_id: str, reasoning: bool) -> bool:
        """
        Tell an active job that the response entered (True) or left (False) a
        reasoning block, swapping in that phase's sampler, banned strings and
        grammar filters. The swap applies from the next token the generator
        samples; tokens it sampled ahead of the caller keep the old settings.
        With speculative decoding that can be several tokens, which a sampler
        tolerates and a grammar does not: it would start mid-answer. So where
        the end-of-reasoning tag is a single token, the filters for the first
        content block are armed by the engine on that token instead, and only
        the cases it can't cover are switched from here.

        Returns False if the swap has to wait (a forced-output injection is
        still draining) and should be retried on the next chunk.
        """

        phases = self.job_phases.get(request_id)
        if phases is None or phases.reasoning == reasoning:
            return True

        job = phases.job
        if phases.content_filters:
            # A forced-output injection (reasoning budget) switches a job's
            # filters off, trigger included, so they have to be set again
            suspended = getattr(getattr(job, "job", None), "filters_suspended", False)
            if phases.gated and not suspended:
                # They're watching the headers, through any number of messages
                pass
            elif phases.engine_trigger and not reasoning and not suspended:
                # The engine armed them itself when it sampled the end tag
                phases.engine_trigger = False
            else:
                # Set from here they apply at once; the tag they were to wait
                # for has passed
                for content_filter in phases.content_filters:
                    content_filter.trigger_token = None
                phases.engine_trigger = False
                phases.gated = False
                try:
                    job.set_filters([] if reasoning else phases.content_filters)
                except ValueError:
                    return False

        if phases.reasoning_sampler is not phases.content_sampler:
            job.set_sampler(phases.reasoning_sampler if reasoning else phases.content_sampler)

        if phases.reasoning_banned != phases.content_banned:
            try:
                job.set_banned_strings(
                    phases.reasoning_banned if reasoning else phases.content_banned
                )
            except AssertionError as ex:
                # Recurrent models limit the length of a banned string
                logger.warning(f"Could not switch banned strings: {ex}")

        phases.reasoning = reasoning
        return True

    def constrain_generation_output(self, request_id: str, text: str) -> bool:
        """
        Force `text` into the output stream of an active generation job: the
        next sampled tokens are constrained to the given string, then sampling
        resumes. Used to end the reasoning phase when a reasoning budget is
        exhausted. Returns False if the job is not running.
        """

        job = self.active_job_ids.get(request_id)
        if job is None:
            return False

        # Encode here rather than passing the string through: tokenizers with
        # a BOS post-processor (Llama-3 style) prepend BOS regardless of
        # add_bos, which would corrupt the injection
        ids = self.tokenizer.encode(text, encode_special_tokens=True, add_bos=False)
        if (
            ids.shape[-1] > 0
            and self.bos_token_id is not None
            and ids[0, 0].item() == self.bos_token_id
        ):
            ids = ids[:, 1:]
        if ids.shape[-1] == 0:
            return False

        job.constrain_output_now(ids)
        return True

    def handle_logprobs(self, result: dict, generation: dict):
        """
        Translate EXL3 logprobs to OAI format

        # TODO: Maybe handle token bytes
        """

        # Get ids and probs: [1, num]
        token_probs = result.get("token_probs")
        token_ids = result.get("token_ids")
        if token_ids is None or token_ids.numel() == 0 or token_probs is None:
            return
        token_logprobs = token_probs.log()

        # Optionally get top-k tokens and probs: [1, num, K]
        top_tokens = result.get("top_k_tokens")
        top_probs = result.get("top_k_probs")
        if top_tokens is not None and top_probs is not None:
            top_logprobs = top_probs.log()
        else:
            top_logprobs = None

        # Iterate over sequence
        vocab = self.tokenizer.get_id_to_piece_list(True)
        content = []
        for i in range(token_ids.shape[-1]):
            # Prob for sampled token
            _token_id = token_ids[0, i].item()
            _token_str = vocab[_token_id]
            _logprob = token_logprobs[0, i].item()
            c = ChatCompletionLogprob(token=_token_str, token_id=_token_id, logprob=_logprob)

            # Top-K choices for token position
            if top_logprobs is not None:
                _top_tokens = top_tokens[0, i].tolist()
                _top_logprobs = top_logprobs[0, i].tolist()
                c.top_logprobs = [
                    ChatCompletionLogprobLeaf(
                        token=vocab[t], token_id=t, logprob=-1000.0 if p == float("-inf") else p
                    )
                    for t, p in zip_longest(_top_tokens, _top_logprobs)
                ]

            content.append(c)

        generation["logprobs_content"] = content

    def handle_finish_chunk(
        self, result: dict, request_id: str, full_text: str, label: Optional[str] = None
    ):
        eos_reason = result.get("eos_reason")
        label = label or f"request {request_id}"

        stop_str = None
        if eos_reason == "max_new_tokens":
            finish_reason = "length"
        elif eos_reason == "cancelled":
            # vLLM's finish_reason for a request ended before it finished
            finish_reason = "abort"
        elif eos_reason == "loop_detected":
            # vLLM's finish_reason for its repetition detector
            finish_reason = "repetition"
            logger.warning(f"{label}: generation stopped because a token loop was detected")
        else:
            finish_reason = "stop"
            # Grab stop string if stop was the reason
            if eos_reason == "stop_token":
                stop_str = result.get("eos_triggering_token_str")
            elif eos_reason == "stop_string":
                stop_str = result.get("eos_triggering_string")

        # Prompt
        prompt_tokens = result.get("prompt_tokens")
        cached_tokens = int(result.get("cached_tokens") or 0)
        prompt_time = round(result.get("time_prefill"), 2)
        prompt_ts = (
            "Indeterminate"
            if prompt_time == 0
            else round((prompt_tokens - cached_tokens) / prompt_time, 2)
        )

        # Generated
        gen_tokens = result.get("new_tokens")
        gen_time = result.get("time_generate")
        gen_ts = "Indeterminate" if gen_time == 0 else round(gen_tokens / gen_time, 2)

        # Queue + Total
        queue_time = result.get("time_enqueued")
        total_time = round(queue_time + prompt_time + gen_time, 2)

        # Drafting
        accepted_draft_tokens = result.get("accepted_draft_tokens")
        rejected_draft_tokens = result.get("rejected_draft_tokens")

        finish_chunk = {
            "request_id": request_id,
            "prompt_tokens": prompt_tokens,
            "prompt_time": round(prompt_time, 2),
            "prompt_tokens_per_sec": prompt_ts,
            "gen_tokens": gen_tokens,
            "gen_time": round(gen_time, 2),
            "gen_tokens_per_sec": gen_ts,
            "total_time": total_time,
            "queue_time": round(queue_time, 2),
            "cached_tokens": cached_tokens,
            "finish_reason": finish_reason,
            "eos_reason": eos_reason,
            "stop_str": stop_str,
            "full_text": full_text,
        }

        # TODO: Add extended draft stats in backend
        if accepted_draft_tokens is not None:
            finish_chunk.update(
                {
                    "draft_accept": accepted_draft_tokens,
                    "draft_reject": rejected_draft_tokens,
                }
            )

        return finish_chunk

    @staticmethod
    def _can_heal(input_ids: torch.Tensor, stop_conditions) -> bool:
        """
        Whether a prompt's last token can be healed. A stop token can't be: it's the one
        token that starts with itself, so healing would sample it again and end the
        generation before it started.
        """

        return input_ids[0, -1].item() not in stop_conditions

    @staticmethod
    def _job_times(job) -> dict:
        """Time so far in each phase of a job the engine won't report on, as it was cancelled."""

        inner = getattr(job, "job", None)
        enqueued = getattr(inner, "time_enqueue", None)
        first_prefill = getattr(inner, "time_first_prefill", None)
        first_token = getattr(inner, "time_first_token", None)

        def phase(start, end):
            return end - start if start is not None and end is not None else 0.0

        # The totals carry the time before a requeue, if there was one
        return {
            "time_enqueued": getattr(inner, "time_enqueued", 0.0) + phase(enqueued, first_prefill),
            "time_prefill": getattr(inner, "time_prefill", 0.0) + phase(first_prefill, first_token),
            "time_generate": getattr(inner, "time_generate", 0.0) + phase(first_token, time.time()),
        }

    @staticmethod
    def _job_cached_tokens(job) -> int:
        """Prompt tokens an enqueued job reused from the cache (whole pages plus a partial page)."""

        inner = getattr(job, "job", None)
        pages = getattr(inner, "cached_pages", 0) or 0
        tokens = getattr(inner, "cached_tokens", 0) or 0
        sequences = max(len(getattr(inner, "sequences", []) or []), 1)
        return (pages * PAGE_SIZE + tokens) // sequences

    def _cache_provenance_snapshot(self):
        """Hash sets of complete pages per tier, taken before a job is enqueued.

        Used to attribute the job's cached prefix to VRAM, system memory
        or disk after its first allocation, without changing ExLlamaV3.
        """
        try:
            generator = self.generator.generator
            pagetable = generator.pagetable
            vram = {
                page.phash
                for pages in (pagetable.referenced_pages, pagetable.unreferenced_pages)
                for page in pages.values()
                if page.kv_position == PAGE_SIZE
            }
            ram = set()
            tier = getattr(generator, "cpu_page_cache", None) or getattr(
                pagetable, "cpu_tier", None
            )
            if tier is not None:
                ram = set(tier.entries)
            disk = set()
            disk_cache = getattr(generator, "disk_page_cache", None)
            if disk_cache is not None:
                # `pages` is a public attribute of DiskPageCache; the
                # private `_lock` is deliberately not used, so a future
                # ExLlamaV3 rename cannot break this snapshot. Reading
                # the dict keys without the lock is safe for statistics:
                # a concurrent mutation only skews this best-effort split.
                try:
                    disk = set(disk_cache.pages)
                except Exception:
                    disk = set()
            return {"vram": vram, "ram": ram, "disk": disk}
        except Exception:
            return None

    def _classify_allocated_prefix(self, job, snapshot):
        """Split the job's cached prefix into VRAM / RAM / disk by provenance.

        Walks the allocated pages of the first sequence while they are
        complete and classifies each by which tier's snapshot contained
        its hash. The first allocation defines the logical cached split,
        matching the finish chunk's cached_tokens (carried over requeues
        via rq_cached). Partial-page tokens are attributed to VRAM:
        partial copies come from GPU pages.
        """
        if snapshot is None:
            return None
        inner = getattr(job, "job", None)
        sequences = getattr(inner, "sequences", None) or []
        if not sequences:
            return None
        vram = ram = disk = 0
        for page in getattr(sequences[0], "allocated_pages", None) or []:
            if getattr(page, "kv_position", 0) != PAGE_SIZE:
                break
            if page.phash in snapshot["vram"]:
                vram += PAGE_SIZE
            elif page.phash in snapshot["ram"]:
                ram += PAGE_SIZE
            elif page.phash in snapshot["disk"]:
                disk += PAGE_SIZE
            else:
                # Evicted from every tier between snapshot and allocation
                vram += PAGE_SIZE
        partial = self._job_cached_tokens(job) - (vram + ram + disk)
        if partial > 0:
            vram += partial
        elif partial < 0:
            # Counted complete pages exceed the cached-token count
            # (e.g. a page boundary shifted); trim the VRAM share so
            # the split never exceeds the cached total
            vram = max(0, vram + partial)
        return vram, ram, disk

    def _record_usage_stats(
        self,
        outcome,
        prompt_tokens,
        cached_total,
        output_tokens,
        prompt_time,
        gen_time,
        tier_split=None,
        recomputed_prefill: int = 0,
    ):
        """Persist one finished request, without ever breaking generation."""
        try:
            from common.usage_stats import usage_stats

            if not usage_stats.enabled:
                return
            if tier_split is None:
                tier_split = (int(cached_total or 0), 0, 0)
            vram, ram, disk = tier_split
            usage_stats.record_request(
                getattr(self, "model_dir", None) and self.model_dir.name or "unknown",
                outcome,
                int(prompt_tokens or 0),
                vram,
                ram,
                disk,
                int(output_tokens or 0),
                float(prompt_time or 0.0),
                float(gen_time or 0.0),
                recomputed_prefill=recomputed_prefill,
            )
        except Exception as exc:  # noqa: BLE001 - statistics must never break inference
            logger.debug(f"Usage statistics recording failed: {exc}")

    def _record_usage_stats_from_finish(
        self, finish_chunk, tier_split, recomputed_prefill: int = 0
    ):
        outcome = "aborted" if finish_chunk.get("finish_reason") == "abort" else "completed"
        self._record_usage_stats(
            outcome,
            finish_chunk.get("prompt_tokens"),
            finish_chunk.get("cached_tokens"),
            finish_chunk.get("gen_tokens"),
            finish_chunk.get("prompt_time"),
            finish_chunk.get("gen_time"),
            tier_split,
            recomputed_prefill,
        )

    def _job_pending(self, job) -> bool:
        """
        Whether a job is in the engine's queue. A requeued job keeps its Job object
        (prepare_for_requeue reinitializes it in place) and waits there for room to
        continue. Read on the event loop, the thread the generator iterates on.
        """

        inner = getattr(job, "job", None)
        generator = getattr(self.generator, "generator", None)
        pending = getattr(generator, "pending_jobs", None) or ()
        return any(j is inner for j in pending)

    def _generator_latched(self) -> bool:
        """
        Whether the async generator is unusable. exllamav3 sets AsyncGenerator.error when
        an exception escapes Generator.iterate(), which kills the iteration task for every
        job. Errors it contains per job (reap_failed_job) never set it. A wrapper without
        the attribute can't be inspected, so it is treated as latched to keep the historical
        always-recreate behaviour.
        """

        return (
            self.generator is None
            or not hasattr(self.generator, "error")
            or self.generator.error is not None
        )

    async def _recover_from_generation_error(self, ex: Exception, job):
        """
        Handle an exception raised while consuming a job. Recreating the generator cancels
        every other in-flight request (wait_for_jobs), whose clients then get partial or
        empty completions with HTTP 200, so that only happens when the generator actually
        latched. A contained error leaves the generator healthy; the failed job is cancelled
        in case the error came from this consumer rather than the engine, so it doesn't keep
        generating into a queue nobody drains (cancel is a no-op for a job the engine reaped).
        """

        if self._generator_latched():
            # Every request in flight at the latch gets the same error and
            # lands here; one recreation serves them all
            pending = getattr(self, "recreate_task", None)
            if pending is not None and not pending.done():
                logger.debug("Generator latched; a recreation is already in progress.")
            else:
                logger.error(
                    "FATAL ERROR with generation. "
                    "Attempting to recreate the generator. "
                    "If this fails, please restart the server.\n"
                )
                self.recreate_task = asyncio.ensure_future(self.create_generator())

            await HealthManager.add_unhealthy_event(ex)
        else:
            logger.warning(
                "Generation failed; error was contained to this request and the "
                "generator is still healthy."
            )
            if not job.cancelled:
                await job.cancel()

    async def generate_gen(
        self,
        request_id: str,
        prompt: str,
        params: BaseSamplerRequest,
        disconnect_handler: DisconnectHandler = None,
        mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
        reasoning_phase: Optional[bool] = None,
        channel_parser=None,
        label: Optional[str] = None,
        return_logits: bool = False,
    ):
        """
        Create generator function for prompt completion.

        for kwargs, check common/sampling.py
        """
        chunk_tokens: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
        label = label or f"request {request_id}"

        logger.debug(f"Starting generation, ID: {request_id}")

        # Build the sampler stack. Greedy if temperature is 0
        sampler_builder = ExllamaV3SamplerBuilder.from_params(
            params, self.tokenizer, self.max_seq_len
        )
        sampler = sampler_builder.build(params.temperature == 0)
        settings = list(sampler_builder.settings)

        # A second stack for the reasoning block, if the request or the
        # sampling config overrides anything there
        reasoning_params = params.reasoning_params() if reasoning_phase is not None else None
        reasoning_sampler = sampler
        if reasoning_params is not None:
            reasoning_sampler = ExllamaV3SamplerBuilder.from_params(
                reasoning_params, self.tokenizer, self.max_seq_len
            ).build(reasoning_params.temperature == 0)

        # Dynamically scale penalty range to output tokens
        # Only do this if freq/pres pen is enabled
        # and the repetition range is -1
        # TODO: This currently does not work in exl3
        # auto_scale_penalty_range = (
        #     gen_settings.token_frequency_penalty != 0
        #     or gen_settings.token_presence_penalty != 0
        # ) and gen_settings.token_repetition_range == -1

        prompts = [prompt]
        stop_conditions = list(params.stop)
        add_bos_token = unwrap(params.add_bos_token, self.hf_model.add_bos_token())
        add_bos_token = add_bos_token and self.bos_token_id is not None
        grammar_handler = ExLlamaV3Grammar()

        # Get multimodal embeddings if present
        mm_embeddings_content = mm_embeddings.content if mm_embeddings else []

        # Fetch EOS tokens from generation_config if they exist
        eos_tokens = self.hf_model.eos_tokens() or [self.tokenizer.eos_token_id]

        stop_conditions += eos_tokens

        # Include stop conditions deduced by backend tokenizer
        stop_conditions += self.config.eos_token_id_list
        stop_conditions = list(set(stop_conditions))

        input_ids = [
            await self.encode_prompt_async(
                p,
                add_bos=add_bos_token,
                encode_special_tokens=True,
                embeddings=mm_embeddings_content,
            )
            for p in prompts
        ]

        # The first index will always be the positive prompt
        context_len = input_ids[0].size(dim=-1)

        # Unless specified in the request, automatically set max_tokens to fill up
        # the context
        max_tokens = unwrap(params.max_tokens, 0)
        if max_tokens <= 0:
            max_tokens = self.max_seq_len - context_len - 1

        # Validate the prompt before the generator's page-allocation assertion; the
        # engine caps the response at the room left in the cache
        max_rq_tokens = self.job_max_rq_tokens(max_tokens)
        validate_context_requirements(
            context_len,
            self.max_seq_len,
            self.cache.max_num_tokens,
            self.generator.generator.max_draft_tokens,
        )

        # Log prompt to console. Add the BOS token if specified
        log_prompt(
            f"{self.tokenizer.bos_token if add_bos_token else ''}{prompt}",
            label,
        )

        # Grammar filters constrain the content only. With a caller tracking
        # reasoning they come into force when the content begins: armed by the
        # engine on the end-of-reasoning token if the tag is one token, else
        # swapped in by set_generation_phase. Otherwise from the first token
        # Formats made of headed messages have no such tag, and the filters
        # open on the header of the first content message instead
        trigger_token_id = None
        constrained = params.json_schema or params.regex_pattern or params.grammar_string
        if constrained and channel_parser:
            grammar_handler.gate = MessageGate(
                message_token=self.tokenizer.single_id(channel_parser.CONTENT_OPENER),
                boundary_tokens=frozenset(
                    self.tokenizer.single_id(token) for token in channel_parser.structural_tokens
                ),
                opens_content=channel_parser.opens_content,
            )
        elif constrained and reasoning_phase and getattr(self, "reasoning", False):
            if self.reasoning_end_token:
                trigger_token_id = self.tokenizer.single_id(self.reasoning_end_token)

        if params.json_schema:
            # After a reasoning block the model expects to start on a new line
            grammar_handler.add_json_schema_filter(
                params.json_schema,
                self.tokenizer,
                trigger_token_id=trigger_token_id,
                allow_leading_whitespace=bool(reasoning_phase and not grammar_handler.gate),
            )

        if params.regex_pattern:
            grammar_handler.add_regex_filter(
                params.regex_pattern, self.tokenizer, trigger_token_id=trigger_token_id
            )

        if params.grammar_string:
            grammar_handler.add_grammar_filter(
                params.grammar_string, self.tokenizer, trigger_token_id=trigger_token_id
            )

        content_banned = list(params.banned_strings or [])
        reasoning_banned = content_banned
        if reasoning_params is not None:
            reasoning_banned = list(reasoning_params.banned_strings or [])

        phases = None
        if reasoning_phase is not None:
            phases = JobPhases(
                job=None,
                content_sampler=sampler,
                reasoning_sampler=reasoning_sampler,
                content_banned=content_banned,
                reasoning_banned=reasoning_banned,
                content_filters=list(grammar_handler.filters),
                reasoning=reasoning_phase,
                engine_trigger=trigger_token_id is not None,
                gated=grammar_handler.gate is not None,
            )
            if not phases.differ():
                phases = None

        # A stop or banned string spanning the end-of-reasoning tag delays or
        # hides the tag from the caller that switches the settings on it
        if phases is not None and getattr(self, "reasoning", False):
            conflicts = reasoning_tag_conflicts(
                self.reasoning_end_token,
                [*(params.stop or []), *content_banned, *reasoning_banned],
            )
            if conflicts:
                shown = ", ".join(repr(s) for s in dict.fromkeys(conflicts))
                logger.warning(
                    f"{label}: a stop string or banned string contains the end-of-reasoning "
                    f"tag {self.reasoning_end_token!r} ({shown}). The switch from reasoning "
                    "settings to content settings, including any grammar, relies on seeing "
                    "that tag and may come late or not at all."
                )

        # Generation controls, listed after the sampler settings
        if params.max_tokens:
            settings.append(("max_tokens", max_tokens))
        else:
            settings.append(("max_tokens", (max_tokens, "auto")))
        if params.min_tokens:
            settings.append(("min_tokens", params.min_tokens))
        # Templates add their own stop strings; only report the client's
        if params.stop and params.param_source("stop") != "default":
            settings.append(("stop", f"{len(params.stop)} sequences"))
        if params.banned_strings:
            settings.append(("banned_strings", f"{len(params.banned_strings)} strings"))
        if params.json_schema:
            settings.append(("json_schema", True))
        if params.regex_pattern:
            settings.append(("regex_pattern", True))
        if params.grammar_string:
            settings.append(("grammar_string", True))
        if params.token_healing:
            settings.append(("token_healing", True))
        if params.logprobs or params.top_logprobs:
            settings.append(("logprobs", max(params.logprobs or 0, params.top_logprobs or 0)))
        if params.param_source("loop_detect") != "default":
            settings.append(("loop_detect", params.loop_detect))
        if params.loop_detect_error and params.loop_detect:
            settings.append(("loop_detect_error", True))

        settings_text = format_settings(settings, params)
        if reasoning_params is not None:
            reasoning_text = _describe_reasoning_settings(reasoning_params)
            settings_text += f" · while reasoning: {reasoning_text}"
        log_request_start(label, context_len, settings_text)

        in_reasoning = phases is not None and phases.reasoning

        generation = {}
        job = None
        stats_error = None
        # Provenance snapshot for the persistent usage statistics' exact
        # cache-tier split; only taken when statistics recording is enabled
        stats_provenance = None
        stats_first_split = None
        stats_recomputed = 0
        try:
            from common.usage_stats import usage_stats as _usage_stats

            if _usage_stats.enabled:
                stats_provenance = self._cache_provenance_snapshot()
        except Exception:  # noqa: BLE001 - statistics must never break inference
            stats_provenance = None
        try:
            job = AsyncJob(
                self.generator,
                sampler=reasoning_sampler if in_reasoning else sampler,
                input_ids=input_ids,
                max_new_tokens=max_tokens,
                min_new_tokens=unwrap(params.min_tokens, 0),
                token_healing=(
                    unwrap(params.token_healing, False)
                    and self._can_heal(input_ids[0], stop_conditions)
                ),
                decode_special_tokens=True,
                stop_conditions=stop_conditions,
                banned_strings=reasoning_banned if in_reasoning else content_banned,
                embeddings=mm_embeddings_content,
                return_top_tokens=params.top_logprobs,
                return_probs=bool(params.logprobs) or bool(params.top_logprobs),
                return_logits=return_logits,
                max_rq_tokens=max_rq_tokens,
                stop_on_loop=bool(params.loop_detect),
                cache_salt=getattr(params, "cache_salt", None),
                filters=(
                    []
                    if in_reasoning and not (phases.engine_trigger or phases.gated)
                    else grammar_handler.filters
                ),
            )
        except AssertionError as ex:
            # The engine's own page check; the preflight above mirrors it, but a request
            # it misses must still reach the client as a context-length error and not
            # as a generic failure
            if "cannot be enqueued" not in str(ex):
                raise
            raise ContextLengthExceededError(
                f"{ex}. The request exceeds the available context size "
                "(this model's maximum context length)."
            ) from ex
        self.active_job_ids[request_id] = job
        if phases is not None:
            phases.job = job
            self.job_phases[request_id] = phases
        await disconnect_handler.add_cleanup_task(id(job), job.cancel, ())
        job_status = status_display.add_job(request_id, label, context_len)
        job_status.is_waiting = lambda: self._job_pending(job)
        job_status.set_prompt(prompt)

        async def cancel_from_status():
            # Cancelling wakes the consumer below even while the job waits in
            # the engine's queue; the loop then ends without an EOS result
            job_status.cancel_requested = True
            await job.cancel()

        job_status.cancel = cancel_from_status

        generated_tokens = 0
        full_response = ""
        metrics_result = {}
        # Only the OAI request types carry these flags; Kobold requests don't
        return_progress = bool(getattr(params, "return_progress", False))
        stop_after_output = bool(getattr(params, "stop_after_output", False))
        stopped_at_output = False
        prefill_start_time: float | None = None
        prefill_cached_tokens = 0
        stats_busy_started = False

        # Get the generation status once it's ready
        try:
            async for result in job:
                await disconnect_handler.poll()

                stage = result.get("stage")
                if stage == "started":
                    if not stats_busy_started:
                        # The job is scheduled and begins prefill: machine
                        # busy time starts here, not during queue waiting
                        stats_busy_started = True
                        try:
                            from common.usage_stats import usage_stats as _usage_stats

                            _usage_stats.begin_request()
                        except Exception:  # noqa: BLE001 - statistics must never break inference
                            pass
                    # The started event carries no counts; the job knows how
                    # much of its prompt was found in the cache at allocation
                    prefill_cached_tokens = self._job_cached_tokens(job)
                    if stats_provenance is not None:
                        if stats_first_split is None:
                            # First allocation defines the logical cached
                            # split recorded at request end
                            stats_first_split = self._classify_allocated_prefix(
                                job, stats_provenance
                            )
                        else:
                            # Requeue round: the uncached part of this
                            # round's prompt was recomputed prefill
                            inner = getattr(job, "job", None)
                            sequences = getattr(inner, "sequences", None) or []
                            if sequences:
                                stats_recomputed += max(
                                    0, len(sequences[0].input_ids) - prefill_cached_tokens
                                )
                    job_status.started(prefill_cached_tokens)
                    prefill_start_time = time.time()
                elif stage == "prefill":
                    job_status.prefill(
                        result.get("curr_progress", 0), result.get("max_progress", 0)
                    )
                    if return_progress and prefill_start_time is not None:
                        # Time since the engine began prefill for this job. The
                        # started event and the first prefill event often arrive
                        # in the same batch, so the event stamp lags by a chunk
                        started_at = getattr(job.job, "time_first_prefill", None)
                        yield {
                            "_prefill_progress": {
                                "total": result.get("max_progress", 0),
                                "cache": prefill_cached_tokens,
                                "processed": result.get("curr_progress", 0),
                                "time_ms": int(
                                    (time.time() - (started_at or prefill_start_time)) * 1000
                                ),
                            }
                        }

                # The generator can produce several results per iteration
                # (speculative decoding), while this consumer may only get one
                # scheduling slot per iteration whenever an await above or
                # downstream actually suspends. Merge everything already
                # queued so streaming keeps pace with generation instead of
                # backing up until the generator goes idle.
                if result.get("stage") == "streaming" and not result.get("eos"):
                    span = [result]
                    while not job.queue.empty():
                        nxt = job.queue.get_nowait()
                        if isinstance(nxt, Exception):
                            raise nxt
                        if not isinstance(nxt, dict):
                            # Cancellation sentinel. A cancel from the status page
                            # still sends what was generated; the loop ends next
                            if job_status.cancel_requested:
                                break
                            raise CancelledError("Job cancelled while draining results")
                        if nxt.get("stage") != "streaming":
                            continue
                        span.append(nxt)
                        if nxt.get("eos"):
                            break
                    if len(span) > 1:
                        result = _merge_stream_results(span)

                chunk = unwrap(result.get("text"), "")
                if chunk:
                    chunk_tokens = result.get("token_ids")
                    if chunk_tokens is None:
                        chunk_tokens = self.tokenizer.encode(chunk)
                    full_response += chunk
                    job_status.append_text(chunk)

                    # Extract token IDs as a plain list for downstream consumers
                    if isinstance(chunk_tokens, torch.Tensor):
                        token_id_list = chunk_tokens.flatten().tolist()
                        generated_tokens += len(token_id_list)
                    elif isinstance(chunk_tokens, tuple):
                        first = chunk_tokens[0]
                        if isinstance(first, torch.Tensor):
                            token_id_list = first.flatten().tolist()
                        else:
                            token_id_list = list(first)
                        generated_tokens += len(token_id_list)
                    else:
                        token_id_list = list(chunk_tokens)
                        generated_tokens += len(token_id_list)

                    # Increase penalty range to generated token amount
                    # TODO:
                    # if auto_scale_penalty_range:
                    #     gen_settings.token_repetition_range = generated_tokens

                    generation = {
                        "request_id": request_id,
                        "text": chunk,
                        "token_ids": token_id_list,
                        "prompt_tokens": context_len,
                        "generated_tokens": generated_tokens,
                        "offset": len(full_response),
                    }

                    # Raw logits for the generated positions, when requested
                    if result.get("logits") is not None:
                        generation["logits"] = result["logits"]

                    if params.logprobs > 0:
                        self.handle_logprobs(result, generation)

                    job_status.generated(generated_tokens)
                    yield generation

                if result.get("eos"):
                    logger.debug("EOS result received from generator")
                    finish_chunk = self.handle_finish_chunk(
                        result, request_id, full_response, label
                    )
                    await disconnect_handler.finish(id(job))

                    # Save the final result for metrics logging
                    metrics_result = finish_chunk
                    job_status.finish_reason = finish_chunk["finish_reason"]

                    if finish_chunk["finish_reason"] == "repetition" and params.loop_detect_error:
                        raise LoopDetectedError(
                            "Generation failed: the model started repeating itself and "
                            f"loop detection stopped it after {finish_chunk['gen_tokens']} "
                            "tokens"
                        )

                    yield finish_chunk
                    break

                if chunk and stop_after_output:
                    # Text is out and the job has no EOS of its own to reach;
                    # the loop ends and the response finishes below
                    stopped_at_output = True
                    await job.cancel()
            else:
                # The job ended without an EOS result. Cancelled from the status
                # page or stopped at its first output: finish the response with
                # what was generated. Otherwise the request itself was cancelled
                # and nothing is sent
                if job_status.cancel_requested or stopped_at_output:
                    if job_status.cancel_requested:
                        logger.warning(f"{label}: cancelled from the status page")
                    finish_chunk = self.handle_finish_chunk(
                        {
                            "eos_reason": (
                                "cancelled" if job_status.cancel_requested else "max_new_tokens"
                            ),
                            "prompt_tokens": context_len,
                            "cached_tokens": prefill_cached_tokens,
                            "new_tokens": generated_tokens,
                            **self._job_times(job),
                        },
                        request_id,
                        full_response,
                        label,
                    )
                    await disconnect_handler.finish(id(job))
                    metrics_result = finish_chunk
                    job_status.finish_reason = finish_chunk["finish_reason"]
                    yield finish_chunk

        except CancelledError:
            stats_error = "aborted"
            if job is not None and not job.cancelled:
                await job.cancel()

        except LoopDetectedError:
            # The job ended normally in the engine; only the response fails
            raise

        except Exception as ex:
            stats_error = "failed"
            await self._recover_from_generation_error(ex, job)

            if isinstance(ex, AssertionError) and "cannot be enqueued" in str(ex):
                raise ContextLengthExceededError(
                    f"{str(ex)}. The request exceeds the available context size."
                ) from ex

            raise ex
        finally:
            if stats_busy_started:
                try:
                    from common.usage_stats import usage_stats as _usage_stats

                    _usage_stats.end_request()
                except Exception:  # noqa: BLE001 - statistics must never break inference
                    pass
            status_display.remove_job(request_id)
            self.job_phases.pop(request_id, None)

            # Log generation options to console
            # Some options are too large, so log the args instead
            log_generation_params(
                label,
                request_id=request_id,
                bos_token_id=self.bos_token_id,
                eos_token_id=eos_tokens,
                prompt=prompt,
                **params.model_dump(exclude={"prompt"}),
                # auto_scale_penalty_range=auto_scale_penalty_range,  # TODO
            )

            # Log the metrics if present
            if metrics_result:
                log_metrics(
                    label,
                    metrics_result,
                    context_len,
                    self.max_seq_len,
                )
                MetricsManager.record_finish(metrics_result)
                self._record_usage_stats_from_finish(
                    metrics_result, stats_first_split, stats_recomputed
                )
            elif stats_error is not None and job is not None:
                # The request died before a finish chunk: keep the work that
                # was actually done (cached prefill and generated tokens)
                times = self._job_times(job)
                self._record_usage_stats(
                    stats_error,
                    context_len,
                    prefill_cached_tokens,
                    generated_tokens,
                    times.get("time_prefill", 0.0),
                    times.get("time_generate", 0.0),
                    stats_first_split,
                    stats_recomputed,
                )
