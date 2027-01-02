"""Contains model card types."""

import difflib
from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator
from time import time
from typing import ClassVar, List, Literal, Optional, Union

from common.config_models import LoggingConfig
from loguru import logger
from common.tabby_config import config
from endpoints.core.types.lora import LoraLoadInfo


class ModelCardParameters(BaseModel):
    """Represents model card parameters."""

    # Safe to do this since it's guaranteed to fetch a max seq len
    # from model_container
    max_seq_len: Optional[int] = None
    cache_size: Optional[int] = None
    cache_mode: Optional[str] = "FP16"
    rope_scale: Optional[float] = 1.0
    rope_alpha: Optional[float] = 1.0
    max_batch_size: Optional[int] = 1
    chunk_size: Optional[int] = 2048
    prompt_template: Optional[str] = None
    prompt_template_content: Optional[str] = None
    use_vision: Optional[bool] = False

    # Draft is another model, so include it in the card params
    draft: Optional["ModelCard"] = None


class ModelCardMeta(BaseModel):
    """
    Model metadata in the shape llama-server attaches to /v1/models entries, which
    local-model clients read to size their context window. Only fields TabbyAPI can
    determine are included.
    """

    n_ctx_train: int = Field(0, description="Context length the model was trained with")
    n_ctx: Optional[int] = Field(None, description="Loaded context length (max_seq_len)")
    n_vocab: int = 0
    n_embd: int = 0
    size: int = Field(0, description="Size of the weight files in bytes (loaded model only)")


class ModelCard(BaseModel):
    """Represents a single model card."""

    id: str = "test"
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time()))
    owned_by: str = "tabbyAPI"
    logging: Optional[LoggingConfig] = None
    parameters: Optional[ModelCardParameters] = None
    meta: Optional[ModelCardMeta] = None
    # The loaded context length under the name vLLM and SGLang give it, which is the
    # one OpenAI-compatible clients that size their context window from /v1/models
    # (OpenCode's discovery, for one) already read. Only the loaded model has it
    max_model_len: Optional[int] = Field(
        None, description="Loaded context length (max_seq_len) of the loaded model"
    )


class ModelList(BaseModel):
    """Represents a list of model cards."""

    object: str = "list"
    data: List[ModelCard] = Field(default_factory=list)


class _WarnOnUnknownFields(BaseModel):
    """
    Load requests ignore keys they don't know, so existing clients keep working,
    but a silently dropped option is hard to notice. Log each unknown key once
    per request, with the closest known option when it looks like a typo.
    """

    @model_validator(mode="before")
    @classmethod
    def _warn_unknown_fields(cls, values):
        if not isinstance(values, dict):
            return values

        known = set(cls.model_fields)
        for name in values:
            if name in known:
                continue
            close = difflib.get_close_matches(name, known, n=1, cutoff=0.75)
            hint = f' Did you mean "{close[0]}"?' if close else ""
            logger.warning(
                f'Ignoring unknown option "{name}" in {cls._request_label} request.{hint}'
            )

        return values


class DraftModelLoadRequest(_WarnOnUnknownFields):
    """Represents a draft model load request."""

    _request_label: ClassVar[str] = "the draft_model block of a model load"

    # Not needed for the mtp and ngram draft modes
    draft_model_name: Optional[str] = None

    # Config arguments
    draft_mode: Optional[Literal["model", "disabled", "mtp", "ngram"]] = None
    draft_cache_mode: Optional[str] = None
    draft_num_tokens: Optional[int] = None
    dynamic_draft: Optional[bool] = None
    draft_confidence: Optional[float] = Field(
        description="Target acceptance probability for dynamic drafting, in (0, 1)",
        default=None,
        examples=[0.4],
        gt=0,
        lt=1,
    )
    ngram_match_min: Optional[int] = None
    hybrid_draft_tokens: Optional[int] = None
    draft_max_rows: Optional[int] = None
    sparse_draft_head: Optional[int] = None
    draft_rope_scale: Optional[float] = None
    draft_rope_alpha: Optional[Union[float, Literal["auto"]]] = Field(
        description='Automatically calculated if set to "auto"',
        default=None,
        examples=[1.0],
    )
    draft_gpu_split: Optional[List[float]] = Field(
        default_factory=list,
        examples=[[24.0, 20.0]],
    )
    draft_cpu_moe_offload_layers: Optional[int] = Field(default=None, ge=0)
    draft_cpu_moe_split_experts: Optional[int] = Field(default=None, ge=0)
    draft_cpu_moe_threads: Optional[int] = Field(default=None, ge=1)


class ModelLoadRequest(_WarnOnUnknownFields):
    """
    Represents a model load request. Options left out fall back to the model
    folder's tabby_config.yml, then the config's use_as_default keys, then the
    backend defaults.
    """

    _request_label: ClassVar[str] = "a model load"

    # Avoids pydantic namespace warning
    model_config = ConfigDict(protected_namespaces=[])

    # Required
    model_name: str
    served_model_name: Optional[str] = Field(
        default=None,
        description="Name to report for the loaded model instead of its folder name",
    )

    @field_validator("served_model_name", mode="before")
    @classmethod
    def _strip_served_model_name(cls, value):
        if isinstance(value, str):
            return value.strip() or None
        return value

    # Config arguments
    backend: Optional[str] = Field(
        description="Backend to use",
        default=None,
    )
    max_seq_len: Optional[int] = Field(
        description="Leave this blank to use the model's base sequence length",
        default=None,
        examples=[4096],
    )
    cache_size: Optional[int] = Field(
        description="Number in tokens, must be multiple of 256",
        default=None,
        examples=[4096],
    )
    cache_mode: Optional[str] = None
    recurrent_state_fp32: Optional[bool] = None
    sparse_kv_sysmem_layers: Optional[int] = Field(
        description=(
            "Sparse attention (QSA, DSA etc.) cache layers to keep in system RAM; 999 for all, "
            "0 to leave it to EXL3_SPARSE_KV_SYSMEM_LAYERS"
        ),
        default=None,
        ge=0,
    )
    tensor_parallel: Optional[bool] = None
    tensor_parallel_backend: Optional[str] = "native"
    gpu_split_auto: Optional[bool] = None
    autosplit_reserve: Optional[List[float]] = None
    gpu_split: Optional[List[float]] = Field(
        default_factory=list,
        examples=[[24.0, 20.0]],
    )
    rope_scale: Optional[float] = Field(
        description="Automatically pulled from the model's config if not present",
        default=None,
        examples=[1.0],
    )
    rope_alpha: Optional[Union[float, Literal["auto"]]] = Field(
        description='Automatically calculated if set to "auto"',
        default=None,
        examples=[1.0],
    )
    chunk_size: Optional[int] = None
    shared_chunk_size: Optional[int] = Field(
        description="Prefill chunk size while other jobs are generating, multiple of 256",
        default=None,
        multiple_of=256,
        gt=0,
    )
    prefill_cooldown: Optional[int] = Field(
        description="Decode iterations between prefill passes while other jobs are generating",
        default=None,
        ge=0,
    )
    output_chunking: Optional[bool] = True
    recurrent_checkpoint_interval: Optional[int] = Field(
        description="Recurrent checkpoint interval during generation, multiple of 256",
        default=None,
        examples=[2048],
        multiple_of=256,
        gt=0,
    )
    recurrent_checkpoint_interval_pp: Optional[int] = Field(
        description="Recurrent checkpoint interval during prompt ingestion, multiple of 256",
        default=None,
        examples=[2048],
        multiple_of=256,
        gt=0,
    )
    max_batch_size: Optional[int] = None
    prompt_template: Optional[str] = None
    vision: Optional[bool] = None
    vision_offload: Optional[bool] = None
    sampling: Optional[dict] = None
    use_generation_config: Optional[bool] = None
    warmup: Optional[bool] = None

    # Memory and offload
    ngram_ram: Optional[bool] = None
    embed_stream_from_disk: Optional[bool] = None
    cpu_moe_offload_layers: Optional[int] = None
    cpu_moe_split_experts: Optional[int] = None
    cpu_moe_threads: Optional[int] = None
    cpu_moe_pinned_arena: Optional[bool] = None
    cpu_moe_numa_nodes: Optional[Union[Literal["all"], List[int]]] = None
    layer_map: Optional[Union[List[int], str]] = None

    # Template variables
    template_vars_default: Optional[dict] = None
    template_vars_force: Optional[dict] = None
    force_enable_thinking: Optional[bool] = None

    # Reasoning and tool call parsing
    reasoning: Optional[bool] = None
    reasoning_start_token: Optional[str] = None
    reasoning_end_token: Optional[str] = None
    start_in_reasoning: Optional[str] = None
    tool_calls_in_reasoning: Optional[bool] = None
    reasoning_budget_tokens: Optional[int] = None
    reasoning_budget_message: Optional[str] = None
    tool_format: Optional[str] = Field(
        default=None,
        description='Format name, "auto", or an empty string to disable tool call parsing',
    )
    harmony: Optional[bool] = None
    muse_glimmer: Optional[bool] = None
    inkling: Optional[bool] = None

    # Non-config arguments
    loras: Optional[List[LoraLoadInfo]] = Field(
        default=None,
        description="LoRA adapters to attach during load, before warmup and generator creation",
    )
    draft_model: Optional[DraftModelLoadRequest] = None
    skip_queue: Optional[bool] = False
    inherit_defaults: Optional[bool] = Field(
        default=True,
        description=(
            "Fill in options the request leaves out from the model folder's "
            "tabby_config.yml and config.yml's use_as_default keys. With false, "
            "the request is the complete set of options and anything it leaves "
            "out gets the backend default"
        ),
    )


class ModelLoadConfigResponse(BaseModel):
    """The load options that apply to a model when a load request leaves them out."""

    # Avoids pydantic namespace warning
    model_config = ConfigDict(protected_namespaces=[])

    model_name: str
    has_tabby_config: bool = Field(description="Whether the model folder has a tabby_config.yml")
    settings: dict = Field(
        description=(
            "Load request fields from the model's tabby_config.yml and the use_as_default "
            "keys of config.yml, with draft options under draft_model"
        )
    )
    sources: dict = Field(
        description='Where each setting comes from: "tabby_config.yml" or "use_as_default"'
    )
    ignored: List[str] = Field(
        default_factory=list,
        description="Keys in tabby_config.yml that a load request can't set; they still apply",
    )
    yaml: str = Field(description="The settings as YAML, annotated with their sources")


class LoadOptionsParseRequest(BaseModel):
    """Load options written as YAML (or JSON), to turn into a load request body."""

    yaml: str = Field(max_length=65536)


class LoadOptionsParseResponse(BaseModel):
    settings: dict


class ModelLoadConfigSaveRequest(BaseModel):
    """Load options to save as a model's tabby_config.yml, as YAML or as a mapping."""

    # Avoids pydantic namespace warning
    model_config = ConfigDict(protected_namespaces=[])

    model_name: str
    yaml: Optional[str] = Field(
        default=None,
        max_length=65536,
        description="The options as YAML (or JSON), in the shape of a load request",
    )
    settings: Optional[dict] = Field(
        default=None, description="The options as a mapping, in the shape of a load request"
    )

    @model_validator(mode="after")
    def _one_source(self):
        if (self.yaml is None) == (self.settings is None):
            raise ValueError("Give the options as either yaml or settings")
        return self


class ModelLoadConfigSaveResponse(BaseModel):
    """What was written to a model's tabby_config.yml."""

    # Avoids pydantic namespace warning
    model_config = ConfigDict(protected_namespaces=[])

    model_name: str
    saved: dict = Field(
        description=(
            "The load options now in the file, with draft options under draft_model. "
            "Options that only repeat a use_as_default value are left out, unless the "
            "file already had them"
        )
    )
    backup: Optional[str] = Field(
        default=None, description="The file the previous tabby_config.yml was copied to"
    )
    removed: bool = Field(
        default=False,
        description="Whether the file was removed, since nothing was left to save in it",
    )


class EmbeddingModelLoadRequest(BaseModel):
    embedding_model_name: str

    # Set default from the config
    embeddings_device: Optional[str] = Field(config.embeddings.embeddings_device)


class ModelLoadResponse(BaseModel):
    """Represents a model load response."""

    # Avoids pydantic namespace warning
    model_config = ConfigDict(protected_namespaces=[])

    model_type: str = "model"
    module: int
    modules: int
    status: str


class ModelDefaultGenerationSettings(BaseModel):
    """Contains default generation settings for model props."""

    n_ctx: int


class ModelPropsModalities(BaseModel):
    """Input modalities of the loaded model."""

    vision: bool = False


class ModelPropsResponse(BaseModel):
    """
    Represents a model props response, in the shape of llama-server's /props so
    clients written for it can discover the context size and modalities.
    """

    total_slots: int = 1
    model_path: str = ""
    chat_template: str = ""
    default_generation_settings: ModelDefaultGenerationSettings
    modalities: ModelPropsModalities = Field(default_factory=ModelPropsModalities)
