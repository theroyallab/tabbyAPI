import aiofiles
import json
import pathlib
from common.logger import xlogger
from pydantic import BaseModel
from typing import ClassVar, Dict, List, Optional, Set, Union


class GenerationConfig(BaseModel):
    """
    An abridged version of HuggingFace's GenerationConfig.
    Will be expanded as needed.
    """

    eos_token_id: Optional[Union[int, List[int]]] = None

    # The sampling parameters a model ships with (use_generation_config load option)
    do_sample: Optional[bool] = None
    temperature: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    min_p: Optional[float] = None
    repetition_penalty: Optional[float] = None

    SAMPLER_FIELDS: ClassVar[tuple] = (
        "temperature",
        "top_k",
        "top_p",
        "min_p",
        "repetition_penalty",
    )

    @classmethod
    async def from_directory(cls, model_directory: pathlib.Path):
        """Create an instance from a generation config file."""

        generation_config_path = model_directory / "generation_config.json"
        async with aiofiles.open(
            generation_config_path, "r", encoding="utf8"
        ) as generation_config_json:
            contents = await generation_config_json.read()
            generation_config_dict = json.loads(contents)
            return cls.model_validate(generation_config_dict)

    def sampler_defaults(self) -> Dict[str, Union[int, float]]:
        """
        The sampling parameters the file sets, keyed by TabbyAPI sampler name.
        `do_sample: false` is greedy decoding in HF, which ignores the shaping
        parameters, so it becomes temperature 0 and only a repetition penalty
        is kept alongside it.
        """

        if self.do_sample is False:
            values = {"temperature": 0.0}
            if self.repetition_penalty is not None:
                values["repetition_penalty"] = self.repetition_penalty
            return values

        return {
            name: getattr(self, name)
            for name in self.SAMPLER_FIELDS
            if getattr(self, name) is not None
        }

    def eos_tokens(self):
        """Wrapper method to fetch EOS tokens."""

        if isinstance(self.eos_token_id, list):
            return self.eos_token_id
        elif isinstance(self.eos_token_id, int):
            return [self.eos_token_id]
        else:
            return []


class TextConfig(BaseModel):
    max_position_embeddings: int = None
    model_max_length: Optional[int] = None
    bos_token_id: Optional[Union[int, List[int]]] = None


class HuggingFaceConfig(BaseModel):
    """
    An abridged version of HuggingFace's model config.
    Will be expanded as needed.
    """

    max_position_embeddings: int = None
    model_max_length: Optional[int] = None
    architectures: Optional[List[str]] = None
    text_config: Optional[TextConfig] = None
    bos_token_id: Optional[Union[int, List[int]]] = None
    eos_token_id: Optional[Union[int, List[int]]] = None
    quantization_config: Optional[Dict] = None

    @classmethod
    async def from_directory(cls, model_directory: pathlib.Path):
        """Create an instance from a generation config file."""

        hf_config_path = model_directory / "config.json"
        async with aiofiles.open(hf_config_path, "r", encoding="utf8") as hf_config_json:
            contents = await hf_config_json.read()
            hf_config_dict = json.loads(contents)
            return cls.model_validate(hf_config_dict)

    def quant_method(self):
        """Wrapper method to fetch quant type"""

        if isinstance(self.quantization_config, Dict):
            return self.quantization_config.get("quant_method")
        else:
            return None

    def sampler_defaults(self) -> Dict[str, Union[int, float]]:
        """
        The sampling parameters the file sets, keyed by TabbyAPI sampler name.
        `do_sample: false` is greedy decoding in HF, which ignores the shaping
        parameters, so it becomes temperature 0 and only a repetition penalty
        is kept alongside it.
        """

        if self.do_sample is False:
            values = {"temperature": 0.0}
            if self.repetition_penalty is not None:
                values["repetition_penalty"] = self.repetition_penalty
            return values

        return {
            name: getattr(self, name)
            for name in self.SAMPLER_FIELDS
            if getattr(self, name) is not None
        }

    def eos_tokens(self):
        """Wrapper method to fetch EOS tokens."""

        if isinstance(self.eos_token_id, list):
            return self.eos_token_id
        elif isinstance(self.eos_token_id, int):
            return [self.eos_token_id]
        else:
            return []

    def get_max_position_embeddings(self, default: int | None = 4096) -> int:
        """
        The model's context length: max_position_embeddings, or failing that
        model_max_length (Inkling 2 names it so), the text model's own in a
        multimodal config before the top level's.
        """

        text_config = self.text_config
        for value in (
            text_config.max_position_embeddings if text_config else None,
            self.max_position_embeddings,
            text_config.model_max_length if text_config else None,
            self.model_max_length,
        ):
            if value is not None:
                return value
        return default


class TokenizerConfig(BaseModel):
    """
    An abridged version of HuggingFace's tokenizer config.
    """

    add_bos_token: Optional[bool] = True
    bos_token: Optional[Union[str, Dict]] = None

    @classmethod
    async def from_directory(cls, model_directory: pathlib.Path):
        """Create an instance from a tokenizer config file."""

        tokenizer_config_path = model_directory / "tokenizer_config.json"
        async with aiofiles.open(
            tokenizer_config_path, "r", encoding="utf8"
        ) as tokenizer_config_json:
            contents = await tokenizer_config_json.read()
            tokenizer_config_dict = json.loads(contents)
            return cls.model_validate(tokenizer_config_dict)


class HFModel:
    """
    Unified container for HuggingFace model configuration files.
    These are abridged for hyper-specific model parameters not covered
    by most backends.

    Includes:
      - config.json
      - generation_config.json
      - tokenizer_config.json
    """

    hf_config: HuggingFaceConfig
    tokenizer_config: Optional[TokenizerConfig] = None
    generation_config: Optional[GenerationConfig] = None

    @classmethod
    async def from_directory(cls, model_directory: pathlib.Path):
        """Create an instance from a model directory"""

        self = cls()

        # A model must have an HF config
        try:
            self.hf_config = await HuggingFaceConfig.from_directory(model_directory)
        except Exception as exc:
            raise ValueError(f"Failed to load config.json from {model_directory}") from exc

        try:
            self.generation_config = await GenerationConfig.from_directory(model_directory)
            xlogger.debug("Found generation config file in model directory")
        except Exception:
            xlogger.warning("Generation config file not found in model directory, skipping.")

        try:
            self.tokenizer_config = await TokenizerConfig.from_directory(model_directory)
            xlogger.debug("Found tokenizer config file in model directory")
        except Exception:
            xlogger.warning("Tokenizer config file not found in model directory, skipping.")

        return self

    def quant_method(self):
        """Wrapper for quantization method"""

        return self.hf_config.quant_method()

    def eos_tokens(self):
        """Combines and returns EOS tokens from various configs"""

        eos_ids: Set[int] = set()

        eos_ids.update(self.hf_config.eos_tokens())

        if self.generation_config:
            eos_ids.update(self.generation_config.eos_tokens())

        # Convert back to a list
        return list(eos_ids)

    def declares_bos_token(self):
        """Whether the config files name a BOS token (or don't exist to say)"""

        if not self.tokenizer_config:
            return True

        text_config = self.hf_config.text_config
        return (
            self.hf_config.bos_token_id is not None
            or (text_config is not None and text_config.bos_token_id is not None)
            or self.tokenizer_config.bos_token is not None
        )

    def add_bos_token(self):
        """Wrapper for tokenizer config"""

        if self.tokenizer_config:
            return self.tokenizer_config.add_bos_token

        # Expected default
        return True
