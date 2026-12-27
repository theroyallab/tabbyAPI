import pathlib
from typing import List

from common import model
from endpoints.core.types.lora import LlamaLoraAdapter, LoraCard, LoraList

# How deep below `lora_dir` to look for PEFT adapter folders.
MAX_LORA_SEARCH_DEPTH = 4


def _discover_lora_names(lora_path: pathlib.Path) -> List[str]:
    """
    Find PEFT adapter directories (containing adapter_config.json) under
    lora_path, returning deterministic POSIX paths relative to lora_path.
    """

    if not lora_path.is_dir():
        return []

    root = lora_path.resolve()
    found: List[str] = []
    seen = {root}

    def scan(directory: pathlib.Path, depth: int):
        try:
            entries = sorted(directory.iterdir(), key=lambda p: p.name)
        except OSError:
            return

        for child in entries:
            if child.name.startswith(".") or not child.is_dir():
                continue

            if (child / "adapter_config.json").is_file():
                found.append(child.relative_to(root).as_posix())
                continue

            if depth < MAX_LORA_SEARCH_DEPTH:
                real = child.resolve()
                if real not in seen:
                    seen.add(real)
                    scan(child, depth + 1)

    scan(root, 1)
    return sorted(found)


def get_lora_list(lora_path: pathlib.Path) -> LoraList:
    """Get the list of PEFT Lora cards from the provided path."""

    return LoraList(data=[LoraCard(id=name) for name in _discover_lora_names(lora_path)])


def get_active_loras() -> LoraList:
    if model.container:
        get_loras = getattr(model.container, "get_loras", None)
        loaded = get_loras() if callable(get_loras) else []
        active_loras = [LoraCard(id=lora.name, scaling=lora.scaling) for lora in loaded]
    else:
        active_loras = []

    return LoraList(data=active_loras)


def get_llama_lora_adapters(
    lora_path: pathlib.Path, include_available: bool = True
) -> List[LlamaLoraAdapter]:
    """
    Build llama-server compatible `/lora-adapters` entries with deterministic
    integer IDs. Active adapters report their requested scale; available
    inactive adapters report 0.0 (only included when include_available is True).
    """

    active_list = get_active_loras().data
    active_scales = {card.id: float(card.scaling or 0.0) for card in active_list}

    if include_available:
        names = _discover_lora_names(lora_path)
        known = set(names)
        for card in active_list:
            if card.id not in known:
                names.append(card.id)
                known.add(card.id)
    else:
        names = [card.id for card in active_list]

    return [
        LlamaLoraAdapter(id=index, path=name, scale=active_scales.get(name, 0.0))
        for index, name in enumerate(names)
    ]
