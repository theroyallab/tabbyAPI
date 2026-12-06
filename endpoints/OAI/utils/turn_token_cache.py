"""Exact-token turn cache for multi-turn KV & recurrent prefix reuse.

Records the exact generated token IDs (including thinking/reasoning tokens and
verbatim BPE boundaries) of each completed assistant turn keyed by
(prefix_token_hash, normalized_assistant_signature). On subsequent turns,
replays those exact token IDs directly into the model backend instead of
re-tokenizing template-trimmed text, preventing prefix cache invalidation from:
  1. Chat template `| trim` / whitespace normalization around `<think>` tags
  2. Clients omitting `reasoning_content` on follow-up turns
  3. BPE re-tokenization boundary drift
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import json
import os
import struct
import threading
from typing import Any, Optional

import torch

try:
    from common.tabby_config import config
except Exception:
    config = None
from common.logger import xlogger


def _hash_token_ids(ids: list[int] | tuple[int, ...]) -> str:
    h = hashlib.blake2b(digest_size=16)
    if ids:
        h.update(struct.pack(f"<{len(ids)}i", *ids))
    return h.hexdigest()


def _canonical_tool_calls(tool_calls: Any) -> list[dict[str, str]]:
    if not tool_calls:
        return []
    out: list[dict[str, str]] = []
    for tc in tool_calls:
        if hasattr(tc, "model_dump"):
            tc = tc.model_dump()
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        if hasattr(fn, "model_dump"):
            fn = fn.model_dump()
        name = str(fn.get("name") or "")
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args_norm = json.dumps(json.loads(args), sort_keys=True, ensure_ascii=False)
            except Exception:
                args_norm = args.strip()
        elif args is None:
            args_norm = ""
        else:
            args_norm = json.dumps(args, sort_keys=True, ensure_ascii=False)
        out.append({"name": name, "arguments": args_norm})
    return out


def _extract_text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
            elif hasattr(item, "type") and getattr(item, "type", None) == "text":
                parts.append(str(getattr(item, "text", "") or ""))
        return "".join(parts).strip()
    return str(content).strip()


def _assistant_signature(content: Any, tool_calls: Any) -> str:
    payload = {
        "c": _extract_text_content(content),
        "t": _canonical_tool_calls(tool_calls),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


def _reasoning_signature(reasoning: Optional[str]) -> str:
    s = (reasoning or "").strip()
    if not s:
        return ""
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).hexdigest()


@dataclass(frozen=True)
class ExactTurnEntry:
    token_ids: tuple[int, ...]
    reasoning_sig: str


class ExactTokenTurnCache:
    """Thread-safe LRU cache mapping (prefix_hash, assistant_sig) -> ExactTurnEntry."""

    def __init__(self, max_entries: int = 1024):
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, str], ExactTurnEntry] = OrderedDict()
        self._persist_path: Optional[str] = None
        self._loaded_from_disk = False

    def _resolve_persist_path(self) -> Optional[str]:
        disk_dir = getattr(getattr(config, "memory", None), "disk_cache_dir", None)
        if not disk_dir:
            return None
        try:
            d = str(disk_dir)
            if os.path.isdir(d):
                return os.path.join(d, "turn_token_cache.json")
        except Exception:
            pass
        return None

    def _ensure_loaded_locked(self):
        if self._loaded_from_disk:
            return
        self._loaded_from_disk = True
        path = self._resolve_persist_path()
        self._persist_path = path
        if not path or not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                rows = json.load(f)
            if isinstance(rows, list):
                for r in rows[-self.max_entries :]:
                    key = (str(r["p"]), str(r["a"]))
                    self._entries[key] = ExactTurnEntry(
                        token_ids=tuple(int(x) for x in r["ids"]),
                        reasoning_sig=str(r.get("r", "")),
                    )
                xlogger.info(
                    f"Exact-token turn cache: restored {len(self._entries)} turn(s) from disk"
                )
        except Exception as e:
            xlogger.debug(f"Exact-token turn cache disk load skipped: {e}")

    def _save_to_disk_unlocked(self, snapshot: list[dict], path: Optional[str]):
        if not path:
            return
        tmp = path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(snapshot, f, separators=(",", ":"))
            os.replace(tmp, path)
        except Exception as e:
            xlogger.debug(f"Exact-token turn cache disk save skipped: {e}")

    def record(
        self,
        prompt_ids: list[int] | tuple[int, ...],
        generated_ids: list[int] | tuple[int, ...],
        content: Any,
        reasoning: Optional[str],
        tool_calls: Any,
    ) -> None:
        if not prompt_ids or not generated_ids:
            return
        p_hash = _hash_token_ids(prompt_ids)
        a_sig = _assistant_signature(content, tool_calls)
        r_sig = _reasoning_signature(reasoning)
        key = (p_hash, a_sig)
        entry = ExactTurnEntry(token_ids=tuple(int(x) for x in generated_ids), reasoning_sig=r_sig)

        snapshot = None
        path = None
        with self._lock:
            self._ensure_loaded_locked()
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            if self._persist_path:
                path = self._persist_path
                snapshot = [
                    {"p": k[0], "a": k[1], "r": v.reasoning_sig, "ids": list(v.token_ids)}
                    for k, v in self._entries.items()
                ]
        if snapshot is not None:
            threading.Thread(
                target=self._save_to_disk_unlocked,
                args=(snapshot, path),
                daemon=True,
            ).start()

    def lookup(
        self,
        prefix_ids: list[int] | tuple[int, ...],
        content: Any,
        client_reasoning: Optional[str],
        tool_calls: Any,
    ) -> Optional[ExactTurnEntry]:
        if not prefix_ids:
            return None
        p_hash = _hash_token_ids(prefix_ids)
        a_sig = _assistant_signature(content, tool_calls)
        key = (p_hash, a_sig)
        with self._lock:
            self._ensure_loaded_locked()
            entry = self._entries.get(key)
            if entry is None:
                return None
            # Respect explicit user edits to reasoning_content
            client_r_sig = _reasoning_signature(client_reasoning)
            if client_r_sig and entry.reasoning_sig and client_r_sig != entry.reasoning_sig:
                return None
            self._entries.move_to_end(key)
            return entry


turn_token_cache = ExactTokenTurnCache()


def _encode_fragment(mc, text: str, add_bos: bool, embeddings=None) -> list[int]:
    if not text and not add_bos:
        return []
    t = mc.encode_prompt(
        text, add_bos=add_bos, encode_special_tokens=True, embeddings=embeddings or []
    )
    return t.flatten().tolist()


def _strip_bos_if_needed(prompt_str: str, template_vars: dict, mc) -> str:
    bos_token = template_vars.get("bos_token")
    if bos_token and mc.hf_model.add_bos_token() and prompt_str.startswith(bos_token):
        return prompt_str.removeprefix(bos_token)
    return prompt_str


def _extract_closing_after_assistant(after_i_str: str, eos_str: str) -> str:
    if eos_str:
        pos = after_i_str.rfind(eos_str)
        if pos != -1:
            return after_i_str[pos:]
    return ""


async def resolve_exact_prompt_ids(
    data,
    fallback_prompt: str,
    mm_embeddings,
    mc,
    format_messages_fn,
) -> Optional[torch.Tensor]:
    """Assemble exact prompt token IDs by replaying cached assistant turns where possible.

    Returns a (1, seq_len) LongTensor if at least one assistant turn was replayed from
    the exact-token turn cache, or None to fall back to standard string tokenization.
    """
    mm_list = (
        list(mm_embeddings.content)
        if (mm_embeddings is not None and getattr(mm_embeddings, "content", None))
        else []
    )
    if (
        not data.messages
        or data.continue_final_message
        or not data.add_generation_prompt
        or (mm_list and getattr(mc, "inkling", False))
    ):
        return None

    asst_indices = [i for i, m in enumerate(data.messages) if m.role == "assistant"]
    if not asst_indices:
        return None

    add_bos = data.add_bos_token if data.add_bos_token is not None else mc.hf_model.add_bos_token()
    add_bos = bool(add_bos and getattr(mc, "bos_token_id", None) is not None)

    eos_token_id = getattr(mc.tokenizer, "eos_token_id", None)
    eos_str = ""
    if eos_token_id is not None:
        try:
            eos_str = mc.tokenizer.decode(
                torch.tensor([[eos_token_id]]), decode_special_tokens=True
            )
            if isinstance(eos_str, list):
                eos_str = eos_str[0]
        except Exception:
            eos_str = ""

    base_tv = dict(data.template_vars or {})
    cur_ids: Optional[list[int]] = None
    last_end_str = ""
    replayed_turns = 0
    replayed_tokens = 0

    try:
        for i in asst_indices:
            tv_gen = dict(base_tv)
            tv_gen["add_generation_prompt"] = True
            gen_prefix_str, _, tv_out = await format_messages_fn(data.messages[:i], tv_gen)
            gen_prefix_str = _strip_bos_if_needed(gen_prefix_str, tv_out, mc)

            if cur_ids is None:
                cur_ids = _encode_fragment(mc, gen_prefix_str, add_bos=add_bos, embeddings=mm_list)
            else:
                if not gen_prefix_str.startswith(last_end_str):
                    return None
                delta_str = gen_prefix_str[len(last_end_str) :]
                cur_ids.extend(_encode_fragment(mc, delta_str, add_bos=False, embeddings=mm_list))

            msg = data.messages[i]
            entry = turn_token_cache.lookup(
                cur_ids,
                content=msg.content,
                client_reasoning=getattr(msg, "reasoning_content", None),
                tool_calls=getattr(msg, "tool_calls", None),
            )
            tv_after = dict(base_tv)
            tv_after["add_generation_prompt"] = False
            after_i_str, _, tv_after_out = await format_messages_fn(
                data.messages[: i + 1], tv_after
            )
            after_i_str = _strip_bos_if_needed(after_i_str, tv_after_out, mc)

            if entry is None:
                # Prior turn not in cache (e.g. from before restart): advance cur_ids via template
                # rendering and KEEP scanning later turns (which may have been generated recently!).
                if not after_i_str.startswith(gen_prefix_str):
                    if not after_i_str.startswith(last_end_str):
                        return None
                    # Encode from scratch up to i+1 if no prior replay occurred
                    if replayed_turns == 0:
                        cur_ids = _encode_fragment(
                            mc, after_i_str, add_bos=add_bos, embeddings=mm_list
                        )
                    else:
                        return None
                else:
                    asst_body_str = after_i_str[len(gen_prefix_str) :]
                    cur_ids.extend(
                        _encode_fragment(mc, asst_body_str, add_bos=False, embeddings=mm_list)
                    )
                last_end_str = after_i_str
                continue

            cur_ids.extend(entry.token_ids)
            replayed_turns += 1
            replayed_tokens += len(entry.token_ids)

            closing = _extract_closing_after_assistant(after_i_str, eos_str)
            if closing:
                if (
                    eos_token_id is not None
                    and entry.token_ids
                    and entry.token_ids[-1] == eos_token_id
                ):
                    closing = closing[len(eos_str) :]
                if closing:
                    cur_ids.extend(_encode_fragment(mc, closing, add_bos=False, embeddings=mm_list))
            last_end_str = after_i_str

        if replayed_turns > 0 and cur_ids is not None:
            if not fallback_prompt.startswith(last_end_str):
                return None
            tail_str = fallback_prompt[len(last_end_str) :]
            cur_ids.extend(_encode_fragment(mc, tail_str, add_bos=False, embeddings=mm_list))
            xlogger.info(
                f"Exact-token turn cache: replayed {replayed_turns} assistant turn(s) "
                f"({replayed_tokens} exact tokens)"
            )
            return torch.tensor([cur_ids], dtype=torch.long)
    except Exception as e:
        xlogger.debug(f"Exact-token turn cache replay skipped: {e}")

    return None
