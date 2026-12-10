"""Chat completion utilities for OAI server."""

import asyncio
import json
import pathlib
from asyncio import CancelledError
from time import time
from typing import List, Optional
from fastapi import HTTPException, Request
from jinja2 import TemplateError
from common.errors import (
    ContextLengthExceededError,
    ContextLengthHTTPException,
    GrammarParseError,
    LoopDetectedError,
    LoopDetectedHTTPException,
)
from common.logger import xlogger
import re

from common import model
from common.multimodal import MultimodalEmbeddingWrapper
from common.networking import (
    get_context_length_generator_error,
    get_generator_error,
    get_loop_detected_generator_error,
    handle_request_error,
    request_tag,
    DisconnectHandler,
)
from common.utils import unwrap
from endpoints.OAI.utils.turn_token_cache import (
    resolve_exact_prompt_ids,
    turn_token_cache,
)
from endpoints.OAI.types.chat_completion import (
    REASONING_FIELDS,
    ChatCompletionLogprobs,
    ChatCompletionMessage,
    ChatCompletionMessagePart,
    ChatCompletionRequest,
    ChatCompletionRespChoice,
    ChatCompletionResponse,
)
from endpoints.OAI.types.common import Timings, UsageStats
from endpoints.OAI.utils.completion import _gen_label, _parse_gen_request_id
from endpoints.OAI.utils.stream_parser import (
    CONTENT,
    REASONING,
    ChannelStreamParser,
    GlimmerStreamParser,
    HarmonyStreamParser,
    InklingStreamParser,
    TagStreamParser,
)
from endpoints.OAI.utils.tools import (
    get_toolcall_tags,
    parse_toolcalls,
)
from endpoints.OAI.utils.toolcall_formats.common import param_types_from_tools
from endpoints.OAI.utils.toolcall_stream import make_delta_streamer
from endpoints.OAI.utils.common_ import aggregate_usage_stats, get_timings, get_usage_stats


def _start_in_reasoning_mode(prompt: str, user_suffix_len: int = 0) -> bool:
    """
    Utility function to determine if the formatted prompt indicates that inference should
    start in reasoning mode.
    - the system prompt may contain instructions mentioning both tags
    - templates that force-disable thinking may force <think> </think> in the response
    - templates that force-enable thinking may force just <think>
    Best guess: check if the last occurrence of either is <think>, and not much text
    and no other <> tags follow it.

    user_suffix_len is the length of user-supplied text at the end of the prompt
    (response prefix and/or continued final message). The near-the-end window is
    meant to bound template-generated text, so it is extended by this amount,
    and the scan for other tags skips the user text: it has no template
    structure, so only which reasoning tag occurs last matters there.
    """
    _think_prefix_max_chars = 256  # Arbitrary hard-cutoff threshold
    _tags_max_length = 32

    st = model.container.reasoning_start_token
    et = model.container.reasoning_end_token
    last_st = prompt.rfind(st)  # or -1
    last_et = prompt.rfind(et)  # or -1
    if last_st <= last_et:
        return False
    i = last_st + len(st)
    if len(prompt) - i > _think_prefix_max_chars + user_suffix_len:
        return False
    char_op = st[:1]
    char_cl = st[-1:]
    tags_pattern = char_op + r"\S{1," + str(_tags_max_length - 2) + r"}" + char_cl
    scan_end = max(i, len(prompt) - user_suffix_len)
    if re.search(tags_pattern, prompt[i:scan_end]):
        return False
    return True


def _user_suffix_len(data: ChatCompletionRequest) -> int:
    """
    Length of the user-supplied text trailing the templated prompt: the
    response prefix and/or the content of a continued final message.
    """

    suffix_len = 0

    if data.continue_final_message and data.messages:
        content = data.messages[-1].content
        if isinstance(content, str):
            suffix_len += len(content)
        elif isinstance(content, list):
            suffix_len += sum(
                len(part.text) for part in content if part.type == "text" and part.text
            )

    if data.response_prefix and (data.add_generation_prompt or data.continue_final_message):
        suffix_len += len(data.response_prefix)

    return suffix_len


def _continued_field(data: ChatCompletionRequest) -> Optional[str]:
    """
    The field of the final message that a request continues, "content" or
    "reasoning_content", or None if it continues nothing.
    """

    mode = data.continue_final_message
    if not mode or not data.messages:
        return None

    if mode is True:
        final_message = data.messages[-1]
        if final_message.reasoning_content and not final_message.content:
            if final_message.role == "assistant":
                return "reasoning_content"
        return "content"

    return "reasoning_content" if mode in REASONING_FIELDS else mode


def _resolve_start_in_reasoning(prompt: str, data: ChatCompletionRequest) -> bool:
    """Determine whether generation starts inside a reasoning block."""

    mc = model.container
    if mc.harmony or mc.muse_glimmer or mc.inkling:
        # Harmony, Glimmer and Inkling message headers determine the channel; there
        # is no ambiguity for the parser to resolve, except for a continued
        # message, whose header is in the prompt
        return _continued_field(data) == "reasoning_content"
    if not mc.reasoning:
        return False

    if _continued_field(data) == "reasoning_content":
        # The prompt was cut inside the block; only a response prefix can leave it
        prefix = data.response_prefix or ""
        return prefix.rfind(mc.reasoning_start_token) >= prefix.rfind(mc.reasoning_end_token)

    mode = mc.start_in_reasoning
    if mode == "always":
        return True
    if mode == "never":
        return False

    guess = _start_in_reasoning_mode(prompt, _user_suffix_len(data))
    xlogger.debug(f"start_in_reasoning auto guess: {guess}")
    return guess


def _compose_response(
    request_id: str,
    generations: List[dict],
    model_name: Optional[str],
    return_usage,
) -> ChatCompletionResponse:
    """
    Compose a chat completion response from generations collected in non-streaming mode.
    """

    choices = []
    for generation in generations:
        message = ChatCompletionMessage(
            role="assistant",
            content=generation.get("content") or None,
            reasoning_content=generation.get("reasoning_content") or None,
            tool_calls=generation.get("tool_calls") or None,
        )

        choices.append(
            ChatCompletionRespChoice(
                index=generation.get("index"),
                finish_reason=generation.get("finish_reason", "stop"),
                eos_reason=generation.get("eos_reason"),
                stop_str=generation.get("stop_str"),
                message=message,
                logprobs=generation.get("logprob_response"),
            )
        )

    usl = [get_usage_stats(g) for g in generations]
    usl = [u for u in usl if u is not None]
    response = ChatCompletionResponse(
        id=f"cmpl-{request_id}",
        choices=choices,
        model=model_name,
        usage=(aggregate_usage_stats(usl) if return_usage and usl else None),
        # Timings describe one generation, so several choices report none
        timings=(get_timings(generations[0]) if len(generations) == 1 else None),
    )
    return response


def _compose_serialize_stream_chunk(
    request_id: str,
    generation: Optional[dict] = None,
    model_name: Optional[str] = None,
    suppress_finish: bool = False,
    timings: Optional[Timings] = None,
    include_role: bool = False,
) -> tuple[str, dict, Optional[str], bool]:
    """
    Compose a chat completion stream chunk from generation produced by _chat_stream_collector

    TODO: Should maybe Pydantic, but need way to selectively avoid None fields in models to comply
          with the spec and de facto standards
    """

    finish_reason = generation.get("finish_reason") or None
    delta_content = generation.get("delta_content")
    delta_reasoning_content = generation.get("delta_reasoning_content")
    delta_tool = generation.get("delta_tool_calls")
    logprobs = generation.get("logprob_response")

    delta = {}
    if delta_content:
        delta["content"] = delta_content
    if delta_reasoning_content:
        delta["reasoning_content"] = delta_reasoning_content
    if delta_tool:
        delta["tool_calls"] = delta_tool

    # The first delta of a choice names the role, as OpenAI does. Clients that
    # infer the message type from it (LangChain's ChatOpenAI) otherwise build a
    # generic chunk and drop the tool_calls.
    if include_role and delta:
        delta = {"role": "assistant", **delta}

    choice = {
        "index": generation.get("index"),
        "delta": delta,
        "finish_reason": finish_reason if not suppress_finish else None,
    }
    if not suppress_finish and finish_reason and generation.get("eos_reason"):
        choice["eos_reason"] = generation["eos_reason"]

    if logprobs:
        choice["logprobs"] = logprobs.model_dump()

    # Only one choice in a streaming chunk
    choices = [choice]
    data = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time()),
        "choices": choices,
    }

    if model_name:
        data["model"] = model_name

    # Prefill progress (llama.cpp's return_progress extension) rides on an
    # otherwise empty chunk, as a top-level field beside the choices
    progress = generation.get("_prefill_progress")
    if progress:
        data["prompt_progress"] = progress

    if timings is not None:
        data["timings"] = timings.model_dump(mode="json")

    # Serialize
    s = json.dumps(data, ensure_ascii=False)  # TODO: Investigate ensure_ascii

    # Check if no data
    is_empty = not delta and not progress and not (finish_reason and not suppress_finish)
    return s, data, finish_reason, is_empty


def _compose_serialize_stream_usage_chunk(
    request_id: str,
    usage_stats: UsageStats,
    usage_index: int,
    last_finish_reason: str,
    model_name: Optional[str] = None,
    timings: Optional[Timings] = None,
) -> tuple[str, dict]:
    """
    Compose a usage chunk to send at the end of a strema
    """

    # Make sure we don't break some client with empty choices list
    delta = {}
    choice = {
        "index": usage_index,
        "delta": delta,
        "finish_reason": last_finish_reason,
    }
    choices = [choice]
    data = {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion.chunk",
        "created": int(time()),
        "choices": choices,
        "usage": usage_stats.model_dump(mode="json"),
    }

    if model_name:
        data["model"] = model_name

    if timings is not None:
        data["timings"] = timings.model_dump(mode="json")

    # Serialize
    s = json.dumps(data, ensure_ascii=False)  # TODO: Investigate ensure_ascii
    return s, data


def _sort_tool_messages(message_dicts: List[dict]):
    """Reorder tool-result messages to match the tool call order.

    Clients may return parallel tool results in any order; some templates
    (e.g. DeepSeek-V4) render results positionally and require them in the
    order of the corresponding assistant tool_calls. Sorts each consecutive
    run of tool messages after an assistant message in place, matching by
    tool_call_id. Results with unknown IDs keep their relative order at the
    end of the run.
    """

    i = 0
    while i < len(message_dicts):
        msg = message_dicts[i]
        i += 1
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue

        order = {tc["id"]: idx for idx, tc in enumerate(msg["tool_calls"]) if tc.get("id")}
        run_start = i
        while i < len(message_dicts) and message_dicts[i].get("role") == "tool":
            i += 1
        if i - run_start > 1 and order:
            run = message_dicts[run_start:i]
            run.sort(key=lambda m: order.get(m.get("tool_call_id"), len(order)))
            message_dicts[run_start:i] = run


def _expose_reasoning(message: dict):
    """
    Give an assistant message's reasoning every name a chat template may read
    it under: Qwen's read reasoning_content, Laguna's reasoning, gpt-oss's thinking.
    """

    reasoning = message.get("reasoning_content")
    if message["role"] != "assistant" or not reasoning:
        return

    message.update(dict.fromkeys(REASONING_FIELDS, reasoning))

    # Harmony renders either as a tool call's analysis message, and gpt-oss's
    # template raises if given both. llama.cpp keeps the reasoning too.
    if model.container.harmony and message.get("tool_calls"):
        message.pop("content", None)


async def format_messages_with_template(
    messages: List[ChatCompletionMessage],
    existing_template_vars: Optional[dict] = None,
):
    """Barebones function to format chat completion messages into a prompt."""

    template_vars = unwrap(existing_template_vars, {})
    mm_embeddings = MultimodalEmbeddingWrapper() if model.container.use_vision else None

    # Inkling's template renders every content part as a message of its own,
    # so the parts are kept; an image renders as a fixed placeholder, which
    # the image's embedding replaces after rendering
    keep_parts = model.container.inkling

    # Convert all messages to a dictionary representation
    message_dicts: List[dict] = []
    for message in messages:
        if keep_parts and isinstance(message.content, list):
            parts = []
            for content in message.content:
                if content.type == "text":
                    parts.append({"type": "text", "text": content.text or ""})
                elif content.type == "image_url" and mm_embeddings:
                    await mm_embeddings.add(model.container, content.image_url.url)
                    parts.append({"type": "image_url"})

            message_dict = message.model_dump(exclude_none=True)
            message_dict["content"] = parts
            _expose_reasoning(message_dict)
            message_dicts.append(message_dict)
            continue

        if isinstance(message.content, list):
            concatenated_content = ""
            for content in message.content:
                if content.type == "text":
                    concatenated_content += content.text
                elif content.type == "image_url" and mm_embeddings:
                    await mm_embeddings.add(model.container, content.image_url.url)
                    concatenated_content += mm_embeddings.text_alias[-1]

            # Convert the message content into a concatenated string
            message.content = concatenated_content

        message_dict = message.model_dump(exclude_none=True)
        _expose_reasoning(message_dict)
        message_dicts.append(message_dict)

    # Pre-template: convert tool_call arguments from JSON strings to dicts.
    # OpenAI-compatible clients (Kilo, Roo, etc.) send arguments as JSON
    # strings per the OAI spec, but Qwen3-Coder's template calls
    # .items() on arguments which requires a dict/mapping.
    for msg in message_dicts:
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                func = tc.get("function", {})
                args = func.get("arguments")
                if isinstance(args, str):
                    try:
                        func["arguments"] = json.loads(args)
                        # xlogger.debug("Parsed tool call", {"func": func})
                    except (json.JSONDecodeError, ValueError):
                        xlogger.warning(
                            "Failed to parse tool_call arguments JSON "
                            "string to dict, keeping as string",
                            {"args": args},
                        )

    # Sort parallel tool results into tool call order for templates that
    # render them positionally
    _sort_tool_messages(message_dicts)

    # Get all special tokens
    special_tokens_dict = model.container.get_special_tokens()

    template_vars.update({"messages": message_dicts, **special_tokens_dict})

    prompt = await model.container.prompt_template.render(template_vars)
    if keep_parts and mm_embeddings and mm_embeddings.text_alias:
        prompt = _place_images(prompt, mm_embeddings.text_alias)
    return prompt, mm_embeddings, template_vars


# Where Inkling's template puts an image: the image marker and a placeholder
# token, both of which the embedding's own tokens stand in for
INKLING_IMAGE_PLACEHOLDER = re.compile(r"<\|content_image\|>(?:<\|unused_\d+\|>)?")


def _place_images(prompt: str, aliases: List[str]) -> str:
    """Replace the template's image placeholders with the images' aliases, in order."""

    pieces = INKLING_IMAGE_PLACEHOLDER.split(prompt)
    if len(pieces) - 1 != len(aliases):
        raise HTTPException(
            400,
            f"The chat template placed {len(pieces) - 1} images, but the request has "
            f"{len(aliases)}. Images are accepted in user and tool messages only.",
        )

    placed = [pieces[0]]
    for alias, piece in zip(aliases, pieces[1:], strict=True):
        placed += [alias, piece]
    return "".join(placed)


# The tag mechanism and cut logic are ported from render_jinja_template in
# huggingface/transformers (src/transformers/utils/chat_template_utils.py,
# Apache License 2.0). The trailing space is part of the tag.
# _cut_prompt_at_continue_tag uses its survival through rendering to detect
# templates that trim trailing whitespace from message content.
CONTINUE_FINAL_MESSAGE_TAG = "CONTINUE_FINAL_MESSAGE_TAG "


def _mark_continued_final_message(data: ChatCompletionRequest) -> str:
    """Validate a continue_final_message request and append the sentinel tag.

    Replaces the final message with a copy whose text ends in the sentinel
    tag, so the rendered prompt can be cut back to an unterminated assistant
    turn. Returns the final message text as it was before the tag.
    """

    def request_error(message: str) -> HTTPException:
        error_message = handle_request_error(message).error.message
        return HTTPException(422, error_message)

    if data.add_generation_prompt:
        raise request_error("continue_final_message requires add_generation_prompt to be false")

    if not data.messages:
        raise request_error("continue_final_message is set but there are no messages to continue")

    final_message = data.messages[-1].model_copy(deep=True)

    if final_message.tool_calls:
        raise request_error("continue_final_message can't continue a message with tool calls")

    if _continued_field(data) == "reasoning_content":
        if final_message.role != "assistant":
            raise request_error("Only an assistant message has reasoning to continue")
        if final_message.reasoning_content is None:
            raise request_error(
                "continue_final_message is set but the final message has no reasoning to continue"
            )
        final_text = final_message.reasoning_content
        final_message.reasoning_content = final_text + CONTINUE_FINAL_MESSAGE_TAG

        # Templates expect content, which a reply cut off during reasoning doesn't have
        final_message.content = final_message.content or ""
    elif isinstance(final_message.content, str):
        final_text = final_message.content
        final_message.content = final_message.content + CONTINUE_FINAL_MESSAGE_TAG
    elif isinstance(final_message.content, list):
        for part in reversed(final_message.content):
            if part.type == "text" and part.text is not None:
                final_text = part.text
                break
        else:
            raise request_error(
                "continue_final_message is set but the final message has "
                "no text content to continue"
            )
        # A separate final part keeps the tag after any trailing image part.
        final_message.content = final_message.content + [
            ChatCompletionMessagePart(type="text", text=CONTINUE_FINAL_MESSAGE_TAG)
        ]
    else:
        raise request_error(
            "continue_final_message is set but the final message has no content to continue"
        )

    data.messages = data.messages[:-1] + [final_message]
    return final_text


async def _open_reasoning_block(data: ChatCompletionRequest, reasoning: str):
    """
    Prompt for continuing reasoning that the template doesn't render, as
    Gemma 4's strips it: the generation prompt, with the reasoning block opened
    here as llama.cpp does. Returns the same as format_messages_with_template.
    """

    start_token = model.container.reasoning_start_token
    end_token = model.container.reasoning_end_token

    prompt, mm_embeddings, template_vars = await format_messages_with_template(
        data.messages[:-1], {**data.template_vars, "add_generation_prompt": True}
    )

    # The generation prompt may open the block itself, or open and close it to
    # skip reasoning
    start = prompt.rfind(start_token)
    if start != -1 and prompt[start + len(start_token) :].strip() in ("", end_token):
        prompt = prompt[:start]

    separator = "" if reasoning[:1].isspace() else "\n"
    return prompt + start_token + separator + reasoning, mm_embeddings, template_vars


def _cut_prompt_at_continue_tag(prompt: str, final_message_text: str) -> str:
    """Cut the rendered prompt back to the end of the continued message."""

    bare_tag = CONTINUE_FINAL_MESSAGE_TAG.strip()

    if final_message_text.strip() not in prompt or bare_tag not in prompt:
        error_message = handle_request_error(
            "continue_final_message is set but the final message does not "
            "appear in the rendered prompt. The prompt template may rewrite "
            "or drop the final message."
        ).error.message
        raise HTTPException(422, error_message)

    tag_loc = prompt.rindex(bare_tag)

    if prompt[tag_loc : tag_loc + len(CONTINUE_FINAL_MESSAGE_TAG)] == CONTINUE_FINAL_MESSAGE_TAG:
        # The template preserves trailing whitespace in message content.
        return prompt[:tag_loc]

    # The template trims trailing whitespace from message content. Trim the
    # continued message the same way so the prompt matches what the template
    # would have produced for that content by itself.
    return prompt[:tag_loc].rstrip()


# What templates call keeping reasoning on turns before the last user message.
# llama.cpp sets the same four by default.
PRESERVE_REASONING_VARS = {
    "preserve_thinking": True,
    "clear_thinking": False,
    "truncate_history_thinking": False,
    "drop_thinking": False,
}


def resolve_template_vars(data: ChatCompletionRequest, container) -> dict:
    """
    Merge chat template variables from all sources. Priority, lowest to
    highest: PRESERVE_REASONING_VARS if there's reasoning to preserve, the
    model's template_vars_default, the request's reasoning object, the
    request's flat reasoning_effort/enable_thinking/verbosity fields, the
    request's template_vars, then the model's template_vars_force.
    """

    request_vars = {}

    # OpenRouter / OpenAI Responses style reasoning object;
    # reasoning.max_tokens is consumed by _resolve_reasoning_budget instead
    if data.reasoning is not None:
        if data.reasoning.enabled is not None:
            request_vars["enable_thinking"] = data.reasoning.enabled
        if data.reasoning.effort is not None:
            request_vars["reasoning_effort"] = data.reasoning.effort

    # Flat fields take precedence over the reasoning object
    if data.reasoning_effort is not None:
        request_vars["reasoning_effort"] = data.reasoning_effort
    if data.enable_thinking is not None:
        request_vars["enable_thinking"] = data.enable_thinking
    if data.verbosity is not None:
        request_vars["verbosity"] = data.verbosity

    request_vars.update(data.template_vars)

    # With no reasoning to keep, these would only give earlier turns empty
    # reasoning blocks, as Qwen 3.6's and DeepSeek V4's templates do
    has_reasoning = any(message.reasoning_content for message in data.messages)

    return {
        **(PRESERVE_REASONING_VARS if has_reasoning else {}),
        **container.template_vars_default,
        **request_vars,
        **container.template_vars_force,
    }


def normalize_message_roles(data: ChatCompletionRequest):
    """
    Map the OpenAI "developer" role onto "system". Most chat templates only know
    system/user/assistant/tool and raise on anything else; the templates that do
    handle "developer" (Harmony) treat it the same as system.
    """

    for message in data.messages:
        if message.role == "developer":
            message.role = "system"


async def apply_chat_template(data: ChatCompletionRequest):
    """
    Compile the prompt and get any additional stop strings from the template.
    Template stop strings can be overriden by sampler overrides if force is true.
    """

    normalize_message_roles(data)

    # Locally store tools dict
    tools = data.model_dump()["tools"]

    try:
        data.template_vars = resolve_template_vars(data, model.container)
        data.template_vars.update(
            {
                "add_generation_prompt": data.add_generation_prompt,
                "tools": tools,
                "functions": data.functions,
            }
        )

        continued_message_text = None
        original_final_message = None
        if data.continue_final_message:
            original_final_message = data.messages[-1] if data.messages else None
            continued_message_text = _mark_continued_final_message(data)

        continues_reasoning = _continued_field(data) == "reasoning_content"
        prompt, mm_embeddings, template_vars = await format_messages_with_template(
            data.messages, data.template_vars
        )

        if continued_message_text is not None:
            if (
                continues_reasoning
                and model.container.reasoning
                and CONTINUE_FINAL_MESSAGE_TAG.strip() not in prompt
            ):
                prompt, mm_embeddings, template_vars = await _open_reasoning_block(
                    data, continued_message_text
                )
            else:
                prompt = _cut_prompt_at_continue_tag(prompt, continued_message_text)

            # Restore the caller's final message so request logs and dumps
            # don't show the sentinel tag
            data.messages = data.messages[:-1] + [original_final_message]

        # Append response prefix if present. With continue_final_message it
        # extends the continued turn.
        if data.response_prefix:
            if data.add_generation_prompt or data.continue_final_message:
                prompt += data.response_prefix
            else:
                xlogger.warning(
                    "Could not add response prefix because add_generation_prompt is False"
                )

        # Removes the starting BOS token if the model adds one
        # This is to prevent add_bos_token from adding multiple bos tokens
        bos_token = template_vars.get("bos_token")
        if bos_token and model.container.hf_model.add_bos_token() and prompt.startswith(bos_token):
            prompt = prompt.removeprefix(bos_token)

        return prompt, mm_embeddings

    except KeyError as exc:
        error_message = handle_request_error(
            "Could not find a Conversation from prompt template "
            f"'{model.container.prompt_template.name}'. "
            "Check your spelling?",
        ).error.message

        raise HTTPException(400, error_message) from exc
    except TemplateError as exc:
        # The template rejected the request (e.g. an unsupported reasoning_effort),
        # which is a client error rather than a server fault, so no traceback
        error_message = handle_request_error(
            f"TemplateError: {str(exc)}", exc_info=False
        ).error.message

        raise HTTPException(400, error_message) from exc


def _parse_tool_calls(
    text: str,
    tool_format: str,
    label: str,
    param_types: Optional[dict] = None,
) -> list:
    """
    Parse collected tool calls and convert to OAI format.

    Insert tool indices as well. (These are not choice indices; OAI enumerates the tool
    calls within each individual choice, and the delta streamer numbers them the same way.)
    param_types carries the parameter types declared by the request's tools.
    """

    parsed = parse_toolcalls(text, tool_format, param_types)
    for tc_idx, p in enumerate(parsed):
        p.index = tc_idx
    dumped = [p.model_dump(mode="json") for p in parsed]

    if len(parsed):
        num = len(parsed)
        xlogger.info(
            f"{label}: parsed {num} tool call{'' if num == 1 else 's'} ({tool_format})",
            {"tool_format": tool_format, "parsed": parsed, "dumped": dumped},
        )
    return dumped


def _resolve_reasoning_budget(data: ChatCompletionRequest, mc) -> tuple[Optional[int], str]:
    """
    Resolve the reasoning token budget and forced message from the request and
    model config. Following llama.cpp, a negative budget at any level means
    "unset" and defers to the next source; the resolved budget is either None
    (unlimited) or >= 0.
    """

    def normalize(budget):
        return None if budget is None or budget < 0 else budget

    budget = normalize(data.reasoning_budget_tokens)
    if budget is None and data.reasoning is not None:
        budget = normalize(data.reasoning.max_tokens)
    if budget is None:
        budget = normalize(mc.reasoning_budget_tokens)

    message = data.reasoning_budget_message
    if message is None:
        message = mc.reasoning_budget_message

    return budget, message or ""


def _reasoning_budget_injection(mc, message: str) -> Optional[str]:
    """
    Text forced into the output stream to end the reasoning phase: the budget
    message followed by the tokens that transition the active reasoning format
    to final content. None if the model has no reasoning format to end.
    """

    if mc.harmony:
        suffix = "<|end|><|start|>assistant<|channel|>final<|message|>"
    elif mc.muse_glimmer:
        suffix = "<|eom|><|start|>assistant to=user<|message|>"
    elif mc.inkling:
        suffix = "<|end_message|><|message_model|><|content_text|>"
    elif mc.reasoning and mc.reasoning_start_token and mc.reasoning_end_token:
        suffix = mc.reasoning_end_token
    else:
        return None

    return message + suffix


async def _chat_stream_collector(
    task_idx: int,
    gen_queue: asyncio.Queue | None,
    request_id: str,
    prompt: str,
    params: ChatCompletionRequest,
    start_in_reasoning_mode: bool,
    mm_embeddings: Optional[MultimodalEmbeddingWrapper] = None,
    streaming_mode: bool = True,
    disconnect_handler: DisconnectHandler = None,
    label: Optional[str] = None,
    prompt_ids=None,
):
    """
    Starts a request on the backend and collects generations while tracking phase, for a single
    choice.

    In streaming mode, emits chunks of text to be emitted as deltas to the client, divided into
    reasoning/content/tool phases. Tool calls are parsed together at the end of stream, so the
    last chunk contains all tool calls collected for the turn.

    In non-streaming mode, collects everything with the same logic but then emits a single
    response packet at the end, to be combined with any other choices (for n>1 requests) and
    sent together to the client.
    """

    mc = model.container
    label = label or f"request {request_id}"
    full_reasoning = ""
    full_content = ""
    full_tool = ""

    # A continued message is left open by the prompt, its header already passed
    initial_channel = None
    if params.continue_final_message:
        initial_channel = REASONING if start_in_reasoning_mode else CONTENT

    if mc.harmony:
        # Harmony messages carry their own channel structure, superseding the
        # reasoning and tool format settings
        tool_format = "harmony"
        use_think = False
        use_tool = False
        parser = HarmonyStreamParser(initial_channel)
    elif mc.muse_glimmer:
        # Same for Muse Glimmer, with recipients in place of channels
        tool_format = "muse_glimmer"
        use_think = False
        use_tool = False
        parser = GlimmerStreamParser(initial_channel)
    elif mc.inkling:
        # And for Inkling, whose messages are typed by their opening token
        tool_format = "inkling"
        use_think = False
        use_tool = False
        parser = InklingStreamParser(initial_channel)
    else:
        tool_format = mc.tool_format
        t_tool_start, t_tool_end = get_toolcall_tags(tool_format)
        use_tool = params.tool_choice != "none" and bool(t_tool_start)

        use_think = mc.reasoning and bool(mc.reasoning_start_token)

        parser = TagStreamParser(
            reasoning_start=mc.reasoning_start_token if use_think else None,
            reasoning_end=mc.reasoning_end_token if use_think else None,
            tool_start=t_tool_start if use_tool else None,
            tool_end=t_tool_end if use_tool else None,
            start_in_reasoning=start_in_reasoning_mode,
            tool_calls_in_reasoning=mc.tool_calls_in_reasoning,
        )

    # Incremental tool_calls deltas: for formats that support it, emit
    # OpenAI-style tool call fragments as they are generated instead of one
    # complete delta at end of stream. The end-of-stream parse stays as the
    # fallback whenever the streamer produced nothing.
    # Parameter types declared by the request's tools: a string parameter is
    # never reinterpreted as a JSON literal, and the delta streamer can emit it
    # as it is generated
    param_types = param_types_from_tools(params.tools)
    tool_streamer = None
    if streaming_mode and use_tool:
        tool_streamer = make_delta_streamer(tool_format, param_types)

    # Reasoning budget: when the reasoning phase exceeds the budget, force
    # end-of-reasoning tokens into the output stream so the model answers
    # with what it has. The injected text arrives as regular output, so the
    # parser transitions out of reasoning on its own.
    budget, budget_message = _resolve_reasoning_budget(params, mc)
    budget_injection = None
    if budget is not None:
        budget_injection = _reasoning_budget_injection(mc, budget_message)
        if budget_injection is None:
            xlogger.debug(
                "A reasoning budget was requested but the model has no reasoning format; ignoring."
            )
    # Reasoning continued from the request counts as spent, as in llama.cpp
    reasoning_tokens = 0
    if budget_injection is not None and _continued_field(params) == "reasoning_content":
        reasoning_tokens = len(mc.encode_tokens(params.messages[-1].reasoning_content or ""))

    # The backend holds one set of sampler settings for reasoning and one for
    # content (which alone carries any grammar); it's told here when the
    # response moves between the two
    phase_applied = parser.in_reasoning

    # With messages to get through first, any grammar waits for the content's
    channel_parser = None
    if isinstance(parser, ChannelStreamParser) and not parser.in_content:
        channel_parser = parser

    # A JSON answer may be preceded by the blank line models put after their
    # reasoning (the grammar allows it); the client gets the JSON alone
    strip_content_lead = bool(params.json_schema)

    # Collect logprobs & exact generated token IDs for turn-level prefix reuse
    collected_logprobs = []
    collected_token_ids: list[int] = []

    try:
        new_generation = mc.stream_generate(
            request_id,
            prompt,
            params,
            disconnect_handler,
            mm_embeddings,
            reasoning_phase=phase_applied,
            channel_parser=channel_parser,
            label=label,
            prompt_ids=prompt_ids,
        )
        generation = {"index": task_idx}
        async for generation in new_generation:
            generation["index"] = task_idx

            # Forward prefill progress events directly to the stream
            if "_prefill_progress" in generation:
                if streaming_mode and gen_queue is not None:
                    await gen_queue.put(generation)
                continue

            text = generation.get("text", "")
            finish_reason = generation.get("finish_reason")
            chunk_tids = generation.get("token_ids")
            if chunk_tids:
                collected_token_ids.extend(chunk_tids)

            events = parser.feed(text) if text else []
            if finish_reason:
                events += parser.finish()

            delta_reasoning = ""
            delta_content = ""
            tool_deltas: list = []
            for channel, sub in events:
                if channel == REASONING:
                    delta_reasoning += sub
                    full_reasoning += sub
                elif channel == CONTENT:
                    if strip_content_lead:
                        sub = sub.lstrip()
                        strip_content_lead = not sub
                    delta_content += sub
                    full_content += sub
                else:
                    full_tool += sub
                    if tool_streamer is not None:
                        tool_deltas.extend(tool_streamer.feed(sub))

            if parser.in_reasoning != phase_applied and not finish_reason:
                # Retried on the next chunk if the backend can't switch yet
                if mc.set_generation_phase(request_id, parser.in_reasoning):
                    phase_applied = parser.in_reasoning

            # Count reasoning tokens and force the end of the reasoning phase
            # when the budget is exhausted. Attribution is approximate: a
            # chunk counts as reasoning if the parser is still in reasoning
            # after consuming it, and the injection lands a few tokens late
            # (tokens sampled ahead of this consumer precede it).
            if budget_injection is not None and parser.in_reasoning and not parser.in_tool:
                reasoning_tokens += len(generation.get("token_ids") or [])
                if reasoning_tokens >= budget:
                    if mc.constrain_generation_output(request_id, budget_injection):
                        xlogger.debug(
                            f"Reasoning budget of {budget} tokens exhausted; "
                            "forcing the end of the reasoning phase.",
                            {"injection": budget_injection},
                        )
                    budget_injection = None

            # Collect logprobs in content span only, skipping chunks that
            # contain a phase transition
            if "logprobs_content" in generation and not parser.saw_tag and parser.in_content:
                collected_logprobs += generation["logprobs_content"]

            # Add the output and emit
            if streaming_mode:
                # A chunk can span the end of the reasoning phase (merged
                # generator results). Emit the reasoning tail as its own
                # delta so no SSE frame carries both reasoning_content and
                # content: clients treat the first content delta as the
                # phase transition.
                if delta_reasoning and delta_content:
                    await gen_queue.put(
                        {"index": task_idx, "delta_reasoning_content": delta_reasoning}
                    )
                    delta_reasoning = ""

                if delta_content:
                    if len(collected_logprobs):
                        generation["logprob_response"] = ChatCompletionLogprobs(
                            content=collected_logprobs
                        )
                        collected_logprobs = []
                generation["delta_reasoning_content"] = delta_reasoning
                generation["delta_content"] = delta_content
                generation["delta_tool_calls"] = ""
                if tool_deltas:
                    await gen_queue.put({"index": task_idx, "delta_tool_calls": tool_deltas})
                if finish_reason and full_tool:
                    if tool_streamer is not None and tool_streamer.emitted:
                        # Fragments were streamed; the client assembles the
                        # calls itself, so only cross-check against the
                        # authoritative parse and close the finish reason.
                        tool_streamer.verify(full_tool, label)
                        names = tool_streamer.names
                        xlogger.info(
                            f"{label}: streamed {len(names)} tool call"
                            f"{'' if len(names) == 1 else 's'} ({tool_format}): " + ", ".join(names)
                        )
                    else:
                        generation["delta_tool_calls"] = _parse_tool_calls(
                            full_tool, tool_format, label, param_types
                        )
                    generation["finish_reason"] = "tool_calls"
                await gen_queue.put(generation)

            # End
            if finish_reason:
                if (
                    finish_reason in ("stop", "tool_calls")
                    and collected_token_ids
                    and not params.continue_final_message
                    and not (
                        mm_embeddings is not None
                        and getattr(mm_embeddings, "content", None)
                        and getattr(mc, "inkling", False)
                    )
                ):
                    try:
                        if prompt_ids is not None:
                            p_ids_list = prompt_ids.flatten().tolist()
                        else:
                            add_bos = (
                                params.add_bos_token
                                if params.add_bos_token is not None
                                else mc.hf_model.add_bos_token()
                            )
                            add_bos = bool(
                                add_bos and getattr(mc, "bos_token_id", None) is not None
                            )
                            p_ids_list = (
                                mc.encode_prompt(
                                    prompt,
                                    add_bos=add_bos,
                                    encode_special_tokens=True,
                                    embeddings=(mm_embeddings.content if mm_embeddings else []),
                                )
                                .flatten()
                                .tolist()
                            )
                        parsed_tools = (
                            _parse_tool_calls(full_tool, tool_format, label, param_types)
                            if full_tool
                            else None
                        )
                        turn_token_cache.record(
                            prompt_ids=p_ids_list,
                            generated_ids=collected_token_ids,
                            content=full_content,
                            reasoning=full_reasoning,
                            tool_calls=parsed_tools,
                        )
                    except Exception as _rec_err:
                        xlogger.debug(f"Exact-token turn cache record skipped: {_rec_err}")
                break

        # In non-streaming mode, return everything as a single result
        if not streaming_mode:
            has_content = bool(full_content.strip())
            if has_content and len(collected_logprobs):
                generation["logprob_response"] = ChatCompletionLogprobs(content=collected_logprobs)
            generation["reasoning_content"] = full_reasoning
            generation["content"] = full_content if has_content else None
            generation["tool_calls"] = _parse_tool_calls(full_tool, tool_format, label, param_types)
            if full_tool:
                generation["finish_reason"] = "tool_calls"
            return generation

    except Exception as e:
        if gen_queue:
            await gen_queue.put(e)
        else:
            return e


async def stream_generate_chat_completion(
    prompt: str,
    embeddings: MultimodalEmbeddingWrapper,
    data: ChatCompletionRequest,
    request: Request,
    model_path: pathlib.Path,
    disconnect_handler: DisconnectHandler,
):
    """
    Generator for the generation process.
    """

    gen_queue = asyncio.Queue()
    gen_tasks: List[asyncio.Task] = []
    return_usage = data.stream_options and data.stream_options.include_usage

    try:
        xlogger.debug(
            f"{request_tag(request)} chat completion (stream) payload, ID {request.state.id}",
            {
                "request_id": request.state.id,
                "prompt": prompt,
                "data": data.model_dump(mode="json"),
                "model_path": str(model_path),
            },
        )

        # Determine if we're streaming content or reasoning_content to start with
        start_in_reasoning_mode = _resolve_start_in_reasoning(prompt, data)

        # Replay exact generated token IDs for prior assistant turns when available
        exact_prompt_ids = await resolve_exact_prompt_ids(
            data, prompt, embeddings, model.container, format_messages_with_template
        )

        # For aggregating usage
        usage_stats_list = []

        # Choice indices whose role has been sent
        role_sent = set()

        # Create a stream collector for each choice
        remaining_n = data.n
        for idx in range(0, data.n):
            task_gen_params = data.model_copy(deep=True)
            request_id = _parse_gen_request_id(data.n, request.state.id, idx)
            gen_task = asyncio.create_task(
                _chat_stream_collector(
                    idx,
                    gen_queue,
                    request_id,
                    prompt,
                    task_gen_params,
                    start_in_reasoning_mode,
                    mm_embeddings=embeddings,
                    streaming_mode=True,
                    disconnect_handler=disconnect_handler,
                    label=_gen_label(request, "chat/completions", data.n, idx, True),
                    prompt_ids=exact_prompt_ids,
                )
            )
            gen_tasks.append(gen_task)

        # Consumer loop
        while True:
            generation = await gen_queue.get()

            # Stream collector will push an exception to the queue if it fails
            if isinstance(generation, Exception):
                raise generation

            # llama-server attaches timings to the stream's last chunk: the usage
            # chunk when include_usage is set, otherwise the chunk carrying
            # finish_reason. Timings describe one generation, so n>1 reports none.
            timings = get_timings(generation) if data.n == 1 else None
            suppress_finish = return_usage and remaining_n == 1

            # Create and serialize chunk
            chunk, chunk_dict, finish_reason, is_empty = _compose_serialize_stream_chunk(
                request.state.id,
                generation,
                model_path.name,
                suppress_finish,
                None if suppress_finish else timings,
                include_role=generation.get("index") not in role_sent,
            )
            if not is_empty:
                if "role" in chunk_dict["choices"][0]["delta"]:
                    role_sent.add(generation.get("index"))
                yield chunk

            # Send usage chunk on completing last choice
            if finish_reason:
                remaining_n -= 1
                if return_usage:
                    usage_stats_list.append(get_usage_stats(generation))
                    if remaining_n == 0:
                        usage_chunk, usage_chunk_dict = _compose_serialize_stream_usage_chunk(
                            request.state.id,
                            aggregate_usage_stats(usage_stats_list),
                            generation["index"],
                            finish_reason,
                            model_path.name,
                            timings,
                        )
                        yield usage_chunk
                        xlogger.debug(
                            f"Sent UsageStats for request {request.state.id}",
                            usage_chunk_dict,
                        )

            # Check if all tasks are completed
            if all(task.done() for task in gen_tasks) and gen_queue.empty():
                xlogger.debug(f"{request_tag(request)} chat completion stream finished")
                yield "[DONE]"
                break

    except CancelledError:
        raise

    except ContextLengthExceededError as exc:
        yield get_context_length_generator_error(str(exc))

    except GrammarParseError as exc:
        yield get_generator_error(str(exc), exc_info=False)

    except LoopDetectedError as exc:
        yield get_loop_detected_generator_error(str(exc))

    except Exception as e:
        xlogger.error("Error during chat completion", str(e), details=f"\n{str(e)}")
        yield get_generator_error("Chat completion aborted. Please check the server console.")

    finally:
        await disconnect_handler.cleanup()


async def generate_chat_completion(
    prompt: str,
    embeddings: MultimodalEmbeddingWrapper,
    data: ChatCompletionRequest,
    request: Request,
    model_path: pathlib.Path,
    disconnect_handler: DisconnectHandler,
):
    gen_tasks: List[asyncio.Task] = []
    return_usage = True  # non-streaming responses always carry usage

    try:
        xlogger.debug(
            f"{request_tag(request)} chat completion payload, ID {request.state.id}",
            {
                "request_id": request.state.id,
                "prompt": prompt,
                "data": data.model_dump(mode="json"),
                "model_path": str(model_path),
            },
        )

        # Determine if we're generating content or reasoning_content to start with
        start_in_reasoning_mode = _resolve_start_in_reasoning(prompt, data)

        # Replay exact generated token IDs for prior assistant turns when available
        exact_prompt_ids = await resolve_exact_prompt_ids(
            data, prompt, embeddings, model.container, format_messages_with_template
        )

        # Create a stream collector for each choice
        for idx in range(0, data.n):
            task_gen_params = data.model_copy(deep=True)
            request_id = _parse_gen_request_id(data.n, request.state.id, idx)
            gen_task = asyncio.create_task(
                _chat_stream_collector(
                    idx,
                    None,
                    request_id,
                    prompt,
                    task_gen_params,
                    start_in_reasoning_mode,
                    mm_embeddings=embeddings,
                    streaming_mode=False,
                    disconnect_handler=disconnect_handler,
                    label=_gen_label(request, "chat/completions", data.n, idx, False),
                    prompt_ids=exact_prompt_ids,
                )
            )
            gen_tasks.append(gen_task)

        await asyncio.wait([*gen_tasks])

        # Create response
        generations = []
        for task in gen_tasks:
            r = task.result()
            if isinstance(r, Exception):
                raise r
            generations.append(r)
        response = _compose_response(request.state.id, generations, model_path.name, return_usage)

        xlogger.debug(f"{request_tag(request)} chat completion finished", {"response": response})
        return response

    except CancelledError:
        raise

    except ContextLengthExceededError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise ContextLengthHTTPException(error_message) from exc

    except GrammarParseError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise HTTPException(400, error_message) from exc

    except LoopDetectedError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise LoopDetectedHTTPException(error_message) from exc

    except Exception as exc:
        error_message = handle_request_error(
            f"{request_tag(request)} chat completion aborted. Maybe the model was unloaded? "
            "Please check the server console."
        ).error.message

        # Server error if there's a generation exception
        raise HTTPException(503, error_message) from exc

    finally:
        await disconnect_handler.cleanup()
