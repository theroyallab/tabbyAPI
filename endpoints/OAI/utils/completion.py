"""
Completion utilities for OAI server.

Also serves as a common module for completions and chat completions.
"""

import asyncio
import json
import pathlib
from asyncio import CancelledError
from time import time

from fastapi import HTTPException, Request
from common.errors import (
    ContextLengthExceededError,
    ContextLengthHTTPException,
    GrammarParseError,
    LoopDetectedError,
    LoopDetectedHTTPException,
)
from loguru import logger
from typing import List, Optional

from common import model
from common.networking import (
    get_context_length_generator_error,
    get_generator_error,
    get_loop_detected_generator_error,
    handle_request_error,
    request_tag,
    DisconnectHandler,
)
from endpoints.OAI.types.chat_completion import ChatCompletionLogprobs
from endpoints.OAI.types.completion import (
    CompletionRequest,
    CompletionResponse,
    CompletionRespChoice,
    ContinuationsRequest,
    ContinuationsResponse,
    chat_logprobs_to_completion_logprobs,
)
from endpoints.OAI.types.common import Timings, UsageStats
from endpoints.OAI.utils.common_ import (
    PerTokenTimings,
    aggregate_usage_stats,
    get_stream_timings,
    get_timings,
    get_usage_stats,
)


def _gen_label(request: Request, endpoint: str, n: int, task_idx: int, stream: bool) -> str:
    """Console label for one generation of a request, e.g. "#12.1 chat/completions (stream)"."""

    tag = request_tag(request)
    if n > 1:
        tag = f"{tag}.{task_idx}"

    return f"{tag} {endpoint}" + (" (stream)" if stream else "")


def _parse_gen_request_id(n: int, request_id: str, task_idx: int):
    if n > 1:
        return f"{request_id}-{task_idx}"
    else:
        return request_id


def _compose_response(
    request_id: str,
    generations: List[dict],
    model_name: Optional[str],
    return_usage,
    n: int = 1,
) -> CompletionResponse:
    """
    Compose a completion response from generations collected in non-streaming mode.
    """

    choices = []
    for generation in generations:
        # Collected logprobs are in chat completion format, convert them here
        logprobs = generation.get("logprob_response")
        if logprobs:
            logprobs = chat_logprobs_to_completion_logprobs(logprobs)

        choices.append(
            CompletionRespChoice(
                index=generation.get("index"),
                finish_reason=generation.get("finish_reason", "stop"),
                eos_reason=generation.get("eos_reason"),
                stop_str=generation.get("stop_str"),
                logprobs=logprobs,
                text=generation.get("content"),
            )
        )

    usage = None
    if return_usage:
        pairs = [
            (g["index"] // n, us) for g in generations if (us := get_usage_stats(g)) is not None
        ]
        if pairs:
            usage = aggregate_usage_stats(
                [us for _, us in pairs],
                [group for group, _ in pairs],
            )

    response = CompletionResponse(
        id=f"cmpl-{request_id}",
        choices=choices,
        model=model_name,
        usage=usage,
        # Timings describe one generation, so several choices report none
        timings=(get_timings(generations[0]) if len(generations) == 1 else None),
    )
    return response


def _compose_serialize_stream_chunk(
    request_id: str,
    generation: Optional[dict] = None,
    model_name: Optional[str] = None,
    suppress_finish: bool = False,
    timings: Timings | dict | None = None,
) -> (str, dict, str):
    """
    Compose a chat completion stream chunk from generation produced by _chat_stream_collector

    TODO: Should maybe Pydantic, but need way to selectively avoid None fields in models to comply
          with the spec and de facto standards
    """

    finish_reason = generation.get("finish_reason") or None
    delta_content = generation.get("delta_content")
    logprobs = generation.get("logprob_response")

    choice = {
        "index": generation.get("index"),
        "text": delta_content or "",
        "finish_reason": finish_reason if not suppress_finish else None,
    }
    if not suppress_finish and finish_reason and generation.get("eos_reason"):
        choice["eos_reason"] = generation["eos_reason"]
        if generation.get("stop_str"):
            choice["stop_str"] = generation["stop_str"]

    if logprobs:
        choice["logprobs"] = chat_logprobs_to_completion_logprobs(logprobs).model_dump()

    # Only one choice in a streaming chunk
    choices = [choice]
    data = {
        "id": f"cmpl-{request_id}",
        "object": "text_completion",
        "choices": choices,
        "created": int(time()),
    }

    if model_name:
        data["model"] = model_name

    # Prefill progress (llama.cpp's return_progress extension), top-level
    # beside the choices, on an otherwise empty chunk
    progress = generation.get("_prefill_progress")
    if progress:
        data["prompt_progress"] = progress

    if timings is not None:
        data["timings"] = (
            timings.model_dump(mode="json") if isinstance(timings, Timings) else timings
        )

    # Serialize
    s = json.dumps(data, ensure_ascii=False)  # TODO: Investigate ensure_ascii

    # Check if no data
    is_empty = (
        not delta_content
        and not progress
        and timings is None
        and not (finish_reason and not suppress_finish)
    )
    return s, data, finish_reason, is_empty


def _compose_serialize_stream_usage_chunk(
    request_id: str,
    usage_stats: UsageStats,
    usage_index: int,
    last_finish_reason: str,
    model_name: Optional[str] = None,
    timings: Optional[Timings] = None,
    *,
    eos_reason: Optional[str] = None,
    stop_str: Optional[str] = None,
) -> (str, dict):
    """
    Compose a usage chunk to send at the end of a strema
    """

    # Make sure we don't break some client with empty choices list
    choice = {
        "index": usage_index,
        "text": "",
        "finish_reason": last_finish_reason,
    }
    if eos_reason:
        choice["eos_reason"] = eos_reason
        if stop_str:
            choice["stop_str"] = stop_str
    choices = [choice]
    data = {
        "id": f"cmpl-{request_id}",
        "object": "text_completion",
        "choices": choices,
        "created": int(time()),
        "usage": usage_stats.model_dump(mode="json"),
    }

    if model_name:
        data["model"] = model_name

    if timings is not None:
        data["timings"] = timings.model_dump(mode="json")

    # Serialize
    s = json.dumps(data, ensure_ascii=False)  # TODO: Investigate ensure_ascii
    return s, data


async def _stream_collector(
    task_idx: int,
    gen_queue: asyncio.Queue | None,
    request_id: str,
    prompt: str,
    params: CompletionRequest,
    streaming_mode: bool = True,
    disconnect_handler: DisconnectHandler = None,
    label: Optional[str] = None,
):
    """
    Starts a request on the backend and collects generations. Only single phase.

    In streaming mode, emits chunks of text to be emitted as deltas to the client.

    In non-streaming mode, collects everything with the same logic but then emits a single
    response packet at the end, to be combined with any other choices (for n>1 requests) and
    sent together to the client.
    """

    mc = model.container
    full_content = ""
    collected_logprobs = []

    # Live per-chunk timings (llama.cpp's timings_per_token), full slot-stats
    # shape on every chunk; the last chunk carries get_timings instead
    per_token_timings = PerTokenTimings() if params.timings_per_token else None

    try:
        new_generation = mc.stream_generate(
            request_id,
            prompt,
            params,
            disconnect_handler,
            None,
            label=label,
        )
        # Initialize with a valid index so a client disconnect before the
        # first token still composes into a valid (empty) choice
        generation = {"index": task_idx}
        async for generation in new_generation:
            generation["index"] = task_idx

            # Public progress goes to the stream; internal stats only feed
            # timings_per_token, so return_progress=false emits no SSE chunk
            progress = generation.get("_prefill_progress")
            internal_stats = (
                generation.get("_prefill_timings") if per_token_timings else None
            )
            if progress is not None or internal_stats is not None:
                if per_token_timings:
                    per_token_timings.observe_prefill(
                        progress if progress is not None else internal_stats
                    )
                if progress is not None and streaming_mode and gen_queue is not None:
                    await gen_queue.put(generation)
                continue

            delta_content = generation.get("text", "")
            full_content += delta_content
            finish_reason = generation.get("finish_reason")

            if "logprobs_content" in generation:
                collected_logprobs += generation["logprobs_content"]

            # Add the output and emit
            if streaming_mode:
                if len(collected_logprobs):
                    generation["logprob_response"] = ChatCompletionLogprobs(
                        content=collected_logprobs
                    )
                    collected_logprobs = []
                if per_token_timings:
                    stamped = per_token_timings.stamp(generation)
                    if stamped is not None:
                        generation["timings"] = stamped
                generation["delta_content"] = delta_content
                await gen_queue.put(generation)

            # End
            if finish_reason:
                break

        # In non-streaming mode, return everything as a single result
        if not streaming_mode:
            has_content = bool(full_content.strip())
            if len(collected_logprobs):
                generation["logprob_response"] = ChatCompletionLogprobs(content=collected_logprobs)
            generation["content"] = full_content if has_content else ""
            return generation

    except Exception as e:
        if gen_queue:
            await gen_queue.put(e)
        else:
            return e


async def stream_generate_completion(
    prompts: str | list[str],
    data: CompletionRequest,
    request: Request,
    model_path: pathlib.Path,
    disconnect_handler: DisconnectHandler,
):
    """
    Generator for the generation process.
    """

    if isinstance(prompts, str):
        prompts = [prompts]

    gen_queue = asyncio.Queue()
    gen_tasks: List[asyncio.Task] = []
    return_usage = data.stream_options and data.stream_options.include_usage
    model_name = model.get_served_model_name(model_path)

    try:
        logger.debug(f"{request_tag(request)} completion (stream) payload, ID {request.state.id}")

        # For aggregating usage
        usage_stats_list = []
        usage_prompt_groups = []

        # Spec wants us to repeat each batch item n times
        total_n = data.n * len(prompts)
        remaining_n = total_n
        for p_idx, prompt in enumerate(prompts):
            for n_idx in range(0, data.n):
                idx = p_idx * data.n + n_idx

                task_gen_params = data if total_n == 1 else data.model_copy(deep=True)
                request_id = _parse_gen_request_id(total_n, request.state.id, idx)

                gen_task = asyncio.create_task(
                    _stream_collector(
                        idx,
                        gen_queue,
                        request_id,
                        prompt,
                        task_gen_params,
                        streaming_mode=True,
                        disconnect_handler=disconnect_handler,
                        label=_gen_label(request, "completions", total_n, idx, True),
                    )
                )
                gen_tasks.append(gen_task)

        # Consumer loop
        while True:
            generation = await gen_queue.get()

            # Stream collector will push an exception to the queue if it fails
            if isinstance(generation, Exception):
                raise generation

            # llama-server attaches full timings to the last chunk; timings_per_token
            # adds a running figure to earlier ones. With include_usage, the finish
            # chunk hands its timings to the usage chunk that follows it.
            suppress_finish = return_usage and remaining_n == 1
            final_timings, chunk_timings = get_stream_timings(
                generation,
                single_generation=total_n == 1,
                timings_per_token=data.timings_per_token,
                suppress_finish=suppress_finish,
            )

            # Create and serialize chunk
            chunk, _, finish_reason, is_empty = _compose_serialize_stream_chunk(
                request.state.id,
                generation,
                model_name,
                suppress_finish,
                chunk_timings,
            )
            if not is_empty:
                yield chunk

            # Send usage chunk on completing last choice
            if finish_reason:
                remaining_n -= 1
                if return_usage:
                    usage_stats = get_usage_stats(generation)
                    if usage_stats is not None:
                        usage_stats_list.append(usage_stats)
                        usage_prompt_groups.append(generation["index"] // data.n)
                    if remaining_n == 0 and usage_stats_list:
                        usage_chunk, usage_chunk_dict = _compose_serialize_stream_usage_chunk(
                            request.state.id,
                            aggregate_usage_stats(usage_stats_list, usage_prompt_groups),
                            generation["index"],
                            finish_reason,
                            model_name,
                            final_timings,
                            eos_reason=generation.get("eos_reason"),
                            stop_str=generation.get("stop_str"),
                        )
                        yield usage_chunk
                        logger.debug(f"Sent UsageStats for request {request.state.id}")

            # Check if all tasks are completed
            if all(task.done() for task in gen_tasks) and gen_queue.empty():
                logger.debug(f"{request_tag(request)} completion stream finished")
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
        logger.error(f"Error during completion \n{e}")
        yield get_generator_error("Completion aborted. Please check the server console.")

    finally:
        await disconnect_handler.cleanup()


async def generate_continuations(
    data: ContinuationsRequest,
    request: Request,
    disconnect_handler: DisconnectHandler,
) -> ContinuationsResponse:
    """The ways a prompt can go on from here, with no one path chosen."""

    try:
        result = await model.container.explore_continuations(
            request.state.id,
            data.prompt,
            data,
            data.max_options,
            data.max_branch_tokens,
            disconnect_handler,
            label=_gen_label(request, "continuations", 1, 0, False),
        )
        return ContinuationsResponse(**result)

    except CancelledError:
        raise

    except ContextLengthExceededError as exc:
        error_message = handle_request_error(str(exc), exc_info=False).error.message
        raise ContextLengthHTTPException(error_message) from exc

    except Exception as exc:
        error_message = handle_request_error(
            f"{request_tag(request)} continuations aborted. Maybe the model was unloaded? "
            "Please check the server console."
        ).error.message
        raise HTTPException(503, error_message) from exc

    finally:
        await disconnect_handler.cleanup()


async def generate_completion(
    prompts: str | list[str],
    data: CompletionRequest,
    request: Request,
    model_path: pathlib.Path,
    disconnect_handler: DisconnectHandler,
):
    """Non-streaming generate for completions"""

    gen_tasks: List[asyncio.Task] = []
    return_usage = True  # non-streaming responses always carry usage

    if isinstance(prompts, str):
        prompts = [prompts]

    try:
        logger.debug(f"{request_tag(request)} completion payload, ID {request.state.id}")

        # Spec wants us to repeat each batch item n times
        total_n = data.n * len(prompts)
        for p_idx, prompt in enumerate(prompts):
            for n_idx in range(0, data.n):
                idx = p_idx * data.n + n_idx

                task_gen_params = data if total_n == 1 else data.model_copy(deep=True)
                request_id = _parse_gen_request_id(total_n, request.state.id, idx)

                gen_task = asyncio.create_task(
                    _stream_collector(
                        idx,
                        None,
                        request_id,
                        prompt,
                        task_gen_params,
                        streaming_mode=False,
                        disconnect_handler=disconnect_handler,
                        label=_gen_label(request, "completions", total_n, idx, False),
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
        response = _compose_response(
            request.state.id,
            generations,
            model.get_served_model_name(model_path),
            return_usage,
            data.n,
        )

        logger.debug(f"{request_tag(request)} completion finished")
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
            f"{request_tag(request)} completion aborted. Maybe the model was unloaded? "
            "Please check the server console."
        ).error.message

        # Server error if there's a generation exception
        raise HTTPException(503, error_message) from exc

    finally:
        await disconnect_handler.cleanup()
