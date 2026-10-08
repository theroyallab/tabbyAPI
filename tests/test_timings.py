import asyncio
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from common import model
from endpoints.OAI.types.chat_completion import ChatCompletionRequest
from endpoints.OAI.types.common import Timings
from endpoints.OAI.types.completion import CompletionRequest
from endpoints.OAI.utils import chat_completion, completion
from endpoints.OAI.utils import completion as completion_utils
from endpoints.OAI.utils.chat_completion import (
    _compose_response as compose_chat_response,
)
from endpoints.OAI.utils.chat_completion import (
    _compose_serialize_stream_chunk as compose_chat_chunk,
)
from endpoints.OAI.utils.chat_completion import (
    _compose_serialize_stream_usage_chunk as compose_chat_usage_chunk,
)
from endpoints.OAI.utils.common_ import (
    PerTokenTimings,
    get_stream_timings,
    get_timings,
    get_usage_stats,
)
from endpoints.OAI.utils.completion import (
    _compose_response as compose_text_response,
)
from endpoints.OAI.utils.completion import (
    _compose_serialize_stream_chunk as compose_text_chunk,
)
from endpoints.OAI.utils.completion import (
    _compose_serialize_stream_usage_chunk as compose_text_usage_chunk,
)


def generation(**overrides):
    """A finish chunk carrying the fields exllamav3 reports for a completed generation."""
    base = {
        "finish_reason": "stop",
        "index": 0,
        "content": "Hello!",
        "prompt_tokens": 1000,
        "cached_tokens": 900,
        "prompt_time": 0.06,
        "prompt_tokens_per_sec": 1666.67,
        "gen_tokens": 50,
        "gen_time": 1.2,
        "gen_tokens_per_sec": 41.7,
        "total_time": 1.26,
        "draft_accept": 40,
        "draft_reject": 8,
    }
    base.update(overrides)
    return base


class GetTimingsTests(unittest.TestCase):
    def test_finish_chunk_maps_to_llama_cpp_keys(self):
        timings = get_timings(generation())

        self.assertEqual(timings.cache_n, 900)
        self.assertEqual(timings.prompt_n, 100)
        self.assertEqual(timings.prompt_ms, 60.0)
        self.assertEqual(timings.prompt_per_token_ms, 0.6)
        self.assertEqual(timings.prompt_per_second, 1666.6666666666667)
        self.assertEqual(timings.predicted_n, 50)
        self.assertEqual(timings.predicted_ms, 1200.0)
        # gen_time covers every generated token, so per-token rates divide by gen_tokens
        self.assertEqual(timings.predicted_per_token_ms, 24.0)
        self.assertEqual(timings.predicted_per_second, 41.66666666666667)
        self.assertEqual(timings.draft_n, 48)
        self.assertEqual(timings.draft_n_accepted, 40)

    def test_draft_keys_are_absent_when_no_draft_tokens_were_produced(self):
        # llama.cpp's guard is n_draft_tokens > 0, not "a draft model is loaded"
        timings = get_timings(generation(draft_accept=0, draft_reject=0))

        payload = timings.model_dump(mode="json")
        self.assertNotIn("draft_n", payload)
        self.assertNotIn("draft_n_accepted", payload)

    def test_non_finish_chunk_reports_nothing(self):
        self.assertIsNone(get_timings({"prompt_tokens": 10, "gen_tokens": 5}))

    def test_draft_keys_are_absent_when_no_draft_ran(self):
        chunk = generation()
        del chunk["draft_accept"]
        del chunk["draft_reject"]

        timings = get_timings(chunk)

        self.assertIsNone(timings.draft_n)
        self.assertIsNone(timings.draft_n_accepted)
        payload = timings.model_dump(mode="json")
        self.assertNotIn("draft_n", payload)
        self.assertNotIn("draft_n_accepted", payload)
        # The unconditional keys stay present
        for key in (
            "cache_n",
            "prompt_n",
            "prompt_ms",
            "prompt_per_token_ms",
            "prompt_per_second",
            "predicted_n",
            "predicted_ms",
            "predicted_per_token_ms",
            "predicted_per_second",
        ):
            self.assertIn(key, payload)

    def test_zero_times_report_zero_rates_without_indeterminate(self):
        # The backend reports the per-sec fields as the string "Indeterminate"
        # when a time is zero; timings is computed from the times instead
        chunk = generation(
            prompt_time=0,
            prompt_tokens_per_sec="Indeterminate",
            gen_tokens=1,
            gen_time=0,
            gen_tokens_per_sec="Indeterminate",
        )

        timings = get_timings(chunk)

        self.assertEqual(timings.prompt_ms, 0.0)
        self.assertEqual(timings.prompt_per_token_ms, 0.0)
        self.assertEqual(timings.prompt_per_second, 0.0)
        self.assertEqual(timings.predicted_ms, 0.0)
        self.assertEqual(timings.predicted_per_token_ms, 0.0)
        self.assertEqual(timings.predicted_per_second, 0.0)
        self.assertNotIn("Indeterminate", json.dumps(timings.model_dump(mode="json")))

    def test_generation_rate_counts_every_generated_token(self):
        # exllamav3's gen_time starts before the pass that produces the first
        # token, so one token over 0.5 s is 2 tokens/s, not llama.cpp's n - 1 = 0
        timings = get_timings(generation(gen_tokens=1, gen_time=0.5))

        self.assertEqual(timings.predicted_per_token_ms, 500.0)
        self.assertEqual(timings.predicted_per_second, 2.0)

    def test_zero_predicted_n_reports_zero_rates(self):
        timings = get_timings(generation(gen_tokens=0, gen_time=0.5))

        self.assertEqual(timings.predicted_n, 0)
        self.assertEqual(timings.predicted_per_token_ms, 0.0)
        self.assertEqual(timings.predicted_per_second, 0.0)

    def test_fractional_cached_tokens_round_like_usage_does(self):
        chunk = generation(prompt_tokens=2000, cached_tokens=1792.33)

        timings = get_timings(chunk)
        usage = get_usage_stats(chunk)

        self.assertEqual(timings.cache_n, 1792)
        self.assertEqual(timings.prompt_n, 208)
        self.assertEqual(timings.cache_n, usage.prompt_tokens_details.cached_tokens)

    def test_cache_larger_than_prompt_floors_prompt_n_at_zero(self):
        timings = get_timings(generation(prompt_tokens=850))

        self.assertEqual(timings.cache_n, 900)
        self.assertEqual(timings.prompt_n, 0)
        self.assertEqual(timings.prompt_per_token_ms, 0.0)
        self.assertEqual(timings.prompt_per_second, 0.0)

    def test_missing_numeric_inputs_report_zeros(self):
        chunk = generation()
        for key in ("cached_tokens", "prompt_time", "gen_time"):
            del chunk[key]

        timings = get_timings(chunk)

        self.assertEqual(timings.cache_n, 0)
        self.assertEqual(timings.prompt_n, 1000)
        self.assertEqual(timings.prompt_ms, 0.0)
        self.assertEqual(timings.prompt_per_token_ms, 0.0)
        self.assertEqual(timings.prompt_per_second, 0.0)
        self.assertEqual(timings.predicted_ms, 0.0)
        self.assertEqual(timings.predicted_per_token_ms, 0.0)
        self.assertEqual(timings.predicted_per_second, 0.0)


class ResponseAttachTests(unittest.TestCase):
    def test_chat_response_carries_timings_for_one_generation(self):
        response = compose_chat_response("id", [generation()], "model", True)

        self.assertIsInstance(response.timings, Timings)
        self.assertEqual(response.timings.prompt_n, 100)
        self.assertIsNotNone(response.usage)

    def test_chat_response_carries_timings_without_usage(self):
        # llama.cpp emits timings unconditionally; usage stays behind
        # stream_options.include_usage as before
        response = compose_chat_response("id", [generation()], "model", False)

        self.assertIsInstance(response.timings, Timings)
        # The helper was asked not to attach usage; timings are attached regardless
        self.assertIsNone(response.usage)

    def test_chat_response_omits_timings_for_two_generations(self):
        generations = [generation(), generation(index=1, gen_tokens=30)]

        response = compose_chat_response("id", generations, "model", True)

        self.assertIsNone(response.timings)
        self.assertIsNotNone(response.usage)

    def test_text_response_carries_timings_for_one_generation(self):
        response = compose_text_response("id", [generation()], "model", True)

        self.assertIsInstance(response.timings, Timings)
        self.assertEqual(response.timings.predicted_n, 50)

    def test_text_response_omits_timings_for_two_generations(self):
        generations = [generation(), generation(index=1, gen_tokens=30)]

        response = compose_text_response("id", generations, "model", True)

        self.assertIsNone(response.timings)
        self.assertIsNotNone(response.usage)

    def test_response_payload_drops_draft_keys_when_no_draft_ran(self):
        chunk = generation()
        del chunk["draft_accept"]
        del chunk["draft_reject"]

        response = compose_chat_response("id", [chunk], "model", True)

        payload = response.model_dump(mode="json")
        self.assertNotIn("draft_n", payload["timings"])
        self.assertNotIn("draft_n_accepted", payload["timings"])


class StreamAttachTests(unittest.TestCase):
    def test_chat_finish_chunk_carries_timings_when_no_usage_chunk_follows(self):
        # Without include_usage the finish_reason chunk is the stream's last
        serialized, data, _, _ = compose_chat_chunk(
            "id", generation(), "model", False, get_timings(generation())
        )

        self.assertIn("timings", data)
        self.assertEqual(data["timings"]["cache_n"], 900)
        self.assertIn("timings", serialized)

    def test_chat_usage_chunk_carries_timings(self):
        # With include_usage the usage chunk is the stream's last
        usage = get_usage_stats(generation())

        serialized, data = compose_chat_usage_chunk(
            "id", usage, 0, "stop", "model", get_timings(generation())
        )

        self.assertIn("timings", data)
        self.assertEqual(data["timings"]["predicted_n"], 50)
        self.assertIn("timings", serialized)

    def test_chat_usage_chunk_without_timings_leaves_the_key_out(self):
        usage = get_usage_stats(generation())

        serialized, data = compose_chat_usage_chunk("id", usage, 0, "stop", "model")

        self.assertNotIn("timings", data)
        self.assertNotIn("timings", serialized)

    def test_chat_delta_chunks_do_not_carry_timings(self):
        chunk = {"index": 0, "delta_content": "Hel"}
        serialized, data, _, _ = compose_chat_chunk("id", chunk, "model", False)

        self.assertNotIn("timings", data)
        self.assertNotIn("timings", serialized)

    def test_text_finish_chunk_carries_timings_when_no_usage_chunk_follows(self):
        serialized, data, _, _ = compose_text_chunk(
            "id", generation(), "model", False, get_timings(generation())
        )

        self.assertIn("timings", data)
        self.assertEqual(data["timings"]["prompt_per_second"], 1666.6666666666667)
        self.assertIn("timings", serialized)

    def test_text_usage_chunk_carries_timings(self):
        usage = get_usage_stats(generation())

        serialized, data = compose_text_usage_chunk(
            "id", usage, 0, "stop", "model", get_timings(generation())
        )

        self.assertIn("timings", data)
        self.assertIn("timings", serialized)

    def test_text_delta_chunks_do_not_carry_timings(self):
        chunk = {"index": 0, "delta_content": "Hel"}
        serialized, data, _, _ = compose_text_chunk("id", chunk, "model", False)

        self.assertNotIn("timings", data)
        self.assertNotIn("timings", serialized)

    def test_text_stream_chunk_uses_model_and_cmpl_id(self):
        _, data, _, _ = compose_text_chunk("abc", generation(), "my-model", False)

        self.assertEqual(data["model"], "my-model")
        self.assertNotIn("model_name", data)
        self.assertTrue(data["id"].startswith("cmpl-"))

    def test_text_usage_chunk_uses_model_and_cmpl_id(self):
        usage = get_usage_stats(generation())

        _, data = compose_text_usage_chunk("abc", usage, 0, "stop", "my-model")

        self.assertEqual(data["model"], "my-model")
        self.assertNotIn("model_name", data)
        self.assertTrue(data["id"].startswith("cmpl-"))

    def test_chat_response_uses_chatcmpl_id(self):
        response = compose_chat_response("abc", [generation()], "my-model", True)

        self.assertEqual(response.model, "my-model")
        self.assertEqual(response.id, "chatcmpl-abc")
    def test_chat_chunk_carries_per_token_timings_dict(self):
        # timings_per_token figures ride on chunks as plain dicts
        chunk = {"index": 0, "delta_content": "Hel", "generated_tokens": 12}
        timings = {
            "predicted_n": 12,
            "predicted_ms": 240.0,
            "predicted_per_second": 50.0,
        }
        serialized, data, _, is_empty = compose_chat_chunk(
            "id", chunk, "model", False, timings
        )

        self.assertEqual(data["timings"], timings)
        self.assertIn("timings", serialized)
        self.assertFalse(is_empty)

    def test_chat_chunk_with_only_per_token_timings_is_not_empty(self):
        # Tool-call text produces chunks with no visible delta but live timings
        chunk = {"index": 0, "delta_content": ""}
        timings = {"predicted_n": 3, "predicted_ms": 60.0, "predicted_per_second": 50.0}

        _, _, _, is_empty = compose_chat_chunk("id", chunk, "model", False, timings)

        self.assertFalse(is_empty)

    def test_timings_per_token_defaults_false(self):
        request = ChatCompletionRequest(model="m", messages=[])

        self.assertFalse(request.timings_per_token)

    def test_stream_chunk_draft_keys_follow_the_timings_object(self):
        chunk = generation()
        del chunk["draft_accept"]
        del chunk["draft_reject"]

        _, data, _, _ = compose_chat_chunk("id", chunk, "model", False, get_timings(chunk))

        self.assertNotIn("draft_n", data["timings"])
        self.assertNotIn("draft_n_accepted", data["timings"])


class StreamUsageFinishTests(unittest.IsolatedAsyncioTestCase):
    async def finish_choice(self, chat, **finish):
        async def stream_generate(*args, **kwargs):
            yield {"text": "Hello!", "token_ids": [1]}
            yield generation(text="", **finish)

        container = SimpleNamespace(
            stream_generate=stream_generate,
            harmony=False,
            muse_glimmer=False,
            inkling=False,
            reasoning=False,
            tool_format="qwen3_coder",
            tool_calls_in_reasoning=False,
            reasoning_budget_tokens=None,
            reasoning_budget_message=None,
        )
        opts = {"stream": True, "stream_options": {"include_usage": True}}
        request = SimpleNamespace(state=SimpleNamespace(id="test"))
        args = (request, Path("model"), AsyncMock())
        if chat:
            data = ChatCompletionRequest(messages=[{"role": "user", "content": "Hi"}], **opts)
            stream = chat_completion.stream_generate_chat_completion("Hi", None, data, *args)
        else:
            data = CompletionRequest(prompt="Hi", **opts)
            stream = completion.stream_generate_completion("Hi", data, *args)

        with patch.object(model, "container", container):
            chunks = [json.loads(chunk) async for chunk in stream if chunk != "[DONE]"]

        self.assertIn("usage", chunks[-1])
        self.assertIn("timings", chunks[-1])
        return chunks[-1]["choices"][0]

    async def test_chat_usage_chunk_keeps_loop_reason(self):
        choice = await self.finish_choice(
            chat=True, finish_reason="repetition", eos_reason="loop_detected"
        )
        self.assertEqual(choice["finish_reason"], "repetition")
        self.assertEqual(choice["eos_reason"], "loop_detected")

    async def test_text_usage_chunk_keeps_stop_token(self):
        choice = await self.finish_choice(
            chat=False, eos_reason="stop_token", stop_str="<|im_end|>"
        )
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertEqual(choice["eos_reason"], "stop_token")
        self.assertEqual(choice["stop_str"], "<|im_end|>")
class PerTokenTimingsTests(unittest.TestCase):
    """Per-chunk timings stamps (timings_per_token), llama.cpp slot-stats shape."""

    LLAMA_CPP_KEYS = (
        "cache_n",
        "prompt_n",
        "prompt_ms",
        "prompt_per_token_ms",
        "prompt_per_second",
        "predicted_n",
        "predicted_ms",
        "predicted_per_token_ms",
        "predicted_per_second",
    )

    def test_nothing_stamped_before_the_first_token(self):
        per_token = PerTokenTimings()

        self.assertIsNone(per_token.stamp({"text": ""}))
        self.assertIsNone(per_token.stamp({"generated_tokens": 0}))

    def test_first_token_chunk_establishes_baseline_without_timings(self):
        # A rate measured from the first token's own arrival instant is
        # garbage (sub-millisecond elapsed), so the first stamped chunk
        # carries no timings at all; rates start on the next chunk
        per_token = PerTokenTimings()

        self.assertIsNone(per_token.stamp({"generated_tokens": 3}))

    def test_stamp_carries_the_full_llama_cpp_slot_stats_shape(self):
        per_token = PerTokenTimings()
        per_token.stamp({"generated_tokens": 1})

        stamped = per_token.stamp({"generated_tokens": 3})

        for key in self.LLAMA_CPP_KEYS:
            self.assertIn(key, stamped)
        # Draft stats are only reported on the finish chunk, never per token
        for key in ("draft_n", "draft_n_accepted"):
            self.assertNotIn(key, stamped)

    def test_predicted_side_counts_tokens_since_the_first_chunk(self):
        per_token = PerTokenTimings()
        per_token.stamp({"generated_tokens": 2})

        second = per_token.stamp({"generated_tokens": 5})
        third = per_token.stamp({"generated_tokens": 9})

        self.assertEqual(second["predicted_n"], 3)
        self.assertEqual(third["predicted_n"], 7)
        self.assertGreaterEqual(third["predicted_ms"], second["predicted_ms"])
        self.assertGreater(second["predicted_per_second"], 0.0)

    def test_live_rate_divides_tokens_since_baseline_by_elapsed_time(self):
        # The first chunk can carry several speculative tokens; including them
        # in later rates inflates live tok/s and disagrees with final timings
        per_token = PerTokenTimings()
        with patch("endpoints.OAI.utils.common_.monotonic", side_effect=[0.0, 1.0, 2.0]):
            self.assertIsNone(per_token.stamp({"generated_tokens": 4}))
            second = per_token.stamp({"generated_tokens": 10})
            third = per_token.stamp({"generated_tokens": 12})

        self.assertEqual(second["predicted_n"], 6)
        self.assertEqual(second["predicted_ms"], 1000.0)
        self.assertAlmostEqual(second["predicted_per_token_ms"], 1000 / 6)
        self.assertEqual(second["predicted_per_second"], 6.0)

        self.assertEqual(third["predicted_n"], 8)
        self.assertEqual(third["predicted_ms"], 2000.0)
        self.assertEqual(third["predicted_per_token_ms"], 250.0)
        self.assertEqual(third["predicted_per_second"], 4.0)

    def test_prompt_side_defaults_to_zeros_like_get_timings(self):
        per_token = PerTokenTimings()
        per_token.stamp({"generated_tokens": 1})

        stamped = per_token.stamp({"generated_tokens": 2})

        self.assertEqual(stamped["cache_n"], 0)
        self.assertEqual(stamped["prompt_n"], 0)
        self.assertEqual(stamped["prompt_ms"], 0.0)
        self.assertEqual(stamped["prompt_per_token_ms"], 0.0)
        self.assertEqual(stamped["prompt_per_second"], 0.0)

    def test_prefill_progress_fills_the_prompt_side(self):
        per_token = PerTokenTimings()
        per_token.observe_prefill({"total": 1000, "cache": 900, "time_ms": 60})
        per_token.stamp({"generated_tokens": 1})

        stamped = per_token.stamp({"generated_tokens": 2})

        self.assertEqual(stamped["cache_n"], 900)
        self.assertEqual(stamped["prompt_n"], 100)
        self.assertEqual(stamped["prompt_ms"], 60.0)
        self.assertEqual(stamped["prompt_per_token_ms"], 0.6)
        self.assertAlmostEqual(stamped["prompt_per_second"], 1666.6666666666667)

    def test_prefill_rate_tracks_processed_tokens_not_total(self):
        per_token = PerTokenTimings()
        per_token.observe_prefill(
            {"total": 1000, "cache": 600, "processed": 700, "time_ms": 50}
        )
        per_token.stamp({"generated_tokens": 1})

        mid = per_token.stamp({"generated_tokens": 2})

        self.assertEqual(mid["cache_n"], 600)
        self.assertEqual(mid["prompt_n"], 100)
        self.assertEqual(mid["prompt_ms"], 50.0)
        self.assertAlmostEqual(mid["prompt_per_second"], 2000.0)

        per_token.observe_prefill(
            {"total": 1000, "cache": 600, "processed": 1000, "time_ms": 200}
        )
        final = per_token.stamp({"generated_tokens": 3})

        self.assertEqual(final["prompt_n"], 400)
        self.assertEqual(final["prompt_per_second"], 2000.0)

    def test_prefill_progress_without_time_keeps_zero_rates(self):
        per_token = PerTokenTimings()
        per_token.observe_prefill({"total": 1000, "cache": 900})
        per_token.stamp({"generated_tokens": 1})

        stamped = per_token.stamp({"generated_tokens": 2})

        self.assertEqual(stamped["prompt_n"], 100)
        self.assertEqual(stamped["prompt_ms"], 0.0)
        self.assertEqual(stamped["prompt_per_second"], 0.0)


class PerTokenCollectorTests(unittest.TestCase):
    def test_internal_prefill_stats_feed_timings_without_sse_progress(self):
        async def fake_stream(*args, **kwargs):
            yield {
                "_prefill_timings": {
                    "total": 1000,
                    "cache": 900,
                    "time_ms": 60,
                }
            }
            yield {"text": "a", "generated_tokens": 1}
            yield {"text": "b", "generated_tokens": 2}

        params = CompletionRequest(model="m", prompt="hi", timings_per_token=True)
        queue = asyncio.Queue()
        container = SimpleNamespace(stream_generate=fake_stream)

        with patch.object(completion_utils.model, "container", container):
            asyncio.run(
                completion_utils._stream_collector(
                    0, queue, "id", "hi", params, disconnect_handler=None
                )
            )

        chunks = []
        while not queue.empty():
            chunks.append(queue.get_nowait())

        self.assertEqual(len(chunks), 2)
        for chunk in chunks:
            self.assertNotIn("prompt_progress", chunk)
            self.assertNotIn("_prefill_timings", chunk)
        self.assertNotIn("timings", chunks[0])
        self.assertEqual(chunks[1]["timings"]["prompt_n"], 100)
        self.assertEqual(chunks[1]["timings"]["predicted_n"], 1)


class StreamTimingSelectionTests(unittest.TestCase):
    """Which timings go on the chunk vs. the trailing usage chunk."""

    def test_live_timings_survive_include_usage_on_midstream_chunks(self):
        # suppress_finish is true for every chunk of an n=1 request with
        # include_usage; it must only blank the finish chunk, not the stream
        live = {"predicted_n": 5, "predicted_per_second": 42.0}
        chunk = {"index": 0, "delta_content": "hi", "timings": live}

        final, on_chunk = get_stream_timings(
            chunk,
            single_generation=True,
            timings_per_token=True,
            suppress_finish=True,
        )

        self.assertIsNone(final)
        self.assertIs(on_chunk, live)

    def test_finish_chunk_hands_final_timings_to_usage_chunk(self):
        chunk = generation()
        chunk["timings"] = {"predicted_n": 1, "predicted_per_second": 99.0}

        final, on_chunk = get_stream_timings(
            chunk,
            single_generation=True,
            timings_per_token=True,
            suppress_finish=True,
        )

        self.assertIsInstance(final, Timings)
        self.assertEqual(final.predicted_n, 50)
        self.assertIsNone(on_chunk)

    def test_finish_chunk_carries_final_timings_without_usage(self):
        final, on_chunk = get_stream_timings(
            generation(),
            single_generation=True,
            timings_per_token=False,
            suppress_finish=False,
        )

        self.assertIs(on_chunk, final)

    def test_n_greater_than_one_keeps_live_per_choice_stats(self):
        # Full timings stay off for n>1 (one object cannot describe several
        # choices), but each choice has its own live stamp while streaming
        live = {"predicted_per_second": 42.0}
        chunk = generation(timings=live)

        final, on_chunk = get_stream_timings(
            chunk,
            single_generation=False,
            timings_per_token=True,
            suppress_finish=False,
        )

        self.assertIsNone(final)
        self.assertIs(on_chunk, live)


class CompletionsPerTokenChunkTests(unittest.TestCase):
    def test_text_chunk_carries_per_token_timings_dict(self):
        # timings_per_token figures ride on chunks as plain dicts, same as chat
        chunk = {"index": 0, "delta_content": "Hel", "generated_tokens": 12}
        timings = {
            "predicted_n": 12,
            "predicted_ms": 240.0,
            "predicted_per_second": 50.0,
        }
        serialized, data, _, is_empty = compose_text_chunk(
            "id", chunk, "model", False, timings
        )

        self.assertEqual(data["timings"], timings)
        self.assertIn("timings", serialized)
        self.assertFalse(is_empty)

    def test_text_chunk_with_only_per_token_timings_is_not_empty(self):
        chunk = {"index": 0, "delta_content": ""}
        timings = {"predicted_n": 3, "predicted_ms": 60.0, "predicted_per_second": 50.0}

        _, _, _, is_empty = compose_text_chunk("id", chunk, "model", False, timings)

        self.assertFalse(is_empty)

    def test_timings_per_token_defaults_false_on_completions(self):
        request = CompletionRequest(model="m", prompt="hi")

        self.assertFalse(request.timings_per_token)


if __name__ == "__main__":
    unittest.main()
