"""Tests for the shape of the exllamav3 sampler stack TabbyAPI builds."""

import pytest

pytest.importorskip("exllamav3")

from pydantic import ValidationError

from exllamav3.generator.sampler import (  # noqa: E402
    SS_AdaptiveP,
    SS_Argmax,
    SS_MinP,
    SS_PresFreqP,
    SS_RepP,
    SS_Sample,
    SS_Temperature,
    SS_TopK,
    SS_TopNSigma,
    SS_TopP,
)

from backends.exllamav3.sampler import ExllamaV3SamplerBuilder  # noqa: E402
from common.sampling import BaseSamplerRequest  # noqa: E402


def build(**kwargs):
    params = BaseSamplerRequest(**kwargs)
    builder = ExllamaV3SamplerBuilder.from_params(params, None, 4096)
    return params, builder


def types(steps):
    return [type(s) for s in steps]


def test_filters_in_fused_kernel_order():
    """top-n-sigma, min-P, top-K, top-P is the order the backend's fused kernel accepts."""

    _, builder = build(temperature=0.7, top_n_sigma=1.5, min_p=0.05, top_k=40, top_p=0.9)
    assert types(builder.stack) == [
        SS_RepP,
        SS_PresFreqP,
        SS_Temperature,
        SS_TopNSigma,
        SS_MinP,
        SS_TopK,
        SS_TopP,
    ]

    sampler = builder.build(greedy=False)
    assert sampler.fused_only
    assert len(sampler.steps) == 1


def test_top_n_sigma_alone_and_with_temp_last_stays_fused():
    _, builder = build(temperature=0.8, top_n_sigma=1.2)
    assert builder.build(greedy=False).fused_only
    assert builder.settings == [("temperature", 0.8), ("top_n_sigma", 1.2)]

    _, builder_last = build(
        temperature=0.8, top_n_sigma=1.2, min_p=0.05, top_p=0.9, temperature_last=True
    )
    assert builder_last.build(greedy=False).fused_only


def test_top_n_sigma_disabled_greedy_validation_and_reasoning_override():
    # <= 0 (including llama.cpp's -1.0) and inf disable the step and are omitted from settings
    for disabled in (0.0, -1.0, float("inf")):
        _, builder = build(top_n_sigma=disabled)
        assert all(k != "top_n_sigma" for k, _ in builder.settings)

    # Dropped under greedy decoding
    _, greedy_builder = build(temperature=0, top_n_sigma=1.5)
    assert greedy_builder.settings == [("temperature", "0, greedy")]
    sampler = greedy_builder.build(greedy=True)
    assert sampler.fused_only

    # NaN is rejected up front
    with pytest.raises(ValidationError):
        BaseSamplerRequest(top_n_sigma=float("nan"))

    # Supported in reasoning_override
    params = BaseSamplerRequest(top_n_sigma=1.0, reasoning_override={"top_n_sigma": 2.0})
    assert params.reasoning_params().top_n_sigma == 2.0


def test_two_filters_stay_fused():
    _, builder = build(top_p=0.9, min_p=0.05)
    assert builder.build(greedy=False).fused_only


def test_temperature_last_stays_fused():
    _, builder = build(temperature=0.7, min_p=0.05, top_p=0.9, temperature_last=True)
    assert types(builder.stack)[-1] is SS_Temperature
    assert builder.build(greedy=False).fused_only


def test_settings_follow_the_stack_order():
    _, builder = build(temperature=0.7, min_p=0.05, top_k=40, top_p=0.9)
    assert builder.settings == [
        ("temperature", 0.7),
        ("min_p", 0.05),
        ("top_k", 40),
        ("top_p", 0.9),
    ]


def test_adaptive_p_samples_without_sample_step():
    _, builder = build(adaptive_target=0.5)
    assert types(builder.stack)[-1] is SS_AdaptiveP

    sampler = builder.build(greedy=False)
    assert SS_Sample not in types(sampler.steps)
    assert ("adaptive_target", 0.5) in builder.settings


def test_greedy_wins_over_adaptive_p():
    """Temperature 0 with Adaptive-P used to keep a divide-by-zero temperature step."""

    params, builder = build(temperature=0, adaptive_target=0.5)
    assert SS_AdaptiveP not in types(builder.stack)
    assert builder.settings == [("temperature", "0, greedy")]

    sampler = builder.build(greedy=params.temperature == 0)
    stack = types(sampler.steps)
    assert SS_Temperature not in stack
    assert SS_AdaptiveP not in stack


def test_build_drops_adaptive_p_when_greedy():
    """A hand-built stack ending in Adaptive-P still collapses to argmax under greedy."""

    builder = ExllamaV3SamplerBuilder()
    builder.temperature(0)
    builder.adaptive_p(0.5, 0.9)
    sampler = builder.build(greedy=True)
    assert types(sampler.steps)[-1] is not SS_AdaptiveP
    assert SS_Temperature not in types(sampler.steps)


def test_greedy_keeps_only_argmax():
    _, builder = build(temperature=0, top_k=40, min_p=0.1)
    sampler = builder.build(greedy=True)
    assert sampler.fused_only
    assert SS_Argmax not in types(builder.stack)


@pytest.mark.parametrize(
    "kwargs, expected_decay",
    [
        ({}, 0),
        ({"repetition_decay": 256}, 256),
        ({"penalty_range": 1024}, 0),
        ({"penalty_range": 1024, "repetition_decay": 64}, 64),
        # An explicit null decay falls back to the penalty range
        ({"penalty_range": 1024, "repetition_decay": None}, 1024),
    ],
)
def test_repetition_decay_is_passed_through(kwargs, expected_decay):
    """Decay 0 is a hard window; the backend's kernels handle it without a floor of 1."""

    _, builder = build(repetition_penalty=1.1, **kwargs)
    (rep,) = [s for s in builder.stack if isinstance(s, SS_RepP)]
    (pres,) = [s for s in builder.stack if isinstance(s, SS_PresFreqP)]
    assert rep.decay_range == expected_decay
    assert pres.decay_range == expected_decay
