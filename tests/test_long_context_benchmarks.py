import numpy as np
import pytest

pytest.importorskip("tiktoken")

from benchmarks.long_context.synthetic import SyntheticBenchmarkBuilder


def test_passkey_example_has_requested_length():
    builder = SyntheticBenchmarkBuilder("gpt2")
    rng = np.random.default_rng(123)
    example = builder.build_passkey_example(
        total_length=256,
        depth=0.5,
        answer_length=4,
        rng=rng,
        example_id="passkey-test",
    )
    assert len(example.sequence_ids) == 256
    assert example.answer_start + len(example.answer_token_ids) == 256


def test_multi_needle_example_has_requested_length():
    builder = SyntheticBenchmarkBuilder("gpt2")
    rng = np.random.default_rng(123)
    example = builder.build_multi_needle_example(
        total_length=256,
        depth=0.25,
        answer_length=4,
        num_needles=4,
        rng=rng,
        example_id="multi-needle-test",
    )
    assert len(example.sequence_ids) == 256
    assert example.answer_start + len(example.answer_token_ids) == 256
    assert example.metadata["num_needles"] == 4
