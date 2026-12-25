"""Public runtime noise-plan invariants independent of any model or accelerator."""

import hashlib
import json

import numpy as np
import pytest

from phyai.runtime import NoiseBatch, NoisePlan


def draw(ids, *, seed=17):
    plan = NoisePlan(tuple(ids), "checkpoint-1", "transform-2", "runtime-3")
    batch = NoiseBatch(plan, seed, len(ids))
    samples = batch.normal("action", (4, 8))
    receipt = json.loads(
        json.dumps(batch.receipt(solver={"name": "test"}, dtype="bf16"))
    )
    assert receipt["case_ids"] == list(ids)
    assert receipt["declared_versions"] == {
        "weights": "checkpoint-1",
        "transform": "transform-2",
        "runtime": "runtime-3",
    }
    assert receipt["noise"]["seed"] == seed
    stream = receipt["noise"]["streams"]["action"]
    assert stream["sha256"] == [hashlib.sha256(row).hexdigest() for row in samples]
    assert stream["shape"] == [4, 8]
    return samples


def test_injected_rows_are_owned_and_fingerprinted_before_masking():
    samples = np.arange(24, dtype=np.float32).reshape(2, 4, 3).transpose(0, 2, 1)
    batch = NoiseBatch(NoisePlan(("a", "b"), "w", "t", "r"), 7, 2)
    values = batch.normal("action", (3, 4), samples=samples)
    np.testing.assert_array_equal(values, samples)
    values.fill(0)
    assert samples.sum() == 276
    noise = batch.receipt(solver={}, dtype="float32")["noise"]
    assert noise["seed"] is None and noise["algorithm"] == "injected/f32"
    assert noise["streams"]["action"]["sha256"] == [
        hashlib.sha256(row.tobytes()).hexdigest() for row in samples
    ]
    with pytest.raises(ValueError, match="mix"):
        batch.normal("video:0", (1,))


@pytest.mark.parametrize(
    "samples",
    [
        np.ones((1, 2), dtype=np.float64),
        np.ones((2, 1), dtype=np.float32),
        np.array([[np.nan, 0]], dtype=np.float32),
        np.array([[0, np.inf]], dtype=np.float32),
    ],
)
def test_invalid_injected_noise(samples):
    batch = NoiseBatch(NoisePlan(("a",), "w", "t", "r"), 1, 1)
    with pytest.raises(ValueError):
        batch.normal("action", (2,), samples=samples)
    batch.normal("action", (2,))
    with pytest.raises(ValueError, match="mix"):
        batch.normal("video:0", (2,), samples=np.ones((1, 2), dtype=np.float32))


def test_case_noise_survives_retry_reordering_and_rebatching():
    ids = [f"case-{i}" for i in range(128)]
    expected = dict(zip(ids, draw(ids), strict=True))
    assert len({row.tobytes() for row in expected.values()}) == len(ids)
    order = [*reversed(ids), ids[0], ids[0]]
    for start in range(0, len(order), 7):
        cases = order[start : start + 7]
        for case, row in zip(cases, draw(cases), strict=True):
            assert row.tobytes() == expected[case].tobytes()


def test_streams_are_independent_of_call_order_and_global_state():
    plan = NoisePlan(("a", "b"), "w", "t", "r")
    first = NoiseBatch(plan, 17, 2)
    second = NoiseBatch(plan, 17, 2)
    before = np.random.get_state()
    video = first.normal("video", (4, 8))
    action = first.normal("action", (4, 8))
    assert np.array_equal(second.normal("action", (4, 8)), action)
    assert np.array_equal(second.normal("video", (4, 8)), video)
    assert not np.array_equal(video, action)
    assert not np.array_equal(draw(plan.case_ids, seed=18), action)
    after = np.random.get_state()
    assert np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    with pytest.raises(ValueError, match="duplicate"):
        second.normal("action", (4, 8))


def test_recording_ablation_preserves_samples_and_rejects_missing_evidence():
    plan = NoisePlan(("a", "b"), "w", "t", "r")
    recorded = NoiseBatch(plan, 1, 2)
    plain = NoiseBatch(plan, 1, 2, record=False)
    for name in ("action", "video:0"):
        assert np.array_equal(plain.normal(name, (2, 3)), recorded.normal(name, (2, 3)))
    with pytest.raises(ValueError, match="duplicate"):
        plain.normal("action", (2, 3))
    with pytest.raises(RuntimeError, match="disabled"):
        plain.receipt(solver={}, dtype="float32")


def test_missing_provenance_and_batch_mismatch_are_errors():
    with pytest.raises(ValueError):
        NoisePlan(("a",), " ", "t", "r")
    with pytest.raises(ValueError):
        NoisePlan(("",), "w", "t", "r")
    with pytest.raises(ValueError):
        NoiseBatch(NoisePlan(("a",), "w", "t", "r"), 17, 2)
