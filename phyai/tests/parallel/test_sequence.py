"""CPU tests for collective payloads, padding, and replicated suffixes."""

import pytest
import torch

from phyai.parallel import sequence
from phyai.parallel.sequence import SequenceShard


@pytest.mark.parametrize("size,tokens", [(2, 8), (2, 7), (4, 1), (4, 13), (8, 17)])
@pytest.mark.parametrize("suffix", [0, 3])
def test_split_and_gather(size, tokens, suffix, monkeypatch):
    # Non-contiguous BSHD, including a batch axis with distinct values.
    x = (
        torch.arange(2 * (tokens + suffix) * 3 * 4)
        .reshape(tokens + suffix, 2, 3, 4)
        .transpose(0, 1)
    )
    shards = [SequenceShard(tokens, r, size, "attention_cp") for r in range(size)]
    rows = [s.split(x) for s in shards]
    width = shards[0].width
    expected = torch.cat(
        (x[:, :tokens], x.new_zeros(2, width * size - tokens, 3, 4)), dim=1
    )
    actual = torch.cat([row[:, :width] for row in rows], dim=1)
    torch.testing.assert_close(actual, expected)

    def gather(local, *, group, dim):
        assert group == "attention_cp" and dim == 0 and local.is_contiguous()
        assert local.shape == (width, 2, 3, 4)
        return actual.transpose(0, 1).contiguous()

    monkeypatch.setattr(sequence, "all_gather", gather)
    for shard, row in zip(shards, rows, strict=True):
        assert row.shape[1] == width + suffix
        torch.testing.assert_close(shard.gather(row), x)


@pytest.mark.parametrize("size,tokens", [(2, 8), (2, 7), (4, 1), (4, 13)])
@pytest.mark.parametrize("prompt,suffix", [(0, 0), (3, 0), (5, 2)])
def test_gather_kv(size, tokens, prompt, suffix, monkeypatch):
    # Slicing out K/V leaves non-contiguous views, as in a packed projection.
    full = torch.arange(2 * (tokens + suffix) * 2 * 4 * 8).reshape(
        2, tokens + suffix, 2, 4, 8
    )
    prefix = -torch.arange(2 * prompt * 2 * 4 * 8).reshape(2, prompt, 2, 4, 8)
    shards = [SequenceShard(tokens, r, size, "attention_cp") for r in range(size)]
    width = shards[0].width
    rows = [shard.split(full) for shard in shards]
    payloads = [row[:, :width].transpose(0, 1).contiguous() for row in rows]
    calls = []

    def gather(local, *, group, dim):
        assert group == "attention_cp" and dim == 0 and local.is_contiguous()
        torch.testing.assert_close(local, payloads[len(calls)])
        calls.append(group)
        return torch.cat(payloads)

    monkeypatch.setattr(sequence, "all_gather", gather)
    for shard, row in zip(shards, rows, strict=True):
        row[:, width:] += shard.rank
        k, v = shard.gather_kv(*row.unbind(2), *prefix.unbind(2))
        expected = torch.cat((prefix, full[:, :tokens], row[:, width:]), dim=1)
        assert k.is_contiguous() and v.is_contiguous()
        torch.testing.assert_close(torch.stack((k, v), dim=2), expected)
    assert len(calls) == size


@pytest.mark.parametrize(
    "tokens,rank,size", [(0, 0, 1), (1, -1, 2), (1, 2, 2), (1, 0, 0)]
)
def test_invalid_layout(tokens, rank, size):
    with pytest.raises(ValueError):
        SequenceShard(tokens, rank, size, "dense_tp")


def test_short_sequence():
    shard = SequenceShard(5, 0, 2, "dense_tp")
    with pytest.raises(ValueError):
        shard.split(torch.ones(2, 4, 3))
    with pytest.raises(ValueError):
        shard.gather(torch.ones(2, 2, 3))


def test_gather_kv_rejects_incompatible_inputs_before_communication(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid K/V reached the collective")

    monkeypatch.setattr(sequence, "all_gather", unexpected)
    shard = SequenceShard(5, 0, 2, "attention_cp")
    kv = torch.empty(2, 3, 4, 8)
    short = kv[:, :2]
    for k, v, pk, pv in (
        (short, short, kv, kv),
        (kv, short, kv, kv),
        (kv, kv, kv, short),
        (kv, kv, kv[:1], kv[:1]),
        (kv, kv, kv[..., :4], kv[..., :4]),
    ):
        with pytest.raises(ValueError, match="K/V"):
            shard.gather_kv(k, v, pk, pv)
