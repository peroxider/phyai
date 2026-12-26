"""Define rotary position embedding implementations."""

from __future__ import annotations

from phyai.kernel.facts import lib, attrs, dtype, shape, device
from phyai.kernel.opspec import Impl, OpSpec, Priority
from phyai.kernel.registry import Catalog
from phyai.kernel.predicate import all_of

ROPE = OpSpec(
    name="rope",
    dims=("tokens", "head_dim", "rotary_dim", "heads_q", "heads_k"),
    dtypes=("input",),
    attributes=("rope_type", "interleave"),
    optional_attributes=("rank",),
    # ``cos_sin_cache`` is the layer's ``(max_pos, rotary_dim)`` fp32
    # buffer: first half cos, second half sin.
    signature="(positions, q, k, cos_sin_cache) -> tuple[Tensor, Tensor]",
)


ROPE_PRECOMPUTED = OpSpec(
    name="rope_precomputed",
    dims=(
        "batch",
        "tokens",
        "head_dim",
        "rotary_dim",
        "heads_q",
        "heads_k",
    ),
    dtypes=("input", "cos", "sin"),
    attributes=("interleave",),
    # The caller has already gathered cos/sin, so only the rotation remains.
    signature="(q, k, cos, sin, rotary_dim) -> tuple[Tensor, Tensor]",
    doc="Apply caller-supplied cos/sin rotary embedding to Q and K in BSND or SHD layout.",
)


ROPE_PRECOMPUTED_K = OpSpec(
    name="rope_precomputed_k",
    dims=("batch", "tokens", "head_dim", "rotary_dim", "heads_k"),
    dtypes=("input", "cos", "sin"),
    attributes=("interleave",),
    signature="(k, cos, sin, rotary_dim) -> Tensor",
    doc="Apply caller-supplied cos/sin rotary embedding to K only in BSND or SHD layout.",
)


FLASHINFER_ROPE = all_of(
    lib.has("flashinfer"),
    device.vendor == "nvidia",
    dtype.input.in_({"bf16", "fp16"}),
    shape.rotary_dim == shape.head_dim,
)


AITER_ROPE = all_of(
    device.vendor == "amd",
    lib.has("phyai_kernel"),
    lib.has("aiter"),
    dtype.input.in_({"bf16", "fp16"}),
    shape.rotary_dim == shape.head_dim,
)


ILUVATAR_ROPE = all_of(
    device.vendor == "iluvatar",
    lib.has("phyai_kernel"),
    dtype.input.in_({"bf16", "fp16", "fp32"}),
    shape.rotary_dim > 0,
    shape.rotary_dim <= shape.head_dim,
    shape.rotary_dim % 2 == 0,
)


ASCEND_ROPE = all_of(
    device.vendor == "ascend",
    lib.has("torch_npu_rotary_mul"),
    dtype.input.in_({"bf16", "fp16", "fp32"}),
    shape.head_dim > 0,
    shape.head_dim % 2 == 0,
    shape.head_dim < 896,
    shape.rotary_dim > 0,
    shape.rotary_dim <= shape.head_dim,
    shape.rotary_dim % 2 == 0,
    shape.heads_q > 0,
    shape.heads_q < 1000,
    shape.heads_k > 0,
    shape.heads_k < 1000,
)


ASCEND_ROPE_PRECOMPUTED = all_of(
    device.vendor == "ascend",
    lib.has("torch_npu_rotary_mul"),
    dtype.input.in_({"bf16", "fp16", "fp32"}),
    dtype.cos == dtype.input,
    dtype.sin == dtype.input,
    shape.batch > 0,
    shape.batch < 1000,
    shape.tokens > 0,
    shape.head_dim > 0,
    shape.head_dim % 2 == 0,
    shape.head_dim < 896,
    shape.rotary_dim > 0,
    shape.rotary_dim <= shape.head_dim,
    shape.rotary_dim % 2 == 0,
    shape.heads_q > 0,
    shape.heads_q < 1000,
    shape.heads_k > 0,
    shape.heads_k < 1000,
)


ASCEND_ROPE_PRECOMPUTED_K = all_of(
    device.vendor == "ascend",
    lib.has("torch_npu_rotary_mul"),
    dtype.input.in_({"bf16", "fp16", "fp32"}),
    dtype.cos == dtype.input,
    dtype.sin == dtype.input,
    shape.batch > 0,
    shape.batch < 1000,
    shape.tokens > 0,
    shape.head_dim > 0,
    shape.head_dim % 2 == 0,
    shape.head_dim < 896,
    shape.rotary_dim > 0,
    shape.rotary_dim <= shape.head_dim,
    shape.rotary_dim % 2 == 0,
    shape.heads_k > 0,
    shape.heads_k < 1000,
)


def _flatten_tokens(positions, q, k):
    """Normalize padded/ragged Q, K, positions to flat ``(nnz, H*D)`` / ``(nnz,)``."""
    head_dim = q.shape[-1]
    if q.dim() == 4:
        B, S, H_q = q.shape[0], q.shape[1], q.shape[2]
        H_k = k.shape[2]
        nnz = B * S
        flat_q = q.reshape(nnz, H_q * head_dim)
        flat_k = k.reshape(nnz, H_k * head_dim)
        pos = positions
        if pos.dim() == 1:
            if pos.shape[0] != S:
                raise ValueError(
                    f"1-D positions length {pos.shape[0]} does not "
                    f"match S={S} for 4-D q."
                )
            pos = pos.unsqueeze(0).expand(B, S)
        elif pos.shape != (B, S):
            raise ValueError(
                f"positions shape {tuple(pos.shape)} != (B, S)=({B}, {S})."
            )
        flat_pos = pos.reshape(nnz)
    else:  # 3-D
        nnz, H_q = q.shape[0], q.shape[1]
        H_k = k.shape[1]
        flat_q = q.reshape(nnz, H_q * head_dim)
        flat_k = k.reshape(nnz, H_k * head_dim)
        if positions.dim() != 1 or positions.shape[0] != nnz:
            raise ValueError(
                f"positions shape {tuple(positions.shape)} does not "
                f"match (nnz,)=({nnz},) for 3-D q."
            )
        flat_pos = positions
    return flat_pos, flat_q, flat_k


def _flashinfer(facts, params):
    # Import during preparation so selection can fall back on failure.
    import torch
    from flashinfer.rope import apply_rope_with_cos_sin_cache

    is_neox = not bool(facts.lookup("attrs.interleave"))

    def rope(positions, q, k, cos_sin_cache):
        flat_pos, flat_q, flat_k = _flatten_tokens(positions, q, k)
        q_out, k_out = apply_rope_with_cos_sin_cache(
            positions=flat_pos.contiguous().to(torch.int32),
            query=flat_q.contiguous(),
            key=flat_k.contiguous(),
            head_size=q.shape[-1],
            cos_sin_cache=cos_sin_cache,
            is_neox=is_neox,
        )
        return q_out.view(q.shape), k_out.view(k.shape)

    return rope


def _iluvatar(facts, params):
    from phyai_kernel.iluvatar.rope import rope_cached

    interleave = bool(facts.lookup("attrs.interleave"))

    def rope(positions, q, k, cos_sin_cache):
        flat_pos, flat_q, flat_k = _flatten_tokens(positions, q, k)
        q_out, k_out = rope_cached(
            flat_pos, flat_q, flat_k, cos_sin_cache, q.shape[-1], interleave
        )
        return q_out.view(q.shape), k_out.view(k.shape)

    return rope


def _aiter(facts, params):
    from phyai_kernel.aiter.rope import rope_cached

    interleave = bool(facts.lookup("attrs.interleave"))

    def rope(positions, q, k, cos_sin_cache):
        flat_pos, flat_q, flat_k = _flatten_tokens(positions, q, k)
        q_out, k_out = rope_cached(
            flat_pos, flat_q, flat_k, cos_sin_cache, q.shape[-1], interleave
        )
        return q_out.view(q.shape), k_out.view(k.shape)

    return rope


def _ascend(facts, params):
    import torch
    import torch_npu

    from phyai.layers.rotary_embedding import gather_cos_sin

    interleave = bool(facts.lookup("attrs.interleave"))
    rotary_mode = "interleave" if interleave else "half"
    rotary_dim = int(facts.lookup("shape.rotary_dim"))
    fallback = _eager(facts, params)

    def rope(positions, q, k, cos_sin_cache):
        if (
            q.dim() not in (3, 4)
            or q.dim() != k.dim()
            or q.dtype != k.dtype
            or q.shape[-1] != k.shape[-1]
            or q.shape[-1] >= 896
            or q.shape[-1] % 2
            or rotary_dim <= 0
            or rotary_dim > q.shape[-1]
            or rotary_dim % 2
            or cos_sin_cache.shape[-1] != rotary_dim
            or not q.is_contiguous()
            or not k.is_contiguous()
        ):
            return fallback(positions, q, k, cos_sin_cache)
        batch = 1 if q.dim() == 3 else q.shape[0]
        heads = max(q.shape[-2], k.shape[-2])
        if interleave:
            if batch * heads >= 1000:
                return fallback(positions, q, k, cos_sin_cache)
        elif batch >= 1000 or heads >= 1000:
            return fallback(positions, q, k, cos_sin_cache)
        if q.dim() == 3:
            if positions.dim() != 1 or positions.shape[0] != q.shape[0]:
                return fallback(positions, q, k, cos_sin_cache)
        elif positions.dim() == 1:
            if positions.shape[0] != q.shape[1]:
                return fallback(positions, q, k, cos_sin_cache)
        elif positions.dim() == 2:
            if positions.shape != q.shape[:2]:
                return fallback(positions, q, k, cos_sin_cache)
            if interleave and q.shape[0] != 1:
                return fallback(positions, q, k, cos_sin_cache)
        else:
            return fallback(positions, q, k, cos_sin_cache)
        cos, sin = gather_cos_sin(cos_sin_cache, positions, interleave=interleave)
        cos = cos.to(dtype=q.dtype, device=q.device)
        sin = sin.to(dtype=q.dtype, device=q.device)
        if q.dim() == 3:
            q4, k4 = q.unsqueeze(0), k.unsqueeze(0)
            cos4 = cos.unsqueeze(0).unsqueeze(2)
            sin4 = sin.unsqueeze(0).unsqueeze(2)
        elif positions.dim() == 1:
            q4, k4 = q, k
            cos4 = cos.unsqueeze(0).unsqueeze(2)
            sin4 = sin.unsqueeze(0).unsqueeze(2)
        else:
            q4, k4 = q, k
            cos4 = cos.unsqueeze(2)
            sin4 = sin.unsqueeze(2)

        def apply(value, value_cos, value_sin):
            if rotary_dim < value.shape[-1]:
                rotated = torch_npu.npu_rotary_mul(
                    value[..., :rotary_dim].contiguous(),
                    value_cos,
                    value_sin,
                    rotary_mode,
                )
                return torch.cat((rotated, value[..., rotary_dim:]), dim=-1)
            return torch_npu.npu_rotary_mul(value, value_cos, value_sin, rotary_mode)

        q_out = apply(q4, cos4, sin4)
        k_out = apply(k4, cos4, sin4)
        if q.dim() == 3:
            return q_out.squeeze(0), k_out.squeeze(0)
        return q_out, k_out

    return rope


def _triton_rounded(facts, params):
    from phyai.layers.rotary_embedding import gather_cos_sin
    from phyai_kernel.triton.rotary_embedding import apply_rope_precomputed

    interleave = bool(facts.lookup("attrs.interleave"))
    fallback = _eager(facts, params)

    def rope(positions, q, k, cos_sin_cache):
        if q.dtype != k.dtype:
            return fallback(positions, q, k, cos_sin_cache)
        cos, sin = gather_cos_sin(cos_sin_cache, positions, interleave=interleave)
        return apply_rope_precomputed(q, k, cos, sin, interleave, round_input=True)

    return rope


def _eager(facts, params):
    # Import during preparation. The rotation helpers live with the layer's
    # other public RoPE math; reusing them here keeps the eager kernel and
    # the precomputed-cos/sin path numerically identical by construction.
    from phyai.layers.rotary_embedding import apply_rope, gather_cos_sin

    interleave = bool(facts.lookup("attrs.interleave"))

    def rope(positions, q, k, cos_sin_cache):
        cos, sin = gather_cos_sin(cos_sin_cache, positions, interleave=interleave)
        return apply_rope(
            q,
            k,
            cos,
            sin,
            interleave=interleave,
            rotary_dim=cos_sin_cache.shape[-1],
        )

    return rope


def _aligned_precomputed(value, q):
    """Give precomputed cos/sin the broadcast axes of Q's head layout."""
    if value.ndim == q.ndim:
        return value
    if value.ndim > q.ndim:
        raise ValueError(
            f"precomputed cos/sin rank {value.ndim} exceeds Q rank {q.ndim}"
        )
    # Leading axes broadcast; the last added axis is the head axis.
    for _ in range(q.ndim - value.ndim - 1):
        value = value.unsqueeze(0)
    return value.unsqueeze(-2)


def _rotate_precomputed_single(value, cos, sin, interleave, rotary_dim):
    import torch

    from phyai.layers.rotary_embedding import rotate_half, _rotate_interleave

    fn = _rotate_interleave if interleave else rotate_half
    if rotary_dim < value.shape[-1]:
        rotated = (value[..., :rotary_dim] * cos) + (fn(value[..., :rotary_dim]) * sin)
        return torch.cat((rotated, value[..., rotary_dim:]), dim=-1)
    return (value * cos) + (fn(value) * sin)


def _precomputed_torch(q, k, cos, sin, interleave, rotary_dim):
    if q.dim() not in (3, 4) or q.dim() != k.dim():
        raise ValueError("precomputed RoPE expects matching rank-3 or rank-4 Q and K")
    if q.shape[:-2] != k.shape[:-2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("precomputed RoPE expects matching tokens and head dimensions")
    if q.device != k.device:
        raise ValueError("precomputed RoPE expects Q and K on the same device")
    if rotary_dim is None:
        rotary_dim = q.shape[-1]
    if rotary_dim <= 0 or rotary_dim > q.shape[-1] or rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even, and within head_dim")

    cos = _aligned_precomputed(cos, q).to(dtype=q.dtype, device=q.device)
    sin = _aligned_precomputed(sin, q).to(dtype=q.dtype, device=q.device)
    if cos.shape[-1] == q.shape[-1] and rotary_dim < q.shape[-1]:
        cos = cos[..., :rotary_dim]
        sin = sin[..., :rotary_dim]
    if cos.shape[-1] != rotary_dim or sin.shape[-1] != rotary_dim:
        raise ValueError("precomputed cos/sin width must match rotary_dim")

    return (
        _rotate_precomputed_single(q, cos, sin, interleave, rotary_dim),
        _rotate_precomputed_single(k, cos, sin, interleave, rotary_dim),
    )


def _precomputed_k_torch(k, cos, sin, interleave, rotary_dim):
    if k.dim() not in (3, 4):
        raise ValueError("precomputed K RoPE expects rank-3 or rank-4 K")
    if rotary_dim is None:
        rotary_dim = k.shape[-1]
    if rotary_dim <= 0 or rotary_dim > k.shape[-1] or rotary_dim % 2:
        raise ValueError("rotary_dim must be positive, even, and within head_dim")
    cos = _aligned_precomputed(cos, k).to(dtype=k.dtype, device=k.device)
    sin = _aligned_precomputed(sin, k).to(dtype=k.dtype, device=k.device)
    if cos.shape[-1] == k.shape[-1] and rotary_dim < k.shape[-1]:
        cos = cos[..., :rotary_dim]
        sin = sin[..., :rotary_dim]
    if cos.shape[-1] != rotary_dim or sin.shape[-1] != rotary_dim:
        raise ValueError("precomputed cos/sin width must match rotary_dim")
    return _rotate_precomputed_single(k, cos, sin, interleave, rotary_dim)


def _precomputed_reference(facts, params):
    interleave = bool(facts.lookup("attrs.interleave"))

    def rope(q, k, cos, sin, rotary_dim):
        return _precomputed_torch(q, k, cos, sin, interleave, rotary_dim)

    return rope


def _precomputed_k_reference(facts, params):
    interleave = bool(facts.lookup("attrs.interleave"))

    def rope_k(k, cos, sin, rotary_dim):
        return _precomputed_k_torch(k, cos, sin, interleave, rotary_dim)

    return rope_k


def _ascend_precomputed(facts, params):
    import torch
    import torch_npu

    interleave = bool(facts.lookup("attrs.interleave"))
    rotary_mode = "interleave" if interleave else "half"
    fallback = _precomputed_torch

    def rope(q, k, cos, sin, rotary_dim):
        original_cos, original_sin = cos, sin
        if (
            q.dim() not in (3, 4)
            or q.dim() != k.dim()
            or q.dtype != k.dtype
            or q.device != k.device
            or q.shape[:-2] != k.shape[:-2]
            or q.shape[-1] != k.shape[-1]
            or q.shape[-1] >= 896
            or q.shape[-1] % 2
            or rotary_dim is None
            or rotary_dim <= 0
            or rotary_dim > q.shape[-1]
            or rotary_dim % 2
        ):
            return fallback(q, k, original_cos, original_sin, interleave, rotary_dim)
        batch = 1 if q.dim() == 3 else q.shape[0]
        heads = max(q.shape[-2], k.shape[-2])
        if interleave:
            if batch * heads >= 1000:
                return fallback(
                    q, k, original_cos, original_sin, interleave, rotary_dim
                )
        elif batch >= 1000 or heads >= 1000:
            return fallback(q, k, original_cos, original_sin, interleave, rotary_dim)
        if q.dim() == 3:
            q4, k4 = q.unsqueeze(0), k.unsqueeze(0)
        else:
            q4, k4 = q, k
        if not q4.is_contiguous() or not k4.is_contiguous():
            return fallback(q, k, original_cos, original_sin, interleave, rotary_dim)
        try:
            cos = _aligned_precomputed(cos, q)
            sin = _aligned_precomputed(sin, q)
        except ValueError:
            return fallback(q, k, original_cos, original_sin, interleave, rotary_dim)
        if q.dim() == 3:
            cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
        if cos.shape[-1] == q.shape[-1] and rotary_dim < q.shape[-1]:
            cos = cos[..., :rotary_dim]
            sin = sin[..., :rotary_dim]
        if cos.shape[-1] != rotary_dim or sin.shape[-1] != rotary_dim:
            return fallback(q, k, original_cos, original_sin, interleave, rotary_dim)
        if (
            cos.shape[0] not in (1, batch)
            or sin.shape[0] not in (1, batch)
            or cos.shape[1] != q4.shape[1]
            or sin.shape[1] != q4.shape[1]
        ):
            return fallback(q, k, original_cos, original_sin, interleave, rotary_dim)
        q_heads, k_heads = q4.shape[2], k4.shape[2]
        for value in (cos, sin):
            if value.shape[-2] not in (1, q_heads):
                return fallback(
                    q, k, original_cos, original_sin, interleave, rotary_dim
                )
            if value.shape[-2] != 1 and q_heads != k_heads:
                return fallback(
                    q, k, original_cos, original_sin, interleave, rotary_dim
                )
            if value.shape[0] == 1 and batch > 1 and value.shape[-2] != 1:
                return fallback(
                    q, k, original_cos, original_sin, interleave, rotary_dim
                )
            if interleave and (value.shape[0] != 1 or value.shape[-2] != 1):
                return fallback(
                    q, k, original_cos, original_sin, interleave, rotary_dim
                )
        cos = cos.contiguous()
        sin = sin.contiguous()

        def apply(value):
            if rotary_dim < value.shape[-1]:
                rotated = torch_npu.npu_rotary_mul(
                    value[..., :rotary_dim].contiguous(),
                    cos,
                    sin,
                    rotary_mode,
                )
                return torch.cat((rotated, value[..., rotary_dim:]), dim=-1)
            return torch_npu.npu_rotary_mul(value, cos, sin, rotary_mode)

        q_out = apply(q4)
        k_out = apply(k4)
        if q.dim() == 3:
            return q_out.squeeze(0), k_out.squeeze(0)
        return q_out, k_out

    return rope


def _ascend_precomputed_k(facts, params):
    import torch
    import torch_npu

    interleave = bool(facts.lookup("attrs.interleave"))
    rotary_mode = "interleave" if interleave else "half"
    fallback = _precomputed_k_torch

    def rope_k(k, cos, sin, rotary_dim):
        original_cos, original_sin = cos, sin
        if (
            k.dim() not in (3, 4)
            or k.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or k.shape[-1] >= 896
            or k.shape[-1] % 2
            or rotary_dim is None
            or rotary_dim <= 0
            or rotary_dim > k.shape[-1]
            or rotary_dim % 2
        ):
            return fallback(
                k,
                original_cos,
                original_sin,
                interleave,
                rotary_dim,
            )
        batch = 1 if k.dim() == 3 else k.shape[0]
        heads = k.shape[-2]
        if interleave:
            if batch * heads >= 1000:
                return fallback(
                    k,
                    original_cos,
                    original_sin,
                    interleave,
                    rotary_dim,
                )
        elif batch >= 1000 or heads >= 1000:
            return fallback(
                k,
                original_cos,
                original_sin,
                interleave,
                rotary_dim,
            )
        k4 = k.unsqueeze(0) if k.dim() == 3 else k
        if not k4.is_contiguous():
            return fallback(
                k,
                original_cos,
                original_sin,
                interleave,
                rotary_dim,
            )
        try:
            cos = _aligned_precomputed(cos, k)
            sin = _aligned_precomputed(sin, k)
        except ValueError:
            return fallback(
                k,
                original_cos,
                original_sin,
                interleave,
                rotary_dim,
            )
        if k.dim() == 3:
            cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
        if cos.shape[-1] == k.shape[-1] and rotary_dim < k.shape[-1]:
            cos = cos[..., :rotary_dim]
            sin = sin[..., :rotary_dim]
        if cos.shape[-1] != rotary_dim or sin.shape[-1] != rotary_dim:
            return fallback(
                k,
                original_cos,
                original_sin,
                interleave,
                rotary_dim,
            )
        if (
            cos.shape[0] not in (1, batch)
            or sin.shape[0] not in (1, batch)
            or cos.shape[1] != k4.shape[1]
            or sin.shape[1] != k4.shape[1]
        ):
            return fallback(
                k,
                original_cos,
                original_sin,
                interleave,
                rotary_dim,
            )
        for value in (cos, sin):
            if value.shape[-2] not in (1, heads):
                return fallback(
                    k,
                    original_cos,
                    original_sin,
                    interleave,
                    rotary_dim,
                )
            if interleave and (value.shape[0] != 1 or value.shape[-2] != 1):
                return fallback(
                    k,
                    original_cos,
                    original_sin,
                    interleave,
                    rotary_dim,
                )
            if value.shape[0] == 1 and batch > 1 and value.shape[-2] != 1:
                return fallback(
                    k,
                    original_cos,
                    original_sin,
                    interleave,
                    rotary_dim,
                )
        cos = cos.contiguous()
        sin = sin.contiguous()
        if rotary_dim < k4.shape[-1]:
            rotated = torch_npu.npu_rotary_mul(
                k4[..., :rotary_dim].contiguous(),
                cos,
                sin,
                rotary_mode,
            )
            out = torch.cat((rotated, k4[..., rotary_dim:]), dim=-1)
        else:
            out = torch_npu.npu_rotary_mul(k4, cos, sin, rotary_mode)
        return out.squeeze(0) if k.dim() == 3 else out

    return rope_k


def register(catalog: Catalog) -> None:
    catalog.register_op(ROPE)
    catalog.register_op(ROPE_PRECOMPUTED)
    catalog.register_op(ROPE_PRECOMPUTED_K)
    catalog.register_many(
        (
            Impl(
                kernel_id="flashinfer.rope",
                op="rope",
                priority=Priority.OPTIMIZED + 2,
                when=FLASHINFER_ROPE,
                prepare=_flashinfer,
                metadata={"package": "flashinfer"},
            ),
            Impl(
                kernel_id="aiter.rope",
                op="rope",
                priority=Priority.OPTIMIZED + 2,
                when=AITER_ROPE,
                prepare=_aiter,
                metadata={"package": "aiter"},
            ),
            Impl(
                kernel_id="phyai_kernel.rope",
                op="rope",
                priority=Priority.OPTIMIZED,
                when=all_of(
                    device.vendor == "metax",
                    lib.has("phyai_kernel"),
                    dtype.input.in_({"bf16", "fp16"}),
                    shape.head_dim > 0,
                    shape.head_dim % 2 == 0,
                    shape.rotary_dim == shape.head_dim,
                ),
                prepare=_triton_rounded,
                metadata={"package": "phyai-kernel"},
            ),
            Impl(
                kernel_id="iluvatar.rope",
                op="rope",
                priority=Priority.OPTIMIZED + 2,
                when=ILUVATAR_ROPE,
                prepare=_iluvatar,
                metadata={"package": "iluvatar"},
            ),
            Impl(
                kernel_id="ascend.rope",
                op="rope",
                priority=Priority.OPTIMIZED + 2,
                when=ASCEND_ROPE,
                prepare=_ascend,
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="eager.rope",
                op="rope",
                priority=Priority.REFERENCE,
                reference=True,
                when=attrs.rope_type.is_set(),
                prepare=_eager,
                metadata={"package": "torch", "note": "eager reference"},
            ),
            Impl(
                kernel_id="ascend.rope_precomputed",
                op="rope_precomputed",
                priority=Priority.OPTIMIZED + 2,
                when=ASCEND_ROPE_PRECOMPUTED,
                prepare=_ascend_precomputed,
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="torch.rope_precomputed",
                op="rope_precomputed",
                priority=Priority.REFERENCE,
                reference=True,
                when=all_of(
                    dtype.input.is_set(),
                    dtype.cos.is_set(),
                    dtype.sin.is_set(),
                ),
                prepare=_precomputed_reference,
                metadata={"package": "torch", "note": "eager reference"},
            ),
            Impl(
                kernel_id="ascend.rope_precomputed_k",
                op="rope_precomputed_k",
                priority=Priority.OPTIMIZED + 2,
                when=ASCEND_ROPE_PRECOMPUTED_K,
                prepare=_ascend_precomputed_k,
                metadata={"package": "torch_npu"},
            ),
            Impl(
                kernel_id="torch.rope_precomputed_k",
                op="rope_precomputed_k",
                priority=Priority.REFERENCE,
                reference=True,
                when=all_of(
                    dtype.input.is_set(),
                    dtype.cos.is_set(),
                    dtype.sin.is_set(),
                ),
                prepare=_precomputed_k_reference,
                metadata={"package": "torch", "note": "eager reference"},
            ),
        )
    )


__all__ = ["ROPE", "register"]
