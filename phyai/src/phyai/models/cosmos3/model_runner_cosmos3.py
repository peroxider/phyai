"""Cosmos3 T2V/T2AV model runner"""

from __future__ import annotations

from functools import partial
from typing import Any
from collections import OrderedDict
from dataclasses import replace

import torch

from phyai.device import supports_graph
from phyai.kernel.device import probe_device
from phyai.utils import get_logger
from phyai.utils.profile import event_scope
from phyai.runtime import runtime_versions
from phyai.runtime.model_runner import ModelRunner
from phyai.layers.attention.nocache.base import AttnCtx
from phyai.parallel.sequence import SequenceShard
from phyai.models.cosmos3.modeling_cosmos3 import (
    Cosmos3Condition,
    Cosmos3Transformer,
    Cosmos3GenDecoderLayer,
    Cosmos3UndDecoderLayer,
    Cosmos3AttentionPreparation,
    RoPECache,
)
from phyai.models.cosmos3.model_runner_graph_cosmos3 import Cosmos3CudaGraphRunner
from phyai.models.cosmos3.model_runner_fusion_cosmos3 import Cosmos3AttentionFusion
from phyai.models.cosmos3.model_runner_attention_cosmos3 import (
    Cosmos3AttentionContexts,
)

logger = get_logger(__name__)


class Cosmos3ExecutionInfo:
    """Share runtime provenance across denoisers while keeping receipts independent."""

    def __init__(self, transformer: Cosmos3Transformer, device: torch.device):
        self.transformer = transformer
        self.device = device
        self._versions: dict[str, str | None] | None = None

    def receipt(self, cfg_size: int) -> dict[str, object]:
        profile = probe_device(self.device)
        if self._versions is None:
            self._versions = runtime_versions(self.device)
        return {
            "profile": {"vendor": profile.vendor, "arch": profile.arch},
            "runtime_versions": dict(self._versions),
            "parallel": {
                "tp": self.transformer.tp_size,
                "cp": self.transformer.cp_size,
                "sp": self.transformer.sequence_parallel,
                "cfg": cfg_size,
            },
        }


class Cosmos3T2VRunner(ModelRunner):
    """Owns the per-branch UND condition memo; runs one transformer step per branch.

    ``use_fused_rope`` fuses GEN RoPE and UND/GEN KV concatenation during CUDA
    graph execution. CPU and eager execution retain the original operations.
    """

    def __init__(
        self,
        transformer: Cosmos3Transformer,
        *,
        device: torch.device | str | None = None,
        use_cuda_graph: bool = False,
        cache_conditions: bool = True,
        use_fused_rope: bool = True,
        torch_compile: bool = False,
        compile_kwargs: dict | None = None,
    ) -> None:
        self.transformer = transformer
        if device is None:
            device = next(transformer.parameters()).device
        self.device = torch.device(device)
        self.cache_conditions = cache_conditions
        # Dense condition per CFG branch (keyed "cond"/"uncond"); not a KVCachePool.
        self._conditions: dict[str, Cosmos3Condition] = {}
        self._condition_specs: dict[str, tuple] = {}
        self._condition_revisions: dict[str, int] = {}
        self._next_condition_revision = 0
        self._rope_cache: RoPECache = {}
        self._embedding_times: torch.Tensor | None = None
        self._time_embeddings: torch.Tensor | None = None
        self.execution = Cosmos3ExecutionInfo(transformer, self.device)
        self.graph_replays = 0
        self.graph_bucket: dict[str, Any] | None = None
        self._condition_cache: OrderedDict[tuple, tuple[Cosmos3Condition, int]] = (
            OrderedDict()
        )
        self.use_cuda_graph = bool(use_cuda_graph)
        self._attention_fusion = Cosmos3AttentionFusion(enabled=use_fused_rope)
        self._graphs: OrderedDict[str, Cosmos3CudaGraphRunner] = OrderedDict()
        self._attention_contexts: OrderedDict[str, Cosmos3AttentionContexts] = (
            OrderedDict()
        )
        # Optional regional torch.compile of the repeated decoder blocks, applied in
        # setup(); CUDA graphs are captured lazily after encoding each condition.
        self._torch_compile = bool(torch_compile)
        self._compile_kwargs = compile_kwargs

    def setup(self) -> None:
        """Optionally regional-``torch.compile`` the repeated decoder blocks."""
        self.invalidate_cache()
        if not self._torch_compile:
            return
        kwargs = (
            {"dynamic": True}
            if self._compile_kwargs is None
            else dict(self._compile_kwargs)
        )
        compiled = 0
        try:
            for module in self.transformer.modules():
                if isinstance(module, (Cosmos3GenDecoderLayer, Cosmos3UndDecoderLayer)):
                    module.compile(**kwargs)
                    compiled += 1
        except Exception as exc:  # pragma: no cover - compile is best-effort
            logger.warning_rank0(
                "Cosmos3T2VRunner: torch.compile failed (%s); using eager.", exc
            )
            return
        logger.info_rank0(
            "Cosmos3T2VRunner: regional torch.compile applied to %d decoder "
            "blocks (%s).",
            compiled,
            kwargs,
        )

    def reset(self) -> None:
        """Clear active branches while retaining bounded condition and graph caches.

        Call once at the start of every request, including when a new prompt has
        the same token count as the previous prompt.
        """
        self._conditions.clear()
        self._condition_specs.clear()
        self._condition_revisions.clear()
        self.graph_bucket = None
        self.graph_replays = 0

    def close(self) -> None:
        self.invalidate_cache()

    def execution_receipt(self, cfg_size: int) -> dict[str, object]:
        """Report the mesh and runtime stack, including eager graph fallback."""
        return {
            **self.execution.receipt(cfg_size),
            "graph_bucket": self.graph_bucket,
            "graph_replays": self.graph_replays,
        }

    def invalidate_cache(self) -> None:
        """Release all cached state after replacing weights, config, or model device."""
        self.reset()
        self._condition_cache.clear()
        self._rope_cache.clear()
        self._embedding_times = None
        self._time_embeddings = None
        for graph in self._graphs.values():
            graph.reset()
        self._graphs.clear()
        for contexts in self._attention_contexts.values():
            contexts.reset()
        self._attention_contexts.clear()
        self._attention_fusion.reset()

    @torch.no_grad()
    def prepare_times(
        self, timesteps: torch.Tensor, batch: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """Embed one immutable solver grid and broadcast over candidate rows."""
        if (
            timesteps is not self._embedding_times
            or self._time_embeddings is None
            or self._time_embeddings.dtype != dtype
        ):
            model = self.transformer
            values = timesteps.to(dtype) * model.timestep_scale
            self._time_embeddings = model.time_embedder(values).to(dtype)
            self._embedding_times = timesteps
        return self._time_embeddings[:, None, :].expand(-1, batch, -1)

    def condition(
        self,
        branch: str,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        video_shape: tuple[int, int, int],
        fps: float | None = None,
        *,
        action_len: int = 0,
        sound_len: int = 0,
        sound_fps: float | None = None,
        batch_size: int | None = None,
        prepared: Cosmos3Condition | None = None,
    ) -> Cosmos3Condition:
        """Return ``branch``'s UND condition, encoding it via the transformer on first use.

        The first call for each request compares text contents against at most two
        previous conditions. Later denoise steps use the active branch without a
        host synchronization. Returned condition tensors must be treated as immutable.
        """
        spec = (
            video_shape,
            fps,
            action_len,
            sound_len,
            sound_fps,
            Cosmos3CudaGraphRunner.tensor_signature(
                {"text_ids": text_ids, "text_mask": text_mask}
            ),
        )
        batch = text_ids.shape[0] if batch_size is None else batch_size
        active_spec = (spec, batch)
        cond = self._conditions.get(branch)
        if cond is None or self._condition_specs.get(branch) != active_spec:
            if text_ids.shape[0] not in (1, batch) or text_mask.shape != text_ids.shape:
                raise ValueError(
                    "Prompt batch must be shared or match the latent batch"
                )
            # Lookup before transfer. A CPU prompt hit needs no accelerator copies.
            key = None
            mask = text_mask.detach().cpu()
            if self.cache_conditions and prepared is None:
                parameter = next(self.transformer.parameters())
                key = (
                    spec,
                    parameter.dtype,
                    parameter.device,
                    self.transformer.config,
                    tuple(text_ids.detach().cpu().reshape(-1).tolist()),
                    tuple(mask.reshape(-1).tolist()),
                )
            entry = self._condition_cache.get(key) if key is not None else None
            if prepared is not None:
                cond = prepared
                self._next_condition_revision += 1
                revision = self._next_condition_revision
            elif entry is None:
                with event_scope("cosmos3.prompt_encode"):
                    cond = self.transformer.encode_condition(
                        text_ids.to(self.device),
                        mask,
                        video_shape,
                        fps,
                        action_len=action_len,
                        sound_len=sound_len,
                        sound_fps=sound_fps,
                        rope_cache=self._rope_cache if self.cache_conditions else None,
                    )
                self._next_condition_revision += 1
                revision = self._next_condition_revision
                if key is not None:
                    self._condition_cache[key] = (cond, revision)
                    if len(self._condition_cache) > 2:
                        self._condition_cache.popitem(last=False)
            else:
                cond, revision = entry
                self._condition_cache.move_to_end(key)
            if batch != text_ids.shape[0]:
                # Expand only the read-only prefix. Each candidate owns its DiT state.
                def share(tensor: torch.Tensor) -> torch.Tensor:
                    return tensor.expand(batch, *tensor.shape[1:])

                cos, sin = cond.freqs_gen
                cond = replace(
                    cond,
                    cached_kv=[(share(k), share(v)) for k, v in cond.cached_kv],
                    freqs_gen=(share(cos), share(sin)),
                )
            self._conditions[branch] = cond
            self._condition_specs[branch] = active_spec
            self._condition_revisions[branch] = revision
        return cond

    def _graph_forward(
        self,
        *,
        video_shape: tuple[int, int, int],
        action_len: int,
        sound_len: int,
        num_layers: int,
        attention_contexts: tuple[AttnCtx, ...] | None,
        attention_preparation: Cosmos3AttentionPreparation | None,
        video_shard: SequenceShard | None = None,
        **inputs: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        condition = Cosmos3Condition(
            cached_kv=[
                (inputs[f"key_{index}"], inputs[f"value_{index}"])
                for index in range(num_layers)
            ],
            freqs_gen=(inputs["freqs_cos"], inputs["freqs_sin"]),
            video_shape=video_shape,
            action_len=action_len,
            sound_len=sound_len,
            attention_contexts=attention_contexts,
            attention_preparation=attention_preparation,
            video_shard=video_shard,
        )
        return self.transformer(
            inputs["hidden_states"],
            inputs["timestep"],
            condition,
            time_embedding=inputs.get("time_embedding"),
            noisy_frame_mask=inputs.get("noisy_frame_mask"),
            action_latents=inputs.get("action_latents"),
            action_domain_id=inputs.get("action_domain_id"),
            action_noisy_mask=inputs.get("action_noisy_mask"),
            sound_latents=inputs.get("sound_latents"),
            sound_noisy_mask=inputs.get("sound_noisy_mask"),
        )

    @torch.no_grad()
    def forward(
        self,
        branch: str,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        *,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        video_shape: tuple[int, int, int],
        fps: float | None = None,
        time_embedding: torch.Tensor | None = None,
        noisy_frame_mask: torch.Tensor | None = None,
        action_latents: torch.Tensor | None = None,
        action_domain_id: torch.Tensor | int | None = None,
        action_noisy_mask: torch.Tensor | None = None,
        sound_latents: torch.Tensor | None = None,
        sound_noisy_mask: torch.Tensor | None = None,
        sound_fps: float | None = None,
        action_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """One transformer forward for ``branch``, reusing its cached UND condition.

        Returns the video velocity, or ``(video_velocity, aux_velocity)`` when an
        action / sound stream is supplied (see
        :meth:`Cosmos3Transformer.forward`). The auxiliary token lengths are derived
        from the latents so the condition's GEN positions match.
        """
        if action_only and action_latents is None:
            raise ValueError("Action-only output requires action latents")
        action_len = action_latents.shape[1] if action_latents is not None else 0
        sound_len = sound_latents.shape[1] if sound_latents is not None else 0
        cond = self.condition(
            branch,
            text_ids,
            text_mask,
            video_shape,
            fps,
            action_len=action_len,
            sound_len=sound_len,
            sound_fps=sound_fps,
            batch_size=hidden_states.shape[0],
        )
        # CP has rank-local query lengths; its all-gathers are captured by the
        # graph. SP keeps collectives inside each block and remains eager.
        local_sequence = (
            self.transformer.cp_size > 1 or self.transformer.sequence_parallel
        )
        # Batched FlashInfer contexts share mutable wrapper plans. Keep that
        # path eager until each graph can own an independent batched plan.
        use_cuda_graph = (
            self.use_cuda_graph
            and not self.transformer.sequence_parallel
            and supports_graph(hidden_states.device)
            and hidden_states.shape[0] == 1
        )
        attention_key = None
        attention_preparation = (
            None
            if local_sequence
            else self._attention_fusion.prepare(
                device=hidden_states.device, use_cuda_graph=use_cuda_graph
            )
        )
        if attention_preparation is not None:
            cond = replace(cond, attention_preparation=attention_preparation)
        if not local_sequence and hidden_states.shape[0] == 1:
            contexts = self._attention_contexts.get(branch)
            if contexts is None:
                if len(self._attention_contexts) >= 2:
                    self._attention_contexts.popitem(last=False)
                contexts = Cosmos3AttentionContexts()
                self._attention_contexts[branch] = contexts
            else:
                self._attention_contexts.move_to_end(branch)
            prepared = contexts.prepare(
                self.transformer.gen_layers,
                batch_size=1,
                query_tokens=cond.freqs_gen[0].shape[1],
                text_tokens=cond.cached_kv[0][0].shape[1],
                dtype=cond.cached_kv[0][0].dtype,
                device=hidden_states.device,
                use_cuda_graph=use_cuda_graph,
            )
            cond = replace(cond, attention_contexts=prepared)
            attention_key = (contexts.signature, contexts.revision)
        if use_cuda_graph:
            if isinstance(action_domain_id, int):
                action_domain_id = torch.full(
                    (1,),
                    action_domain_id,
                    device=hidden_states.device,
                    dtype=torch.long,
                )
            graph = self._graphs.get(branch)
            if graph is None:
                if len(self._graphs) >= 2:
                    _, previous = self._graphs.popitem(last=False)
                    previous.reset()
                graph = Cosmos3CudaGraphRunner()
                self._graphs[branch] = graph
            else:
                self._graphs.move_to_end(branch)
            inputs = {"hidden_states": hidden_states, "timestep": timestep}
            for name, tensor in (
                ("time_embedding", time_embedding),
                ("noisy_frame_mask", noisy_frame_mask),
                ("action_latents", action_latents),
                ("action_domain_id", action_domain_id),
                ("action_noisy_mask", action_noisy_mask),
                ("sound_latents", sound_latents),
                ("sound_noisy_mask", sound_noisy_mask),
            ):
                if tensor is not None:
                    inputs[name] = tensor
            constants = {
                "freqs_cos": cond.freqs_gen[0],
                "freqs_sin": cond.freqs_gen[1],
            }
            for index, (key, value) in enumerate(cond.cached_kv):
                constants[f"key_{index}"] = key
                constants[f"value_{index}"] = value
            forward = partial(
                self._graph_forward,
                video_shape=cond.video_shape,
                action_len=cond.action_len,
                sound_len=cond.sound_len,
                num_layers=len(cond.cached_kv),
                attention_contexts=cond.attention_contexts,
                attention_preparation=cond.attention_preparation,
                video_shard=cond.video_shard,
            )
            before = graph.num_replays
            output = graph.forward(
                forward,
                inputs,
                static_inputs=constants,
                static_key=self._condition_revisions[branch],
                graph_key=(
                    cond.video_shape,
                    cond.action_len,
                    cond.sound_len,
                    attention_key,
                    attention_preparation,
                    cond.video_shard,
                ),
            )
            if graph.num_replays > before:
                self.graph_replays += graph.num_replays - before
                if self.graph_bucket is None:
                    self.graph_bucket = {
                        "batch": hidden_states.shape[0],
                        "video_shape": list(cond.video_shape),
                        "action_len": action_len,
                        "sound_len": sound_len,
                        "dtype": str(hidden_states.dtype),
                        "text_tokens": {},
                    }
                self.graph_bucket["text_tokens"][branch] = cond.cached_kv[0][0].shape[1]
            # UniPC keeps previous velocities; subsequent graph replays must not
            # overwrite these tensors or the other CFG branch's output.
            if action_only:
                # Reuse the joint graph without capturing a second terminal bucket.
                return output[1].clone()
            if isinstance(output, tuple):
                return tuple(tensor.clone() for tensor in output)
            return output.clone()
        return self.transformer(
            hidden_states,
            timestep,
            cond,
            time_embedding=time_embedding,
            noisy_frame_mask=noisy_frame_mask,
            action_latents=action_latents,
            action_domain_id=action_domain_id,
            action_noisy_mask=action_noisy_mask,
            sound_latents=sound_latents,
            sound_noisy_mask=sound_noisy_mask,
            action_only=action_only,
        )


__all__ = ["Cosmos3ExecutionInfo", "Cosmos3T2VRunner"]
