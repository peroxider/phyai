# 相对上游的新增特性

本文档记录当前仓库相对于上游 [mingti-org/phyai](https://github.com/mingti-org/phyai) 的新增与扩展能力，供协作和维护时快速了解本 fork 的范围。

- 上游仓库：<https://github.com/mingti-org/phyai>
- 当前 `origin`：<https://github.com/peroxider/phyai>
- 对比基线：`6a392a5`（`upstream/main`，`feat(model): Support fast wam and star wam (#126)`）
- 当前分支：`dev/ascend`（特性代码快照 `f2df7a4`）
- 对比范围：`git log upstream/main..f2df7a4` 共 34 个提交，123 个文件（+19333 / -922）；本文档自身不计入该统计
- 更新日期：2026-12-26

使用细节以 `docs/` 中对应页面为准；本文档只做特性索引和边界说明。

## 能力总览

| 领域 | 新增能力 | 主要入口 | 对应提交 |
| --- | --- | --- | --- |
| Ascend NPU | 设备注册、HCCL、18 个原生 kernel 行、架构探测与 950 gate、推理 attention、residual-chain 融合、CPU fallback 检查、真机验证脚本 | `phyai.device`、`HcclBackend`、18 个 `ascend.*` 行、`AscendAttentionBackend`、`scripts/test_ascend.sh` | `fe276cd`、`47a876b`、`9ad0586`、`7122e90`、`0b21cf5`、`28a5eff` |
| 运行时与并行 | `runtime_versions`、设备 `profile`、eager collective 直调、Gloo dim-0 tensor 集合通信、engine 默认 dtype 作用域、policy command 校验与 claim 分离、collective 零拷贝 gather | `phyai.runtime.versions`、`phyai.parallel.ops`、`GlooBackend`、`phyai.utils.torch_setup` | `d4f1b9d`、`eba45c5`、`4def46a`、`181392f`、`8a8c709`、`816149d` |
| Cosmos3 生成 | 流式/批量 VAE 解码、参考噪声注入、UniPC 预计算、CP/SP、Ascend 执行路径、CP 本地 patch/RoPE、prompt 打包、GEN MLP chunk、staged FP32 time embedding | `Cosmos3Args`、`Cosmos3T2VRequest`、`SequenceShard` | `84cbe8d`、`fa0e611`、`0b21cf5`、`0a1f5fa`、`f368eab`、`53d4281`、`e71f726` |
| Cosmos3 策略 / RL | policy pair、多候选动作、`rollout_step`、prefix handoff、权重更新与恢复、condition cache、首帧编码、rank agreement、action-only、partial updates | `Cosmos3PolicyArgs`、`Cosmos3ActionRequest`、`Cosmos3PolicyEntry`、`Engine.accept_policy_pair` | `84cbe8d`、`4fbf349`、`ddaaca4`、`0b21cf5`、`cfdc0d1`、`d47228f`、`f2df7a4` |
| LingBot V2 | 归一化层走 kernel catalog、`WeightedAdaRMSNorm`、混合精度 fallback、可选 Triton 导入 | `WeightedAdaRMSNorm`、`LingBotV2RMSNorm`、`LingBotV2LayerNorm` | `68aabb2` |
| 调度与服务 | deadline 调度、微批、replica 隔离与重建、小 CPU tensor 内联传输、dispatch 前取消/过期检查、`min_execution_s`、`prefer_full_batches`、队列隔离、RTC phase | `SchedulingConfig`、`Engine.submit`、`DeploymentConfig.local` | `ddaaca4`、`0a85340`、`181392f` |
| 基准测试 | 12 个 Cosmos3 / HCCL 基准脚本；provenance、质量、denoise、receipt、RTC、rotary storage、weight-update 指标 | `benchmark/`、`benchmark/cosmos3_policy/` | `032216e`、`fe276cd`、`4def46a`、`c51a93c` |
| 脚本、示例与文档 | Ascend 检查、staged 检查、短主机名 launcher、Cosmos3 examples、双语文档、安装 provenance 与 RLinf 指纹 | `scripts/`、`examples/cosmos3/`、`docs/` | `28a5eff`、`a01564b`、`97adc57`、`8a741a4`、`69f1b37`、`3913b4f` |

表中提交号对应第 11 节的提交记录。

## 1. Ascend NPU 后端

### 设备、架构探测与通信

- `phyai/device.py` 在检测到 `torch_npu` 时自动注册 `npu` 设备后端，分布式后端为 `hccl`，存在 `NPUGraph` 时启用图捕获支持。
- `phyai/kernel/device.py` 通过 `torch_npu.npu.get_device_name()` 读取 NPU 产品名，并映射为 canonical architecture：`ascend950dt`、`ascend950pr`、`ascend950`、`ascend910c`（`910_93`）、`ascend910b`、`ascend910`、`ascend310p`、`ascend310`。`profile: {vendor, arch}` 会写入 Ascend 检查报告、HCCL 行、Cosmos3 execution receipt，以及生成、离线、策略和 prefix 基准报告。
- `phyai/parallel/backends/torch_dist.py` 将 NCCL 实现抽象为共享的 tensor collective 后端，并新增 `HcclBackend`；`phyai/parallel/dist.py` 支持 `hccl`，并校验 HCCL 集合通信必须使用 NPU tensor。
- `reject_npu_cpu_fallback` 上下文管理器把 PyTorch dispatch 层的 CPU fallback 警告提升为错误，用于独立验证 worker 和 `benchmark/bench_hccl.py`。该检查只覆盖可见的 PyTorch dispatch 警告，无法发现厂商内部的静默搬运。
- NPU 多 rank 检查使用 `scripts/run_torch_distributed.py` 启动，避免本地反向 DNS 查询阻塞。`HCCL_SOCKET_IFNAME` 需要设置为可路由网卡；`lo` 会导致 placement probe 或 all_reduce 失败。`GLOO_SOCKET_IFNAME=lo` 可以正常使用。
- `scripts/test_ascend.sh` 的 NPU 分支固定安装 `torch_npu==2.11.0.post4`；base `2.11.0` 会导致 staged Cosmos3 的跨 stream 图捕获失败。

### 原生 kernel 行

当前共有 18 个 Ascend 生产行，按类别如下：

```text
Norm:      ascend.rmsnorm, ascend.rmsnorm_add, ascend.layernorm,
           ascend.adarmsnorm, ascend.weighted_adarmsnorm,
           ascend.rmsnorm_silu_mul, ascend.rmsnorm_cast_affine,
           ascend.layernorm_gated_residual, ascend.layernorm_modulate
Activation: ascend.activation.silu_and_mul, ascend.activation.silu,
            ascend.activation.gelu_and_mul, ascend.activation.gelu_tanh_and_mul
RoPE:      ascend.rope, ascend.rope_precomputed,
           ascend.rope_precomputed_k, ascend.qk_rmsnorm_rope
Attention: ascend.attention
```

- 能力探测只检查已经导入的 `torch_npu` 模块中的算子，避免 selector 触发第二个厂商 runtime。`phyai-kernel/phyai_kernel/__init__.py` 将 Triton 导出改为按需加载，使没有 Triton 的主机也能完成 kernel catalog 发现。
- `ascend.attention` 使用 `npu_fused_infer_attention_score`，支持 padded self-attention 和 dense cross-attention。开启梯度时，`AscendAttentionBackend` 会转到可微的 SDPA 路径，因为融合推理算子没有 backward；训练用的 `npu_fusion_attention` 不再作为 fallback。causal attention 在每序列 2048 token 以内使用显式 mask，超过时使用算子 right-down causal mode 和共享的 2048×2048 优化 mask；验证脚本覆盖 2049-token 的 `gqa_long_causal` 路径。
- `ascend.rmsnorm_add` 使用 `npu_add_rms_norm_v2`，把 normalized 输出和 residual sum 原地写回两个输入。该行只对 `ascend950dt`、`ascend950pr`、`ascend950` 启用，910B/910C 会回退到 Torch reference。训练路径通过 `npu_add_rms_norm_v2_functional` 和 `npu_rms_norm_backward` 保持可微；缺少内部算子或输入超出契约时使用 out-of-place Torch fallback。
- `ascend.rope_precomputed` 和 `ascend.rope_precomputed_k` 分别承载生成器的逐层 mRoPE 和最终 UND 层的 K-only 旋转，使用 `npu_rotary_mul`，避免 paired row 的重复 K 计算。
- `ascend.qk_rmsnorm_rope` 对 Q/K 全宽做 native RMSNorm reduction，再在 PyTorch 中完成 cast、affine 和 FP32 rotary；开启梯度时回退到 reference decomposition。
- `ascend.adarmsnorm`、`ascend.weighted_adarmsnorm`、`ascend.rmsnorm_silu_mul`、`ascend.rmsnorm_cast_affine`、`ascend.layernorm_gated_residual`、`ascend.layernorm_modulate` 均以 native reduction 为主，调制、门控和 cast 留在 PyTorch 中；开启梯度时回退到 reference decomposition。`ascend.rmsnorm_silu_mul` 的 SiLU 使用 PyTorch `F.silu`，最终乘法也在 PyTorch 中完成。
- `ascend.layernorm_modulate`、`ascend.layernorm_gated_residual`、`ascend.rmsnorm_cast_affine` 用于 VPP2 归一化融合；LingBot V2 的 cast-before-affine RMSNorm、vision LayerNorm 和 weighted AdaRMSNorm 也走对应行。
- 已废弃的 `npu_silu` 和 `npu_layer_norm_eval` 探测被移除，因为新版软件栈不再 dispatch 它们。

### Cosmos3 在 Ascend 上的执行

- NPU 上生成器使用 `ascend.rope_precomputed` 和融合 residual RMSNorm；注意力 residual add 会融合进 post-attention RMSNorm。
- UND 和 GEN decoder 层形成 residual chain：每层 MLP residual add 融合进下一层输入 RMSNorm，最终 MLP add 融合进 `norm_moe_gen`。最终 UND 层只计算 K/V，跳过未使用的 post-attention norm、MLP 和 attention 输出路径；`QKVParallelLinear.forward_kv` 只投影 fused QKV 权重的 K/V 后缀。
- Ascend CP 会 gather 完整 K/V view，并复用模型已配置的 Attention layer；`Cosmos3Context.attend` 的 NPU 直接调用回退到 SDPA。CP 的 all-gather 可由 graph 捕获；SP 仍在每个 block 内做 collective，保持 eager。
- UniPC 的小型线性系统使用设备端 `solve_small_linear`（带部分主元的高斯消元），避免触发 `aten::_linalg_solve_ex` 的 CPU linalg fallback。
- `Cosmos3StagedScheduler` 在计时时同步所选设备并清理缓存；VAE 和 DiT stage 在启用 graph 时使用设备 graph backend。
- 上述路径在 950DT 真机上已有验证记录，详见第 10 节。

### 验证脚本与 CI

- `scripts/test_ascend.sh [cpu|npu]`：在 `.cache` 下创建独立环境，输出 JSON 报告和日志。CPU 分支运行 450+ 项合约测试、Cosmos3 CPU 检查、staged CPU 检查、kernel 检查、2-rank Gloo 序列检查和 Gloo benchmark smoke；NPU 分支运行安装检查、kernel、Cosmos3、staged、序列和 HCCL 检查。
- `scripts/check_ascend.py`：检查 18 个 Ascend 行、GEMM、GQA causal/non-causal、2049-token causal attention、图重放、`profile` 和 `versions`。
- `scripts/check_ascend_cosmos3.py`：用合成两层 Cosmos3 模型检查 VAE 编解码、causal prompt attention、视频生成和联合动作预测；NPU 模式还会用两组输入重放联合图，并检查解码视频的帧数和重复帧。解码视频相对 L2 门限为 0.05。
- `scripts/check_ascend_staged.py`：用合成单层 Cosmos3 staged entry 检查 VLM prefill 和 denoise 请求，验证 shape、device、有限性和 `graph_captures`。staged VLM 路径会显式把 text mask 移到 CPU，因此该脚本不套 `RequireDevice`。
- `scripts/check_ascend_install.py`：校验 worker 解释器、editable 安装和 rollout 调用签名；记录当前 checkout 或 `--rlinf-root` 的 Git revision、dirty 状态、Python 源码指纹和关键文件摘要；可用 `--baseline-wheel` 在独立解释器中对比 baseline wheel。
- `scripts/check_ascend_sequence.py`：检查序列 padding、K/V 交换、TP 组隔离和 `verified_ranks`。
- `scripts/run_torch_distributed.py`：短主机名 launcher，替代直接 `torchrun` 以避免 FQDN 解析阻塞。
- `.github/workflows/ascend.yml` 在 `ubuntu-latest` 上运行 `bash scripts/test_ascend.sh cpu`，保存 CPU 合约报告。

```bash
# CPU 合约检查
bash scripts/test_ascend.sh cpu

# 目标 NPU 机器上的完整检查（需要 CANN、uv、Python 3.12 和 8 张可用 NPU）
bash scripts/test_ascend.sh npu
```

## 2. 运行时软件栈与并行通信

### 运行时版本与设备 profile

- `phyai/runtime/versions.py` 新增 `runtime_versions(device)`：非 NPU 目标只返回 `torch`；NPU 目标还会返回 `torch_npu`、`CANN`、`HCCL`、`DRIVER`、`OPP`。缺失组件或查询失败时保留显式 `None`，不会省略字段。
- Cosmos3 生成和策略的 execution receipt 会缓存并重复实际软件栈，字段名为 `runtime_versions`；Ascend 检查报告使用 `versions`。
- 生成、离线、策略、goodput、CP 和 scaling 基准报告记录同一软件栈；goodput、CP 和 scaling 在比较前要求 device、`profile`、torch 版本和 `runtime_versions` 一致。HCCL 行记录 `torch` 和 `runtime_versions`。
- `profile` 为 `{vendor, arch}`，例如 `{"vendor": "ascend", "arch": "ascend950dt"}` 或 `{"vendor": "ascend", "arch": "ascend910b"}`，用于把 910B 兼容运行和 950DT 运行分开报告。

### Engine 默认 dtype 与依赖导入

- `phyai/utils/torch_setup.py` 新增 `engine_default_dtype`：把 torch default dtype 作用域绑定到存活 engine，处理乱序关闭、setup 失败和外部调用方修改 default dtype。`EngineCore` 的启动回滚覆盖 kernel 初始化和 entry 构造，插件清理覆盖 finalization；不改变 grad mode 策略，也不让并发 engine 使用彼此独立的 dtype。
- `phyai/layers/axial_rotary_embedding.py` 将 `phyai_kernel.triton.rotary_embedding` 的 import 移入 CUDA 分支，使 CPU 路径不再触发 Triton import；对应测试在 CPU 和 CUDA 上运行。
- `phyai/runtime/policy_pair.py` 的 `PolicyPairGate.validate` 从 `claim` 拆出，使多 rank replica 能在消费 command sequence 之前先交换请求元数据摘要。

### 集合通信

- `phyai/parallel/ops.py` 的 `all_reduce`、`all_gather`、`reduce_scatter` 在 eager 模式下直接调用实现，跳过 `torch.library.custom_op` 包装；图捕获和编译仍走 custom-op 路径，out-of-place API 语义不变。
- `all_gather` 的非零维度路径直接写入调用方 buffer；collective 执行传递已解析的 Mesh，并用输入 tensor 的 allocator 分配输出；字符串 mesh 名称跳过 Mesh 导入。
- `phyai/parallel/backends/gloo.py` 在 torch 2.11 上对 dim-0 payload 使用 `all_gather_into_tensor` 和 `reduce_scatter_tensor`，非零维度仍走 list-based fallback。
- 8-rank Gloo smoke 中，dim-0 tensor 集合通信从 list-based 版本的约 0.20x native 提升到约 1.01x；这是 CPU Gloo 结果，不代表 HCCL 性能。
- 图重放内部的 collective 仍不可见；`capture_collectives` 只统计 warmup 和 graph capture 阶段的调用。

## 3. Cosmos3 生成

### 解码模式

- `Cosmos3Args.stream_vae_decode`：按时间块解码并直接写入输出视频，每个 rank 只收集当前时间块的空间 tile。默认关闭，因为会增加集合通信次数。
- `Cosmos3Args.batch_vae_decode`：各 rank 解码 batch 的等长切片，丢弃 padding 后恢复原始顺序；单 clip 时每个 rank 本地解码完整 clip。适合比较不同 replica 规模时的像素一致性，因为不会因空间 tiling 改变 tile 边界像素。
- 两者可以组合使用。`Cosmos3Args.return_latents=True` 时 `engine.step()` 返回包含 `video` 和 `latents` 的字典。
- VAE runner 新增 `decode_streamed` 和 `decode_batch_parallel` 路径，`Cosmos3WanVAE` 负责分块和 batch 并行解码。

### 参考噪声与可复现采样

- `Cosmos3T2VRequest` 新增 `noise_plan`、`initial_video_noise`、`initial_sound_noise`。
- `NoisePlan` 按 case ID 管理随机流；`NoiseBatch` 在调度器应用 clean frame mask 和精度转换之前复制输入，并为每个 case 记录 `injected/f32`、空 seed 和 SHA-256 摘要。
- 传入参考噪声时要求使用 `NoisePlan`，不能与旧的 `noise` 字段混用；视频和音频参考噪声必须覆盖所有启用的流。

```python
from phyai.runtime import NoisePlan

plan = NoisePlan(
    case_ids=("episode-17/frame-8",),
    weights_version="checkpoint-42",
    transform_version="processor-v2",
    runtime_version="build-51",
)
request = replace(
    request,
    noise_plan=plan,
    initial_video_noise=video_noise,  # [B, C, T, H, W], CPU FP32
    initial_sound_noise=sound_noise,  # [B, sound_dim, sound_frames], 可选
)
```

### 采样器与性能选项

- `precompute_unipc=True` 复用 UniPC 系数和时间 embedding；NPU 上的小型线性系统由 `solve_small_linear` 在设备端求解。
- `sampler_unipc.py` 增加 `weighted_difference` 等向量化路径，`model_runner_rollout_cosmos3.py` 增加 `PreparedUniPC` / `UniPCFactory`。
- 条件缓存 `cache_conditions` 复用相同 prompt 的 text KV 和 rotary 表；`encode_first_frame_only` 允许对只有首帧条件的请求跳过后续 chunk 的 VAE 编码。
- `Cosmos3BatchAdapter` 让调度器合并兼容的单 case 请求，合并时保留每个 case 的独立随机流；legacy `RandomState` 和带 `command` 的请求不参与合并。
- `DomainAwareLinear` 支持标量 domain ID 作为 live adapter 表的视图，避免权重更新后刷新 adapter cache；逐样本 domain ID 仍走 tensor 路径。
- Cosmos3 生成和策略的 execution receipt 记录 `runtime_versions` 和 `profile`；benchmark 报告也记录同一信息。
- FP32 time-embedding：`phyai/kernel/ops/gemm.py` 新增 `torch.gemm.fp32` reference 行，FP32 输入和权重按 FP32 累加，输出可转为 BF16/FP16/FP32；`Cosmos3StagedEntry` 在 `framework_compat` 下把 `time_embedder.linear_1/linear_2` 的 `out_dtype` 设为 FP32。
- `Cosmos3Args.gen_mlp_chunk_size` 沿 token 维度分块执行 GEN MLP，降低峰值显存；`Cosmos3ExecutionInfo` 在 denoiser 之间共享 runtime provenance，execution receipt 记录 `graph_replays`。
- 提示词预填充前使用 `compact_text_ids` 按 mask 打包有效 text token 并裁剪 padding；staged 路径也复用同一压缩逻辑。

### 上下文并行与序列并行

- `phyai/parallel/sequence.py` 新增 `SequenceShard`：把序列前缀连续切分到 mesh group，末尾不足一个 shard 的部分本地 padding；后缀在所有 rank 上复制。`gather_kv` 以 token-major 打包后一次 all-gather，并拼回前缀和 rank-local 后缀。
- Cosmos3 生成和策略入口都支持 GEN 视频序列切分：设置 `attention.cp_size=2` 时同时设置 `dense.dp_size=2`，保持 attention 与 dense 的 TP size 相同；TP > 1 时可额外开启 `dense.sequence_parallel=True`。
- CUDA CP 使用 MagiAttention；CPU 测试使用 Gloo 做数值检查；Ascend CP 会 gather 完整 K/V view 并复用已配置的 Attention layer，`Cosmos3Context` 的 NPU 直接调用回退到 SDPA。SP 启用时 GEN 保持 eager；CP-only 且 batch=1 时可捕获 graph（需显式开启 `--cuda-graph`），CP 的 all-gather 会被图捕获。
- `Cosmos3Context` 只切分 GEN 视频 query，UND 和辅助 token 在每个 rank 上保留一份。
- `Cosmos3Transformer.patchify` 支持可选 `SequenceShard`：先裁剪覆盖的帧，再只对本地 patch 行做 padding 和 channel-last 重排，处理部分行和空 rank，同时保持 CP1 布局不变。
- 生成器 RoPE 表按 rank 只构造本地视频 token 的坐标；时间位置每帧只计算一次，本地 padding 在复制的 action/sound 后缀之前清零；RoPE cache key 包含 `SequenceShard`，并拒绝 stale partition。
- whole-frame shard 的 timestep gating 改为按帧进行，不再按 token 展开；外部构造的完整 RoPE 表仍可传入。

### 处理器工具

- `phyai_utils_tools.models.cosmos3` 的 `__getattr__` 改为惰性导入 processor，使位置辅助函数可以在没有图像处理器依赖栈的 inference worker 中运行。
- `Cosmos3ImagePreprocessStep` 先复制 PIL 的只读像素为可写 FP32 buffer 再归一化。

### 示例

- `examples/cosmos3/run_cosmos3.py` 支持 `--device cuda|npu`、`--return-latents`、`--noise-case-id`、`--weights-version`、`--transform-version`、`--cuda-graph` 和 `--precompute-unipc`。启用 noise plan 时保存 `<out>_receipt.json`；`--return-latents` 保存 `<out>.latents.pt`；PyAV 不可用时视频保存为 `<out>.pt`。

## 4. Cosmos3 策略与 RL rollout

### 请求字段与候选动作

- `Cosmos3ActionRequest` 新增：`noise_plan`、`flow_noise_level`、`num_train_timesteps`、`expected_weight_version`、`candidate_count`、`command`、`record_receipt`、`initial_video_noise`、`initial_action_noise`。
- 单次观测生成多个候选动作时，候选共享 observation encoding 和 prompt prefix，每个候选拥有独立的视频/动作状态和 noise plan case。`result["action"]` 形状为 `(candidate_count, action_chunk, raw_action_dim)`。

### Rollout 与 Flow SDE

- `Engine.rollout_step(request)` 返回 `Cosmos3RolloutResult`，包含 `actions`、`forward_inputs`（联合 endpoint 和 replay noise）、`weight_version`、`receipt`。
- `flow_noise_level` 为正数时走随机 NFT 采样；`sampler_flow_cosmos3.py` 提供 `flow_schedule` 和 `sample_flow_sde`，在联合视频/动作空间上做 Flow SDE 采样。
- `record_receipt=False` 是 UniPC 的 receipt 消融路径，返回裸 action tensor，并会禁用该请求的微批；Flow SDE 和带 `command` 的请求始终需要记录 receipt。
- 策略 execution receipt 记录 `runtime_versions` 和 `profile`；NPU 上的 precomputed RoPE、residual-chain 和 small UniPC 路径与生成共用。

### Policy pair 与低层策略

- `phyai/runtime/policy_pair.py` 新增 `PolicyPair`、`PolicyCommand`、`PolicyPairGate`。
- `Engine.accept_policy_pair(pair)` 只有在本地权重稳定（无进行中的更新）时才能安装 coordinator 发布的版本；`Cosmos3PolicyArgs(require_committed_pair=True)` 启用 pair 检查。
- `PolicyCommand` 的身份是 `(revision, group, sequence)`；同一 group 内 sequence 必须递增，执行开始后即使超时也算已消费。去重状态保存在内存中，重启或环境重置后 coordinator 需要清空旧工作并发布更高的 revision。
- `PolicyPairGate.validate` 从 `claim` 拆出；多 rank replica 通过 `parallel_cosmos3.replica_agreement` 在消费 command sequence 之前交换请求元数据摘要（版本、sequence、trajectory、subgoal、request 设置、shape/dtype 和执行选项）。任一 rank 拒绝或摘要不一致都会在模型推理前中止所有参与 rank。该机制不哈希 tensor 值，要求所有 rank 健康、收到相同 tensor 并进入相同请求顺序。

```python
from phyai.runtime import PolicyCommand, PolicyPair

pair = PolicyPair(revision=7, high_version=3, low_version=0)
engine.accept_policy_pair(pair)
command = PolicyCommand(pair, group=0, sequence=12,
                        trajectory_id="episode-17", subgoal_id="pick")
single = replace(request, command=command, expected_weight_version=pair.low_version)
```

### Prefix handoff

- `phyai/models/cosmos3/prefix_cosmos3.py` 新增 `Cosmos3PreparePrefix`、`Cosmos3Prefix`、`Cosmos3UsePrefix`。
- `Cosmos3PolicyArgs(enable_prefix_handoff=True)` 在单 rank replica 上启用单向条件交接：producer 通过 host 发送 clean latent frames、prompt tensors、KV 和 rotary 表；receiver 执行后续联合视频/动作步骤，并校验 observation ID、本地版本、声明版本、模型摘要和 sampler 设置。
- 该路径当前仅支持单个 policy observation、单 prompt 分支和已记录的 noise plan，不支持 policy command。checksum 只用于可信链路上的损坏检测，不能替代身份认证。

### 权重流式更新与恢复

- `weights_cosmos3.py` 新增 `Cosmos3ShardManifest`、`Cosmos3WeightReceipt`、`local_shard`、`content_sha256`、`validate_update`、`verify_loaded_shard`。
- `Cosmos3PolicyEntry` 新增 `begin_weight_update()`、`update_weights(bucket)`、`finish_weight_update(version=..., hash_content=True, expected_shard=...)`、`abort_weight_update()`。
- 版本化更新：`Engine.finish_weight_update(version=..., **validation)` 只在 entry 校验成功后提交版本；校验失败或写入失败会把状态标记为 poisoned，防止继续服务部分写入的权重。`EngineCore` 在插件 setup 失败时会释放已部分初始化的资源，并拒绝非法的显式版本。
- `Cosmos3PolicyArgs(restore_shards=...)` 允许在启动时直接加载已发布的 transformer shard，跳过重新发送 bucket；每个 rank 会严格校验布局和内容，失败则启动失败。
- `Entry.initial_weight_version` 默认为 0，插件可在 setup 阶段恢复本地已验证 checkpoint 后声明初始版本。
- `Cosmos3PolicyEntry.finish_weight_update` 新增 `expected_shards`：通过 `replica_agreement` 校验各 rank 的 shard manifest，再调用 `validate_update`；`expected_shard` 和 `expected_shards` 不能同时传入。policy startup 也使用 `replica_agreement` 校验加载参数。
- `Cosmos3ShardManifest` 校验 `layout_sha256` 和 `content_sha256` 必须是 64 位小写十六进制字符串，拒绝格式错误的 manifest。
- `finish_weight_update` 和 `restore_cosmos3_weights` 支持 `allow_missing`：允许冻结的低层 prefix 权重保持当前值，布局和内容摘要仍覆盖完整 transformer，有限性检查只覆盖实际加载的权重。`allow_missing` 必须是 bool，并参与 replica agreement 元数据。

### 其他策略性能选项

- `Cosmos3PolicyArgs.precompute_unipc`、`cache_conditions`、`encode_first_frame_only`。
- `cache_conditions=False` 将条件复用限制在当前请求内。
- `encode_first_frame_only=True` 对符合条件的首帧条件请求跳过后续 chunk 编码；包含额外 clean frame 的请求仍走完整编码。
- `Cosmos3PolicyArgs.skip_unused_video`（默认关闭）：对 UniPC action-only 请求跳过最终视频更新；所有视频帧都被固定时跳过所有视频更新。eager 路径跳过视频 projection 和 CP gather；graph replay 复用 joint graph，只 clone action；视频 CFG exchange 和 solver update 在视频结果不使用时跳过。Flow SDE、forward dynamics、视频解码和直接 scheduler 默认行为保持不变；receipt 的 `settings.action_only_steps` 记录受影响的步数。
- `Cosmos3PolicyScheduler.encode_observation` 提取了 VAE 观测编码路径，benchmark 和真实 sampling 共用；`bench_candidates.py` 的 K=4 condition replay 保留四个候选各自的 injected noise 行，单候选使用第 0 行，并检查 receipt、action shape、有限值、max error 和 RMSE。

### 示例

- `examples/cosmos3/run_cosmos3_policy.py` 支持 `--device cuda|npu`、`--flow-noise-level`、`--noise-case-id`、`--weights-version`、`--transform-version`、`--cuda-graph` 和 `--precompute-unipc`。Flow SDE 会保存 `<out>_forward_inputs.pt`；noise plan 会保存 `<out>_receipt.json`；PyAV 不可用时视频保存为 `<out>.pt`。

## 5. LingBot V2 归一化层

- `phyai/layers/layer_norm.py` 新增 `WeightedAdaRMSNorm`：计算 `(1 + gamma) * (weight * rmsnorm(x)) + beta`，RMS reduction、weight multiply 和 FiLM 在 FP32 中完成，最后只把结果 cast 回 `x.dtype`。`x` 支持 2-D/3-D，`gamma`/`beta` 支持 `(1, H)` 或 `(B, H)`，模块本身无状态。
- `phyai/models/lingbot_v2/modeling_lingbotv2.py` 的 `LingBotV2AdaRMSNorm` 改为调用 `WeightedAdaRMSNorm`，不再直接 import Triton kernel。
- `phyai/models/lingbot_v2/norm.py` 的 `LingBotV2RMSNorm` 改为继承 `RMSNorm`，启用 `cast_before_affine=True` 和 `fuse_cast_before_affine=True`；`LingBotV2LayerNorm` 通过 `CallSite("layernorm")` 走 catalog。混合 dtype 输入使用 reference arithmetic，避免与 native kernel 的 dtype 契约冲突。
- `action_qkv.py` 和 `state_kv.py` 的 Triton kernel 改为在 Triton 可用时才定义；可选依赖缺失时相关快速路径返回 `None`，不会影响模型导入。
- Ascend 上对应行为 `ascend.weighted_adarmsnorm`、`ascend.rmsnorm_cast_affine`、`ascend.layernorm`；开启梯度时回退到 reference decomposition。
- 新增 `phyai/tests/layers/test_weighted_adarmsnorm.py` 和 `phyai/tests/layers/linear/test_qkv_forward_kv.py`，覆盖 layer 级契约和 KV-only projection。

## 6. 请求调度与 worker 生命周期

### Deadline 调度与微批

- `phyai/server/scheduling.py` 新增 `SchedulingConfig`、`RequestScheduler`、`ScheduledFuture`、`DispatchInfo`、`BatchAdapter`。
- `SchedulingConfig` 字段：`max_batch_size`、`batch_wait_s`、`max_pending`、`reserved_deadline_slots`、`deadline_replicas`、`prefer_full_batches`。
- `Engine(..., scheduling=SchedulingConfig(...))` 启用调度；`Engine.submit(request, priority=..., deadline=..., replica_id=...)` 支持优先级、绝对单调时钟 deadline 和 replica 亲和。
- 调度顺序：可用 worker 先取高优先级、再取最早 deadline；带 deadline 的请求跳过微批；队列满返回带 `EngineUnavailableError` 的 future；过期请求抛 `TimeoutError`；`future.cancel()` 丢弃结果。
- `ScheduledFuture.dispatch` 在请求被 replica 接收后提供只读 `DispatchInfo(replica_id, batch_size, queue_s)`；在分配前被拒绝或取消的请求 `dispatch` 为 `None`。
- `deadline_replicas` 可将 deadline 流量隔离到固定 replica；未设置时共享全部 replica。
- `Engine.submit(..., min_execution_s=...)` 和 `InsufficientBudgetError`（`phyai` 顶层导出）：请求必须在 admission、排队、model lock 和 worker send lock 等位置满足 `deadline - min_execution_s` 的启动截止时间；不足时返回 `InsufficientBudgetError`（`TimeoutError` 子类）。开始执行后仍按原 deadline 判定结果。
- `DispatchInfo.assigned_at` 和 `ScheduledFuture.started_at` 记录父进程单调时钟上的分配时间和最后一次 dispatch 检查时间；缺失时间戳时 RTC 对应 phase 的百分位为 null。
- 调度器把 pending 拆成 offline/online 字典，分别使用 readiness condition 和 deadline-only timer；共享 worker 仍跨两类队列比较优先级、启动截止时间和最终 deadline。offline 成功完成时不再获取 scheduler lock。
- `prefer_full_batches=True` 时，允许在最早请求的 shape 尚未凑齐时先运行已满的 offline 批次；仍会受启动截止时间和最终 deadline 约束。

```python
from time import monotonic
from phyai import DeploymentConfig, Engine, SchedulingConfig

with Engine(
    args,
    deployment=DeploymentConfig.local(replica_count=2, isolate_replicas=True),
    scheduling=SchedulingConfig(
        max_pending=128, reserved_deadline_slots=16, deadline_replicas=(0,),
    ),
) as engine:
    due = monotonic() + budget_seconds
    future = engine.submit(request, priority=1, deadline=due)
    result = future.result()
```

### 取消/过期检查与 dispatch 边界

- `phyai/server/lifecycle.py` 新增 `scheduled_dispatch` 和 `check_dispatch`。
- 执行器在等待 model lock 或 worker send lock 之后、真正推理或向 rank fan-out 之前再检查一次取消/过期状态；一旦开始向第一个 rank 发送，所有 rank 会一起完成该请求。
- 合并批次中只要还有一行 live，整个批次仍会执行；已开始执行的集合通信不会因取消而中断。超时本身不能证明模型没有运行。
- 执行器在等待 model lock 或 worker send lock 之后、真正推理或向 rank fan-out 之前再检查一次取消/过期状态；`min_execution_s` 会同时收紧启动截止时间，一旦开始仍按原 deadline 判定结果。

### Replica 隔离与重建

- `DeploymentConfig.local(..., isolate_replicas=True)` 为每个 replica 创建独立 supervisor 和进程组；replica 故障只影响自身，健康 replica 继续服务。
- `Engine.rebuild_replica(replica_id)` 在旧进程确认退出后重建该 replica 并重新加载原始 checkpoint；返回该 replica 的成功重建次数。引擎不会重放失败请求，调用方需根据任务记录决定是否重新提交。
- Linux 上 worker 通过专用 lifetime 线程启动，避免 `PR_SET_PDEATHSIG` 跟随临时线程；驱动进程死亡时由内核在允许时终止 worker。临时线程退出不会杀掉 worker。
- 启动/关闭竞态通过串行化 spawn 与 close 处理；失败的启动状态会保留到下一次重建，以隔离旧 worker。

### 其他

- `WorkerSupervisorConfig.inline_cpu_bytes`（默认 0）允许小、独立的连续 CPU tensor 通过 pipe 按值传输；会失去视图共享存储，存在别名或共享写入语义时保持默认值。大 tensor 和 accelerator tensor 仍走原有传输路径。
- `Engine.close()` 会先中止进行中的权重更新，再关闭 scheduler 和 dispatcher。
- `Entry` 新增 `batch_adapter`、`initial_weight_version`、`unused_parallel_domains` 等插件扩展点；`unused_parallel_domains` 允许模型声明某些不使用的并行域以放宽拓扑校验。

## 7. 基准测试

| 脚本 | 用途 |
| --- | --- |
| `benchmark/bench_cosmos3_generation.py` | 对给定 reference 测量完整 Cosmos3 视频请求；支持 stream/batch VAE decode、参考噪声、`--max-pixel-error`、`--gen-mlp-chunk-size`、质量检查、吞吐与 collective payload 报告；记录 `profile`、`runtime_versions`、`quality_passed`（latent relative L2、valid pixels、frame grid、duplicate frames）和 `capture_collectives` |
| `benchmark/bench_cosmos3_goodput.py` | 记录或比较单机完整解码视频吞吐；要求新输出目录、run ID、revision 和环境标签，按轮次 bootstrap 计算 gain；拒绝比较 device、`profile`、torch 版本或 `runtime_versions` 不同的 baseline |
| `benchmark/bench_cosmos3_cp.py` | 在同一主机上交替启动 CP1/CP2 任务，比较延迟、显存增量、质量、projection/gather 内存和 rotary storage；rotary storage 统计 GEN cosine/sine 表的唯一 backing storage（含 view 保留内存），与 allocator peak 分开；要求各 rank 的 device、`profile`、torch 版本和 `runtime_versions` 一致 |
| `benchmark/bench_cosmos3_offline.py` | 用 static / pooled / batched 三种调度重放离线负载；支持 retry、execution timeout、`--prefer-full-batches` 和 `--rebuild-limit` 故障重建；记录 runtime stack |
| `benchmark/bench_cosmos3_scale.py` | 启动多个独立 replica，比较聚合 qualified clip rate 与单 replica 效率；支持 fixed-work 比较；要求匹配 device、`profile` 和 runtime stack |
| `benchmark/bench_hccl.py` | 用 torchrun 测量 Gloo/HCCL collective；支持 `--cpu-smoke`、`--rounds`；native baseline 按 PhyAI 的方式分配结果，all_reduce 额外报告 in-place ratio；用 4093 素数周期 ramp 验证 rank/step 排列 |
| `benchmark/cosmos3_policy/bench_parity.py` | 比较 B=1 归一化 Nano 动作与吞吐；支持内部 baseline、`--native` reference、`--measure-denoise` 的 denoise assessment、`--encode-first-frame-only`、`--skip-unused-video` 和逐 case 动作验收；逐 case action RMSE 超过 0.01 时拒绝 |
| `benchmark/cosmos3_policy/bench_candidates.py` | 单 replica 下测量固定观测的 condition reuse、UniPC precompute、receipt ablation 和 K=4 condition replay；支持 `--encode-first-frame-only` 和 `--skip-unused-video`；`recording_overhead` 要求 policy、Ascend、相同 dtype/graph bucket/mesh/runtime stack/weight version，至少 3 个 paired round、20 warmup、每 arm 1000 个请求，throughput 回归不超过 2%、P99 增幅不超过 3%，用 paired round bootstrap 95% 区间判定 |
| `benchmark/cosmos3_policy/bench_prefix.py` | 比较 M0-M3 四种布局（重复观测、共享观测、SP、跨 replica prefix handoff） |
| `benchmark/cosmos3_policy/bench_arrivals.py` | 按固定到达 trace 比较 static / pooled / batched 调度与动作质量 |
| `benchmark/cosmos3_policy/bench_rtc.py` | 在两个本地 replica 上测量固定周期到达的 online deadline / miss rate；支持 `--min-execution-ms`，把 `insufficient_budget` 单独计数并计入 miss rate；报告 `phases_ms` 的 client lag、admission、queue、assignment-to-start、start-to-response 的 P50/P95/P99 |
| `benchmark/cosmos3_policy/bench_weight_update.py` | 比较等 payload 大小的本地 Nano 权重更新延迟；支持 `--coordinated`、`--single-vote`、`--hash-content` 和 finite check 选项 |

这些脚本的验收门槛和采样要求写在脚本帮助及 `docs/models/cosmos/` 对应章节中。多数 NPU/native 门槛依赖目标硬件和真实 checkpoint，CPU 合成模型运行只验证测量与质量路径，不代表硬件性能结论。

## 8. 脚本、示例与文档

### 脚本

- `scripts/check_ascend.py`、`check_ascend_cosmos3.py`、`check_ascend_staged.py`、`check_ascend_install.py`、`check_ascend_sequence.py` 覆盖独立算子、Cosmos3 合成模型、staged 入口、安装和序列通信。
- `scripts/check_ascend_install.py` 额外记录源码指纹、Git revision/dirty 状态和 RLinf checkout 指纹，并支持 baseline wheel 对比。
- `scripts/run_torch_distributed.py` 提供短主机名 launcher；`scripts/test_ascend.sh` 在 NPU 分支固定 `torch_npu==2.11.0.post4`，并接入 staged 检查和 launcher。
- `.github/workflows/ascend.yml` 继续在 PR 和手动触发时运行 Ascend CPU 合约检查。

### 示例

- `examples/cosmos3/run_cosmos3.py` 和 `run_cosmos3_policy.py` 支持 `--device cuda|npu`、`--return-latents`、`--flow-noise-level`、`--noise-case-id`、`--weights-version`、`--transform-version`、`--cuda-graph` 和 `--precompute-unipc`，并保存 noise receipt、replay inputs、latents 和 `.pt` 视频 fallback。
- `examples/cosmos3/run_cosmos3_staged.py` 支持 Ascend 和 staged 入口参数。

### 文档

- `docs/deployment/parallel-serving.mdx` 与 `docs/zh/deployment/parallel-serving.mdx`：18 个 Ascend 行、950-only gate、attention 训练/推理分支、profile、runtime stack、benchmark 门限、staged 检查、deadline 调度、`min_execution_s`、`InsufficientBudgetError`、`assigned_at`/`started_at`、RTC phase 和队列隔离。
- `docs/models/cosmos/generation.mdx` 与 `docs/zh/models/cosmos/generation.mdx`：stream/batch VAE decode、参考噪声、CP1/CP2、offline 吞吐、replica scaling、CP/SP 配置、runtime provenance、NPU 执行路径和 rotary storage 统计。
- `docs/models/cosmos/policy.mdx` 与 `docs/zh/models/cosmos/policy.mdx`：多候选动作、prefix handoff、动作 parity、denoise assessment、混合到达、receipt 开销、流式权重校验、policy pair 与低层策略、action-only、K=4 condition 和 rank agreement。
- `docs/models/` 中对应页面还记录了 Ascend、runtime provenance 和 benchmark 的示例。

## 9. 测试与 CI

新增测试文件（本 fork 累计）：

- `phyai/tests/kernel/test_ascend.py`
- `phyai/tests/layers/linear/test_qkv_forward_kv.py`
- `phyai/tests/layers/test_weighted_adarmsnorm.py`
- `phyai/tests/parallel/test_collectives.py`
- `phyai/tests/parallel/test_sequence.py`
- `phyai/tests/runtime/test_noise.py`
- `phyai/tests/runtime/test_policy_pair.py`
- `phyai/tests/runtime/test_versions.py`
- `phyai/tests/server/test_scheduling.py`
- `phyai/tests/kernel/test_gemm_fp32.py`
- `phyai-utils-tools/tests/test_cosmos3_sample_resize.py`

扩展测试：

- `phyai/tests/kernel/test_arch.py`、`test_catalog.py`、`test_selector.py`
- `phyai/tests/layers/test_axial_rotary_embedding.py`
- `phyai/tests/parallel/test_dist.py`
- `phyai/tests/server/test_cosmos_cfg_validation.py`、`test_local_executors.py`、`test_worker_supervisor.py`
- `phyai/tests/test_engine_updates.py`
- `phyai/tests/utils/test_device.py`、`test_torch_setup.py`

CI：

- `.github/workflows/ascend.yml` 在 PR 和手动触发时运行 Ascend CPU 合约检查，并上传 `.cache/ascend-cpu-run.*/*.json`。
- `scripts/test_ascend.sh cpu` 当前覆盖 450+ 项测试；`scripts/test_ascend.sh npu` 覆盖安装、kernel、Cosmos3、staged、序列和 HCCL。

## 10. 已知限制与验证状态

### 已完成的 Ascend 950DT 真机验证

- 环境：8× Ascend950DT 96GB、CANN 9.2.0、driver 26.3.0.b070、aarch64；Python 3.12.16、torch 2.11.0+cpu、torch_npu 2.11.0.post4（也验证了 CANN 9.2.1 的 os3 环境）。
- `scripts/check_ascend.py`：18 个 Ascend 生产行全部选中，GEMM、GQA causal/non-causal、2049-token causal attention 和 8 次 graph replay 通过。
- `scripts/check_ascend_cosmos3.py`：合成两层 Cosmos3 的 VAE 编解码、prompt attention、视频生成和联合动作预测通过；2 次 graph replay；记录到的 latent/video/generation/joint 相对误差约为 0.0106/0.0238/0.0114/0.0146，joint action 相对误差约 0.0092（RMSE 约 0.0051）。
- `scripts/check_ascend_staged.py`：staged Cosmos3 的 VLM prefill 和 denoise 通过，`graph_captures: 1`，vision shape 正确。
- 训练检查：`rmsnorm_add` 的 native forward/backward 和 attention backward 在 FP32 下通过。
- 序列检查：2-rank、6-rank（TP2/CP3）和 8-rank 组合已有通过记录；8-rank 报告包含 `tp=2, cp=4`。Python 3.12 下的 8 卡 sequence/HCCL 复跑仍待空闲机器。
- HCCL：2 卡多轮 benchmark 全部 9 行通过；8 卡 32/256 MiB 行通过，1 MiB 行在共享主机上波动较大，部分结论为 inconclusive/fail，需要安静主机复跑。
- 真实模型：950DT 上 Cosmos3-Nano TP2 T2V 的 9-frame 256×256 1-step 和 17-frame 480×832 2-step 运行成功，TP1 对齐 video relative L2 约 0.0108；真实 Nano policy TP2 的 action RMSE 约 0.00416、relative L2 约 0.00889，forward_dynamics TP2 也可运行。
- 部分权重更新：真实 Nano 的 `allow_missing=True` 配合完整 expected shard manifest 时，1 个权重加载、812 个缺失，manifest 匹配，版本 0→1，低层 digest 不变，零 delta 动作不变；100 次单高层权重更新中版本 0→100，低层 digest 不变、高层 digest 变化，动作最大绝对变化约 0.1328。
- 调度与 RTC：真实 Nano 调度 smoke 验证成功请求、deadline 拒绝、engine 在过期后仍可用以及排队请求取消；receipt overhead 消融（20 warmup、1000 repeats、3 rounds、graph）throughput 回归约 0.106%、P99 增加约 0.165%，低于 2%/3% 门槛；混合 online/offline RTC 在 1000 请求/轮 × 3 轮、period 100ms、budget 300ms、offline 1 step 下 0/3000 deadline miss，online P99 中位增加 2.75%。该 period 是 P-side 选择，Q3.2 control period 尚未冻结。
- 合成 Super 生成在 TP2、CFG2、TP2×CFG2 下通过 Q1.4 质量检查（latent relative L2 约 0.003678，9 帧无重复）；这是合成 fixture，不是真实 Super 权重或吞吐验收。

### 仍需注意的限制

- Ascend 后端已通过 950DT 真机验证，但 910B/910C 的真实执行和兼容性尚未验证；`rmsnorm_add` 在 910B/910C 上会回退到 Torch reference。
- `torch_npu` base 2.11.0 会导致 staged Cosmos3 跨 stream graph capture 失败；仓库脚本固定使用 2.11.0.post4。目标机器需要可路由的 `HCCL_SOCKET_IFNAME`。
- `reject_npu_cpu_fallback` 只能拦截 PyTorch dispatch 可见的 fallback 警告；厂商内部静默搬运仍需 device trace。
- Cosmos3 的 CP 在 CUDA 上依赖 MagiAttention；Ascend CP 使用完整 K/V gather 并复用已配置 Attention layer；CPU CP 仅用于数值验证；SP 下 graph 按设计关闭，CP-only 且 batch=1 时可捕获 graph。
- 合成 CP2 vs CP1 的 Q2.2 activation/latency 目标尚未达成：小 fixture 延迟约 +29.5%、activation 约 -0.1%；更大的合成配置延迟约 +10.6%、activation 约 -0.44%。这些是合成测量，不是验收结论。
- Prefix handoff 为实验性单向路径，要求单 rank replica 和可信链路，不支持 policy command；checksum 只检测传输损坏。
- Policy pair、rank agreement、权重恢复和离线重建需要外部 coordinator / 调用方负责发布、版本递增和未完成任务的对账；引擎不保证恰好一次执行。rank agreement 只比较元数据摘要，不比较 tensor 值。
- 调度中的 deadline 使用 parent 的绝对单调时钟；带 deadline 的请求不参与微批；取消不会中止已经开始的集合通信；`min_execution_s` 只是启动预留，不能保证按时完成；超时本身不能证明模型没有运行。
- 基准测试的 NPU/native 门槛依赖真实硬件、真实 checkpoint 和足够样本量；合成 fixture、CPU Gloo 和小模型 smoke 不能代表硬件性能结论。goodput、CP 和 scaling 还要求比较双方 device、`profile`、torch 版本和 `runtime_versions` 一致。
- action-only 的 CPU smoke 小模型吞吐变化 -3.70%、loop P50 +4.51%，尚未提升为默认；K=4 condition 在 CPU TP2/CP2 上 action 误差为 0，但 condition reduction -3.17%、throughput +3.04%，低于目标；rank agreement 只在 CPU/Gloo 合成模型上验证，仍需真实 coordinator/RLinf 验收。
- 部分权重更新目前只有 P-side 验证，不包含训练循环或 optimizer statistics；`allow_missing` 只适用于冻结 prefix，调用方需保证省略的权重确实不应更新。
- RTC 的 500ms period / 100 请求×3 轮 preliminary run 中 online P99 中位增加 5.37%，超过 5% 目标；通过的 1000 请求×3 轮配置使用 100ms period / 300ms budget，control period 尚未冻结，control-wait P95 仍需 RTC/robot 验证。
- 真机验证产物保存在忽略的 `.cache/ascend-950-evidence/` 目录中，不随仓库提交。

## 11. 提交记录

```text
f2df7a4 feat(models): expose partial updates in policy restore
d47228f feat(models): allow partial Cosmos3 weight updates
3913b4f docs: document Cosmos3 CP, policy and scheduling updates
69f1b37 feat(examples): expose graph capture and UniPC precompute flags
c51a93c feat(benchmark): add paired Cosmos3 checks and provenance gates
8a741a4 feat(scripts): extend Ascend install provenance checks
cfdc0d1 feat(models): harden Cosmos3 policy updates and action-only inference
0a1f5fa feat(models): optimize Cosmos3 generation and context parallelism
816149d perf(parallel): avoid gather copies and mesh lookups
8a8c709 feat(runtime): validate policy commands before claiming
181392f feat(engine): scope default dtype and harden weight updates
0a85340 feat(server): add execution budgets and isolated deadline queues
e71f726 fix(layers): defer Triton rotary import and test CPU path
53d4281 fix(utils-tools): pad Cosmos3 samples along width
f368eab feat(kernel): add FP32 GEMM reference row
97adc57 docs: document Ascend native ops and runtime provenance
a01564b feat(examples): support Ascend and extra outputs in Cosmos3 demos
4def46a feat(benchmark): record runtime provenance and NPU checks
28a5eff feat(scripts): extend Ascend checks and launcher
68aabb2 feat(models): route LingBot V2 norms through kernel catalog
0b21cf5 feat(models): support Ascend execution in Cosmos3
eba45c5 feat(parallel): add eager collective path and Gloo tensor ops
d4f1b9d feat(runtime): record runtime software stack in receipts
7122e90 feat(layers): wire Ascend attention, RoPE and weighted norm
9ad0586 feat(kernel): add Ascend native operator rows and arch probing
025a79d docs(models): document Cosmos3 policy and generation
9c7367e docs(deployment): document Ascend checks and request scheduling
032216e feat(benchmark): add Cosmos3 policy and serving benchmarks
fe276cd feat(phyai): add Ascend NPU backend
ddaaca4 feat(phyai): add request scheduling and worker lifecycle
84cbe8d feat(phyai): extend Cosmos3 policy and generation
fa0e611 feat(phyai): add sequence sharding for context parallelism
4fbf349 feat(phyai): add noise and policy pair runtime primitives
47a876b feat(kernel): lazy-load Triton exports for catalog discovery
```

## 12. 更新本文档

上游前进或本分支新增提交后，可按以下命令重新确认范围，并更新上表的基线与提交记录：

```bash
git fetch upstream
git log --oneline upstream/main..HEAD -- . ':(exclude)FORK_FEATURES.md'
git diff --stat upstream/main..HEAD -- . ':(exclude)FORK_FEATURES.md'
git status --short
```

若上游的 `upstream/main` 尚未拉取，先确认 `upstream` remote 指向 <https://github.com/mingti-org/phyai>。
