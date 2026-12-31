# AI Infra 推理引擎日报 — 2026-12-31

统计区间（北京时间）：2026-12-30 17:19 至 2026-12-31 14:32（实际起止 17:19:34、14:32:29，不含截止时刻）。

覆盖：16 个公开通道中 14 个完整返回，另 2 个部分返回；按原始链接去重 1,068 条候选。[vLLM PR](https://github.com/vllm-project/vllm/pulls) 与 [SGLang PR](https://github.com/sgl-project/sglang/pulls) 均达到三页上限，当前列表不是全量。提交、PR 更新、Release 和论文索引分别计，不将条数解释为部署功能数。

## 推理引擎动态

| 项目 | 变更 | 状态 | 时间（北京） | 原始链接 |
| --- | --- | --- | --- | --- |
| vLLM / DeepSeek-V4.1 | 修复流水线并行叠加前缀缓存命中时的精度下降 | 仓库提交 | 12-30 21:23 | [#77604 对应提交](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) |
| vLLM / KV offload | 异步请求清理后保留 block extra keys | 已合入 | 12-30 22:52 | [#65786](https://github.com/vllm-project/vllm/pull/65786) |
| vLLM / MoE | 打包 MXFP4、NVFP4 后端支持专家并行负载均衡 EPLB | 已合入 | 12-30 18:10（提交） | [提交](https://github.com/vllm-project/vllm/commit/f2d39f0a994bf1ea6c72fabd386669e59d0c519b) |
| vLLM / MoE LoRA | 路由后尽早将 LoRA 路径放到辅助流 | 仓库提交 | 12-31 12:12 | [#75307 对应提交](https://github.com/vllm-project/vllm/commit/b4f8b0a09e55dc2f794e8a72f1d5e08901718894) |
| SGLang / Blackwell | 扩展 MXFP4 prefill MoE 的 TP／EP 形状和 decode 到 `M=512` 的覆盖 | 仓库提交 | 12-31 13:00 | [#61652 对应提交](https://github.com/sgl-project/sglang/commit/285c3f9fe85c6f94d7580b2752dff7982d7830d0) |
| SGLang / AMD | gfx942 为 GLM-5.4 MXFP4 的 TP4、TP8 加入 W4A16 MoE tiles | 仓库提交 | 12-31 14:27 | [#63239 对应提交](https://github.com/sgl-project/sglang/commit/fb81322ceae42c27ff269ed9744f57b39a68c541) |
| SGLang / SM90 | TP MoE 的 combine 后段接入融合 AR-mHC 路径 | 仓库提交 | 12-31 11:04 | [#63352 对应提交](https://github.com/sgl-project/sglang/commit/db083055f1f6f7220ef0b279314b98c31f68fe62) |
| SGLang / CPU | 回退量化 MoE prefill 调度与 epilogue 优化 | 仓库回退提交 | 12-31 12:46 | [#63440 对应提交](https://github.com/sgl-project/sglang/commit/b4764e828dcce0c86c2dadd4a347d445ca0d537d) |
| TensorRT-LLM / 稀疏 prefill | 针对 DeepSeek-V4.1 Flash、SM103、CEP2 的长 prompt 融合 CSA2 Top-512 | 已合入 | 12-31 13:14（提交） | [提交](https://github.com/NVIDIA/TensorRT-LLM/commit/3126276fd74a89e01a02d4332ebb49bf95c333a9)、[#24384](https://github.com/NVIDIA/TensorRT-LLM/pull/24384) |
| TensorRT-LLM / 投机解码 | 并行 drafter 的调优纳入最大生成 batch | 已合入 | 12-31 14:20（提交） | [提交](https://github.com/NVIDIA/TensorRT-LLM/commit/0776a91e2283421276272a4c549a19e69e11610f)、[#24938](https://github.com/NVIDIA/TensorRT-LLM/pull/24938) |
| FastChat | 指定提交、PR 与发布通道都未命中 | 无区间内记录 | 全窗 | [仓库](https://github.com/lm-sys/FastChat)、[PR](https://github.com/lm-sys/FastChat/pulls)、[Release](https://github.com/lm-sys/FastChat/releases) |

**vLLM：不同缓存代码路径的失败判据不同。** #77604 是 PP 与缓存命中交叉时的输出问题，不等同于缓存开销优化。#65786 则是 offload 与异步清理交叉时的键生命周期问题。最小验证先以同样的 prompt、权重和采样设置，对照单阶段／多阶段、缓存关闭／热命中，检查逐 token logprob；再单独引入 offload 和请求结束／取消的交错，检查预期块身份与命中一致。仅看 token 是否仍然可生成或观察到命中率上升，可能遗漏两类回归。

**SGLang：低精度 MoE 在不同硬件上是不同覆盖曲线。** Blackwell 的 TP／EP 形状扩展、gfx942 的特定 W4A16 tiles、SM90 的融合通信是三条不同路径。建议用固定模型和路由分布分别扫 prefill token 数与 decode batch，记录实际 kernel、fallback 占比及 p95，再比较速度；不要把 gfx942 的 TP4／TP8 适配外推成所有 AMD 卡可用，或把 `M=512` 当成任意 batch 的收益。CPU 回退是反例：成熟度要按硬件与提交分别判断，不能用 GPU 路径的正面结果替代。

**TensorRT-LLM：长前缀优化与大生成批的调优需分开计。** #24384 的指向是特定稀疏索引计算，验证时首先比较 top-k 位置与前向误差，再量化索引和 attention 在 TTFT 中的占比；#24938 的主要边界是 drafter 调优采用的生成 batch，验证应包含并发混合、接受率与每输出 token 的目标模型工作量。没有同模型、同拓扑、同请求形状的可比证据，不做三引擎吞吐排序。

## Release 亮点

[vLLM](https://github.com/vllm-project/vllm/releases)、[SGLang](https://github.com/sgl-project/sglang/releases)、[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/releases) 与 [FastChat](https://github.com/lm-sys/FastChat/releases) 的指定 Release 源均未命中。12-31 13:08 的 [TensorRT-LLM MoE dashboard 提交](https://github.com/NVIDIA/TensorRT-LLM/commit/7f6096d6c07041c9a191c467488c7cba1c021529) 更新到 `1.4.0rc9` 相关数据；它是文档／基准数据更新，不能据此认定当期发版或复用其性能结论。要升级应另核对发布标签、构建与运行时依赖，避免以主线合入代替版本可用性。

## 重点 PR

| 项目 | 变更 | 状态 | 更新（北京） | 原始链接 |
| --- | --- | --- | --- | --- |
| TensorRT-LLM / context FMHA | KV 未量化而输出为 NVFP4 或 FP8 时保持 BF16／FP16 计算 | 待审 | 12-31 14:20 | [#24988](https://github.com/NVIDIA/TensorRT-LLM/pull/24988) |
| TensorRT-LLM / DSA | 用 pinned ring 与增量 shadow 组织 K-cache 元数据 | 待审 | 12-31 14:27 | [#24798](https://github.com/NVIDIA/TensorRT-LLM/pull/24798) |
| SGLang / PD 分离 | 传递 NVFP4 KV block scales | 待审 | 12-30 22:23 | [#56766](https://github.com/sgl-project/sglang/pull/56766) |
| SGLang / MoE | block-FP8 finalize 融合到 CP reduce-scatter | 已关闭，未据此认定合入 | 12-30 22:45 | [#63282](https://github.com/sgl-project/sglang/pull/63282) |
| vLLM / FP8 | 加载 Transformers 的 per-tensor FP8 scale 命名 | 待审 | 12-30 22:52 | [#78548](https://github.com/vllm-project/vllm/pull/78548) |
| vLLM / Hopper | 调优 Qwen3-30B FP8 的 batch-invariant 路径 | 待审 | 12-30 21:58 | [#78510](https://github.com/vllm-project/vllm/pull/78510) |

注意 **算术精度、输出封装和缓存传输格式不能用一个 dtype 字段代表**。#24988 指向 context FMHA 的计算路径，#56766 指向传输时 KV 和 scale 的组合，#78548 指向加载端名称解释。三个问题适合分层排查：固定输入先取纯本地参考，再保持同一计算精度仅改变输出封装，最后只切换 PD 传输。若差异最先出现在本地 reference，不归责于网络段；若只在跨进程时出现，优先核对数据和 scale 的配对、块索引与 cache 命中。上述提案仍未形成共同的跨引擎兼容承诺。

## 论文亮点

以下为 12-31 13:00 进入指定 RSS 索引的四条线索；该时刻不是论文首发，未用来确认作者性能数字或项目可用性。

| 研究 | 题名支持的研究问题 | 应核对 |
| --- | --- | --- |
| [How Much Speedup Is Left for Speculative Decoding on MoE Models?](https://arxiv.org/abs/2612.47734) | MoE 上投机解码的剩余加速空间 | 固定目标模型，测接受率与验证步开销，按 batch、长短比和专家负载拆分 |
| [GenNova](https://arxiv.org/abs/2612.47964) | 将计算和状态作为独立的服务资源来组织 | 状态移动后是否仍降低关键路径、网络压力和长尾 |
| [Closed-Loop Routing and Reuse-Value KV Cache Management](https://arxiv.org/abs/2612.48021) | 分离式 Agent 服务中的路由和 KV 复用价值 | 固定缓存预算时的实际复用、排队和尾延迟，避免只报命中率 |
| [InvariKV](https://arxiv.org/abs/2612.48839) | 长推理链中的逐位可复现推理 | 逐位复现的适用设备、batch、缓存模式和算子边界 |

## 新发现

复访上一期的 KV 开销问题：区间前 [TensorRT-LLM 提前接收 KV 提交（12-30 16:38）](https://github.com/NVIDIA/TensorRT-LLM/commit/ae05fe2c4d09b20e9f239c40f183f7cca092347e) 指向重叠开销，本期 #65786、#56766、#24798 则分别把注意力拉回键、scale 和元数据。**节省传输时间不保证被传输状态有效。** 对服务侧 benchmark 增加「同一逻辑请求、相同缓存内容」前置断言，并按未命中、命中、跨设备复用、并发清理分组，才能知道更低的 p95 是否来自真正少做工作，而非错误复用或无声回退。本期没有充分的一手资料评估额外新引擎，不以榜单热度填补。

## 总结与技术亮点

本期优先关注 vLLM 的 PP × prefix-cache 正确性，其次按硬件和形状验证 SGLang MoE、TensorRT-LLM 长前缀与投机调优。固定模型版本、请求集与采样种子，记录输出/logprob、实际内核、TTFT、逐 token 时延和峰值显存；只有输出语义通过且在目标形状改善才认定收益。FastChat 指定源未命中，vLLM 与 SGLang PR 仅部分可见，均不作全量结论。
