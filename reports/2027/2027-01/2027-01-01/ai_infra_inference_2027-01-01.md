# AI Infra 推理引擎日报 — 2027-01-01

北京时间采集区间：**2026-12-31 14:32 至 2027-01-01 07:30（截至 07:30:13，不含截止时刻）**。本期覆盖 vLLM、SGLang、TensorRT-LLM、FastChat 的仓库、PR、Release 和 4 个 arXiv 分类，共 16 个通道；去重后 2,075 条，未报告通道错误。多数是 PR 活动，不等于 2,075 次合入或新功能；以下时间均为北京时间，提交与 PR 活动分别按各自记录计时。

## 推理引擎动态

| 项目 | 本期命中与代表变更 | 状态 | 时间 | 原始证据 |
| --- | --- | --- | --- | --- |
| vLLM | 45 条提交、736 条 PR 活动。KV offload 合并连续分块的存储通知，并把触发检查推迟到下一个 chunk 边界 | 代表 PR 已合入 | 01-01 03:21–03:24 | [触发 #79021](https://github.com/vllm-project/vllm/pull/79021)、[通知 #78940](https://github.com/vllm-project/vllm/pull/78940) |
| SGLang | 121 条提交、926 条 PR 活动。Triton MXFP8 生产路径对齐 CUDA/FlashInfer 的下溢及非有限值语义，融合 SiLU 路径也作对齐 | 代表 PR 已合入 | 12-31 17:28–17:35 | [SiLU #63530](https://github.com/sgl-project/sglang/pull/63530)、[转换 #63532](https://github.com/sgl-project/sglang/pull/63532) |
| TensorRT-LLM | 22 条提交、225 条 PR 活动。未量化 KV 的 context FMHA 保留 BF16/FP16 计算，即使输出为 NVFP4/FP8 | 代表 PR 已合入 | 12-31 20:28 | [#24988](https://github.com/NVIDIA/TensorRT-LLM/pull/24988) |
| FastChat | 指定源未命中提交、PR 或 Release | 无本期命中，不推断维护停滞 | 整个窗口 | [仓库](https://github.com/lm-sys/FastChat)、[PR](https://github.com/lm-sys/FastChat/pulls)、[Release](https://github.com/lm-sys/FastChat/releases) |

**vLLM：复用收益和缓存所有权要分别测。** 同一夜间记录的还有一次性授权请求 retain lease（01-01 03:28 的 [提交](https://github.com/vllm-project/vllm/commit/362c923f3a48dcd3f3b6312e13326ef18b737149)）、按原因计数 promotion 失败（03:17 的 [提交](https://github.com/vllm-project/vllm/commit/217461bfb6db2c0a9d3d7c23183f108d80fa2d2f)）及 fetch 直接认领所需键（03:08 的 [提交](https://github.com/vllm-project/vllm/commit/08177c8bd2ca1429f10e7949bd27e0e98275dde3)）。这些改动说明验收要覆盖存储、命中、失败回退和释放四步。最小对照用同长无共享请求加一个跨块共享前缀，固定请求顺序，另加一次取消或落盘失败，比较 token/logprob、块归属、失败理由及 TTFT/p95。若无共享前缀也改变输出，就不能归因于正常复用；若通知少了但失败或尾延迟增加，也不能说整体提速。

**SGLang：把低精度拆成值、scale 与生效范围。** [#63532](https://github.com/sgl-project/sglang/pull/63532) 针对下溢与非有限值，[MiniMax NVFP4 KV-index 存储向量化](https://github.com/sgl-project/sglang/pull/63407)（12-31 22:40 已合入）关注载入与 scale 存储，[Qwen3 MoE VMM 权重快照](https://github.com/sgl-project/sglang/pull/63205)（12-31 22:50 已合入）列出静态 EP 和 dense FP16 等适用路径。三者不共享同一个精度承诺。量化对照先比较原始值、scale 和反量化，再比较 logits；快照的独立验收是在版本切换边界确认接收端权重身份和恢复后的首个请求，不能由单卡算子通过外推。

**TensorRT-LLM：视觉提速与长上下文元数据是两条线。** 01-01 01:49 合入的 [#24956](https://github.com/NVIDIA/TensorRT-LLM/pull/24956) 为 SM103 视觉注意力增加 BF16 FA4，并扩展 FMHA 选择缓存；12-31 16:00 合入的 [#24798](https://github.com/NVIDIA/TensorRT-LLM/pull/24798) 用 pinned ring 与增量 shadow 暂存 DSA indexer 的 K-cache 元数据。前者要按视觉形状、首次与稳态调用分开看，后者要覆盖环回和请求重用，检查元数据实际指向的缓存内容；这不是一项通用 GPU 的性能承诺。

## Release 亮点

本窗四个官方 Release 通道均未命中：[vLLM](https://github.com/vllm-project/vllm/releases)、[SGLang](https://github.com/sgl-project/sglang/releases)、[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/releases)、[FastChat](https://github.com/lm-sys/FastChat/releases)。已合入不表示已包含在用户安装的 wheel 或生产镜像；特别是硬件专用 kernel，升级前需核对 tag、镜像的依赖以及实际选中的执行路径。未核实本窗口有新引擎仓库发布；热门快照另记，不混为 Release。

## 重点 PR

| 项目 | 变更 | 状态 | 时间 | 原始证据 |
| --- | --- | --- | --- | --- |
| vLLM | 保持被排除模块内部的 FP8 层不被量化；为 Hopper 上的 batch-invariant Qwen3-30B FP8 调优 | 已合入提交；正确性与性能是两项 | 12-31 20:30 / 18:44 | [FP8 排除](https://github.com/vllm-project/vllm/commit/e6830e1a2f56ef2b52d3385d98c00598032a00a0)、[MoE 调优](https://github.com/vllm-project/vllm/commit/50d868fc9ddf54a4141afc628eb9c8c5cb45e492) |
| vLLM | 修正 Triton GDN prefill 在序列数 × value heads 达到 65,536 时的崩溃；清除独立 draft decode 的填充 input IDs | 已合入 | 12-31 17:59 / 01-01 04:41 | [GDN](https://github.com/vllm-project/vllm/commit/1801a0663e828727026cede88c1238f07a8477cd)、[draft #76906](https://github.com/vllm-project/vllm/pull/76906) |
| vLLM | MoE 专家并行新增 NCCL-EP all-to-all 后端；直接换权恢复省略的 KV scale 默认值 | 均待审 | 01-01 04:54 / 03:29 | [#72542](https://github.com/vllm-project/vllm/pull/72542)、[#78449](https://github.com/vllm-project/vllm/pull/78449) |
| SGLang | AMD 路径尝试将 Qwen QSA 的 FP8 K/V 转换和缓存写入并入 Q/K norm–RoPE–gate kernel | 待审 | 01-01 06:42 | [#57820](https://github.com/sgl-project/sglang/pull/57820) |
| TensorRT-LLM | DSA、QSA 与 MTP-Eagle 接入 v2 attention metadata；确定性索引投影放宽 row 类型 | 均待审 | 01-01 00:04 / 07:00 | [#25017](https://github.com/NVIDIA/TensorRT-LLM/pull/25017)、[#23989](https://github.com/NVIDIA/TensorRT-LLM/pull/23989) |

**组合验证。** 对 QSA 缓存写入融合，先固定模型及 scale，比较未融合与融合的 K/V 和索引位置，然后打开分离式 prefill/decode，再加复用或投机解码，一次只变一个因素。如果独立算子已偏离，先查类型和写入；如果仅跨进程或换权后出现，先查元数据与版本归属。上一期的 [SGLang KV scale 跨 PD PR](https://github.com/sgl-project/sglang/pull/56766) 在本期指定源无新的活动命中；不能把本期的向量化、快照或 scale 默认值提案当成它已闭环。

## 论文亮点

本窗口 [cs.AI](https://rss.arxiv.org/rss/cs.AI)、[cs.CL](https://rss.arxiv.org/rss/cs.CL)、[cs.DC](https://rss.arxiv.org/rss/cs.DC)、[cs.LG](https://rss.arxiv.org/rss/cs.LG) 无新增命中。补查 [arXiv 计算机科学新刊](https://arxiv.org/list/cs/new) 可定位上一期已索引的分离式 Agent 服务缓存复用研究题录，但本次未核到首发绝对时间，不计为本期论文；不引用无法核实的收益数字。本期直接证据仍是 [元数据暂存合入](https://github.com/NVIDIA/TensorRT-LLM/pull/24798) 和 [分块存储通知合入](https://github.com/vllm-project/vllm/pull/78940)，两者不是论文方案已落地的证据。

## 新发现

1. **低精度不是一个全路径开关。** [TensorRT-LLM 的 FMHA 修复](https://github.com/NVIDIA/TensorRT-LLM/pull/24988) 区分输出 dtype 和中间计算，[SGLang MXFP8 修复](https://github.com/sgl-project/sglang/pull/63532) 区分同名格式的边界处理。应分别报告权重、算子累加、KV、输出的格式，并把 scale 的生命周期一起纳入；两项目没有宣称跨硬件逐位一致。
2. **相同模型名不等于相同的操作路径。** [vLLM 的 Hopper 调优](https://github.com/vllm-project/vllm/commit/50d868fc9ddf54a4141afc628eb9c8c5cb45e492) 与 12-31 17:13 合入的 [TensorRT-LLM Mistral Large 4 SM107 NUMA/CopyPlan 调整](https://github.com/NVIDIA/TensorRT-LLM/pull/24952) 示范了不同瓶颈。前者应固定单请求与混合批次作对照；后者要记录主机 NUMA 放置和传输等待。不要把任一条改动外推为通用吞吐排名。

## 总结与技术亮点

覆盖完整的是指定通道，而不是所有模型和平台。本期可行动项是先建立同请求的 **缓存开关对照** 与 **低精度边界样本对照**，再测吞吐。下期看 [#25017](https://github.com/NVIDIA/TensorRT-LLM/pull/25017) 是否补齐稀疏注意力叠加投机解码的正确性证据，以及 [#78449](https://github.com/vllm-project/vllm/pull/78449) 是否明确换权后默认 scale 与缓存失效的先后。不把 FastChat 的空窗、论文的空窗或待审 PR 写成产品进展。
