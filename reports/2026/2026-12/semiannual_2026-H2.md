# AI 技术雷达半年报 — 2026 年下半年

统计区间：**2026-07-01 至 2026-12-31（北京时间）**，从 2026-07-01 00:00 起，至 2027-01-01 00:00 截止，不含截止时刻。

**覆盖：部分，证据明显偏向第四季度。** 有第四季度原稿，无第三季度季报；7–9 月只能使用 8 月 24、26、27、28 日存档与少量可定位原始发布日期的公开材料，不能补出季报或完整月序列。连续采集计划仅覆盖 12-30 00:00 至年末；7-01 00:00 至 12-30 00:00 缺连续计划，首日无可经边界索引核对的带时事件。末日确认 12-31 20:28 的 [TensorRT-LLM FMHA 合入](https://github.com/NVIDIA/TensorRT-LLM/pull/24988) 和 22:34 的 [verl 副本重播种待审项](https://github.com/verl-project/verl/pull/9734)。不使用 1 月 1 日午夜以后事件或后取榜单；年底国际模型 RSS 与推理 PR 仍有部分缺失。所有结论限定在下列可核证样本，不折算半年频率、市场份额或绝对性能。

## 一、重点：从版本支持到可部署条件

- **模型在某后端可运行，离组合可部署还差一层。** 8 月 26 日 [vLLM v0.28.0 的发布条目](https://github.com/vllm-project/vllm/releases) 与当期记录相符，已将 Kimi-K3 纳入引擎优化；12-30 的 [vLLM PP、prefix-cache 组合精度修复](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) 说明半年末“支持”的检验变得更具体。版本标签、支持矩阵和在目标服务上重复通过是三项不同证据。处理已支持模型的 rollout 应先比冷/热请求正确性，再考虑缓存和并发收益。
- **训练/服务的交界成为独立子系统。** 8 月存档已跟踪工作流解耦，第四季度提供 [分片按块量化](https://github.com/verl-project/verl/pull/9598)（12-30 17:54 合入）、[FSDP 流式传送](https://github.com/verl-project/verl/pull/9584)（12-31 09:36 合入）与 [新副本重播种](https://github.com/verl-project/verl/pull/9734)（同日 22:34 待审）。把全量参考权重、传送后的表示、实际生效版本和响应分别验收，不由发布或文档承诺替代。
- **评估可验证性要与系统吞吐同时看。** [The Goodhart mirage](https://arxiv.org/html/2612.39507v1)（2026-12-23）与 [Coverage Is Not Credit](https://arxiv.org/html/2612.48111v1)（2026-12-30）把判分准确性与工具步骤贡献分开；12-31 20:08 [TRL 替身测试](https://github.com/huggingface/trl/pull/8784) 则覆盖协议。效率试验用同任务、同预算、同失败分母和独立终态；否则系统吞吐与算法改善不可区分。

## 二、八方向趋势

| 方向 | 半年内可见证据 | 结论与限制 |
| --- | --- | --- |
| Megatron | 8-19 [Megatron Core 0.19.0](https://github.com/NVIDIA/Megatron-LM/releases) 可定位于发布列表，8 月样本重点是 MoE 与 HybridModel；第四季度有 Core 0.21.0 版本项及 12-31 10:13 [whole-matrix 专家放置](https://github.com/NVIDIA/Megatron-LM/commit/9df4f8dbdc6969e5b3c007b6a64aa7a1a529cc1f) 的明确提交。 | 并行演进可以观察，无法从缺失的中间样本断言全部配置迁移成功。版本升级时验证逻辑专家更新、分片收尾和 checkpoint 恢复，而不比较不同模型与拓扑的单一吞吐。 |
| AI Infra 推理 | 8 月可核 [vLLM v0.28.0](https://github.com/vllm-project/vllm/releases)；第四季度的 [12-30 PP 与前缀缓存修复](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e)、12-31 [SGLang MXFP8 非有限值及下溢](https://github.com/sgl-project/sglang/pull/63532)、[TensorRT-LLM FMHA](https://github.com/NVIDIA/TensorRT-LLM/pull/24988) 使低精度和缓存边界可验。FastChat 缺可比较的连续证据。 | 首次与稳态、值与 scale、输出 dtype 与中间计算分开。某模型优化或某卡型修复不证明任何引擎全条件领先。 |
| AI Infra 训练 | 8 月存档有 FA4、Triton 与 NCCL 的硬件依赖观察；年末核实 [FA4 beta46](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46)（12-30 16:11）和 [DeepSpeed Ulysses 布局](https://github.com/deepspeedai/DeepSpeed/pull/9437)（12-31 17:46）。“子组第一次通信”仍需核查，[NCCL #2753](https://github.com/NVIDIA/nccl/pull/2753) 在 12-31 16:51 已关闭、无合入确认。 | 训练基础设施的升级清单要覆盖变长、恢复第一步、首次通信和正确性，不能只以 beta、通过编译或吞吐峰值作为验收。 |
| GitHub Trending | 8 月日报至第四季度均采到技能、工具和输入处理例子；12-31 [日](https://github.com/trending?since=daily)／[周](https://github.com/trending?since=weekly) 的 [MinerU](https://github.com/opendatalab/MinerU) 及 [cursor/plugins](https://github.com/cursor/plugins) 分别代表输入到 Agent 与能力分发。 | 可用于选题；缺时间一致的快照，不作半年榜单或持续排名。可独立验证文档解析是否保留原文定位、技能是否有可追溯版本。 |
| 大模型国内 | [Moonshot 公告索引](https://www.moonshot.ai/) 列 7-16 的 Kimi K3 和 12-22 的 K3.2 Flash；8-02 [Qwen3.8-Max](https://qwen.ai/blog?id=qwen3.8) 与 12 月 [Qwen4-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 是不同发布形态。[DeepSeek V4.1 Flash 原公告](https://www.deepseek.com/news/deepseek-v4-1-flash/) 索引为 9-09，[1214 更新](https://api-docs.deepseek.com/news/news261214/) 为 12-14；[MiniMax 模型日志](https://platform.minimax.io/docs/release-notes/models) 有 12-03 记录。 | 厂商有可核孤点，但首发公告、模型别名实际指向、API 接入与开放权重应分别列日期；不从第三方 kernel 推断任何权重策略。 |
| 大模型国际 | 第三季度仅有零散日报，缺可齐列的发布材料；第四季度直接官源有 12-17 [Mistral 预览](https://mistral.ai/news/mistral-5/)、12-18 [Gemini Helium](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/) 和 12-21 [Claude 5.6 公告](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)。Meta 样本过少，DeepMind RSS 在年底有解析缺口。 | 分别核时间、产品/平台和地区接入，另比每任务总成本，不凭回顾或产品名比较所有厂商。 |
| verl | 8 月归档关注 trainer 与 rollout 分离、量化传输。第四季度可定位 12-30 11:13 [逐请求确定性种子接线](https://github.com/verl-project/verl/commit/9741c711a944db1793bb4953e3bc4e1a6ae492e6) 与末日 [权重流式同步](https://github.com/verl-project/verl/pull/9584)、[Muon 锁定依赖](https://github.com/verl-project/verl/pull/9696) 的合入。 | 上游分离与引擎升级后，安装通过不证明兼容。保持相同数据和种子，给版本切换前后同请求的 token/logprob 及实际 optimizer 更新配对。 |
| Agentic RL + Agent-Lightning | 8 月存档记录多模态轨迹的传递问题；12-30 的 [OpenRLHF v0.13.0](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0) 是版本，12-31 的 [TRL 替身测试](https://github.com/huggingface/trl/pull/8784) 与 [Agent-Lightning completion 路由提案](https://github.com/microsoft/agent-lightning/pull/749) 是不同质量检查。 | 对有效轨迹做可复算的样本账本，显式衡量工具超时、失败过滤和日志缺失。替身、单测、真实任务的证据强度不能相加。 |

## 三、反例和跨界发现

- **精度名称一致时，中间路径仍然可能不同。** 12-31 17:35 合入的 [SGLang 转换边界](https://github.com/sgl-project/sglang/pull/63532) 与 20:28 合入的 [TensorRT-LLM context FMHA](https://github.com/NVIDIA/TensorRT-LLM/pull/24988) 不表示两个引擎有相同中间精度；正因为名义格式的描述不足，权重、KV、累加和输出应单列。先在边界输入上确认实际走的分支，再测硬件目标值。
- **版本和论文都不是无条件保证。** [FA4 beta46](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46) 是预发行，不保证任何形状在所有架构可靠；[PanPipe](https://arxiv.org/abs/2612.40826)（2026-12-24 v1）提供变长和注意力机制的研究视角，不证明库已落地该方案。用实际卡型、梯度输入及最慢 rank 验证，不将论文中的条件省去。
- **跨域建议：将发布、输出和评估的“证据链”设计为可回放记录。** 以 [MinerU](https://github.com/opendatalab/MinerU) 的文档解析、[vLLM 组合修复](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) 和 [工具贡献审计](https://arxiv.org/html/2612.48111v1) 分别检查页码、缓存/权重身份和 completion。最小原则是结果必须能回链到真正使用的输入与版本；若不能关联，应单列缺证而非提升置信度。它们没有互相集成的证据。

## 四、下期可验证问题

1. 固定 ragged 输入和同一权重版本，只改变 KV 的复用与放置，何时开始出现逐 token 偏差？按冷/热／PD 分离三组核算，排除 dtype 和前缀身份差异；若基线已不等价，先查布局，不解释性能。
2. 用全量同步做控制，在 [新 rollout 副本](https://github.com/verl-project/verl/pull/9734) 接入首批请求前后，指标是否能明确表明权重快照、scale 和输出属同一版本？比较首请求与稳态时间，后者不能掩盖首次失败。
3. 同一公开工具任务固定预算，记录每次完成、超时、有效工具调用和真实终态。若降低工具成本后独立成功率未提高，以保留全部分母的结果优先，而不是自动打分或自报成功。

## 五、引用清单

- 下级资料：2026 年第四季度季报；8 月 24、26、27、28 日全方向日报（第三季度降级取样，非季报替代品）；第三季度原稿缺失。
- 原始版本与实现：[Megatron Releases](https://github.com/NVIDIA/Megatron-LM/releases)、[vLLM Releases](https://github.com/vllm-project/vllm/releases)、[FA4 beta46](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46)、[DeepSpeed #9437](https://github.com/deepspeedai/DeepSpeed/pull/9437)、[verl #9584](https://github.com/verl-project/verl/pull/9584)、[Agent-Lightning #749](https://github.com/microsoft/agent-lightning/pull/749)。
- 原始厂商与研究：[Moonshot](https://www.moonshot.ai/)、[Qwen 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[DeepSeek 9 月公告](https://www.deepseek.com/news/deepseek-v4-1-flash/)、[Claude](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)、[Goodhart 研究](https://arxiv.org/html/2612.39507v1)、[Coverage Is Not Credit](https://arxiv.org/html/2612.48111v1)。
