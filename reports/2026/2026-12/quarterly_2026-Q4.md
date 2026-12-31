# AI 技术雷达季报 — 2026 年第四季度

统计区间：**2026-10-01 至 2026-12-31（北京时间）**，即 2026-10-01 00:00 起，至 2027-01-01 00:00 截止，不含截止时刻。

**覆盖：部分。** 按 10、11、12 月三份月报追踪季度内变化。连续可定位的采集计划仅覆盖 12-30 00:00 至月底；10-01 至 12-30 00:00 无连续计划，季首 10-01 无可由边界索引核对的带时事件。10 月月报记录部分周缺报，11 月月报部分榜单/模型来源受限，12 月月报缺上半月独立稿且仅末两天有连续计划。季末核到 12-31 22:34 的 [verl 待审副本初始化](https://github.com/verl-project/verl/pull/9734) 及 22:27 的 [Agent-Lightning 待审 #749](https://github.com/microsoft/agent-lightning/pull/749)；只采用时刻早于年末边界的证据，不纳入次日榜单。12-30 国际模型接入及 12-31 推理 PR 分页缺口仍保留。本报不计算季度总次数、增长率或跨硬件性能排行。

## 一、季度重点

1. **分布式优化的验收单位从单算子移到了配置交界。** 10 月月报已记录动态 CP、MFSDP v2 及重算组合；11 月样本突出 GTP、优化器分片与恢复；12 月可定位 [Megatron Core 0.21.0](https://github.com/NVIDIA/Megatron-LM/releases) 和 12-31 10:13 的 [路由专家整矩阵放置](https://github.com/NVIDIA/Megatron-LM/commit/9df4f8dbdc6969e5b3c007b6a64aa7a1a529cc1f)。单布局的 step time 变好并不说明布局切换和恢复仍等价。上线前需要逻辑张量、分组以及首次更新的对照。
2. **KV 缓存已需要像分层存储系统一样验证。** 10 月月报的信号是可变的 prefill/decode 分工与分层卸载；11 月进一步强调混合注意力和 prefix/PD 组合；12-30 21:23 的 [vLLM PP × prefix-cache 精度修复](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) 给出可定位的组合回归。不能只测命中率，应先以同权重和输入对齐冷／热路径的 token、logprob、块与 scale。
3. **Agent RL 的有效样本数不能只看“产生了多少”。** 10、11 月报记录了奖励口径、对齐和异步版本问题；12 月的 [OpenRLHF v0.13.0](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0) 是发布，[TRL #8784](https://github.com/huggingface/trl/pull/8784) 是训练入口的替身服务测试，季末 [Agent-Lightning #749](https://github.com/microsoft/agent-lightning/pull/749) 是待审的 completion 路由修复。三者都不能替代失败分母、权重版本及独立终态证据。

## 二、八方向趋势

| 方向 | 季度可见变化与证据 | 反推的工程动作 |
| --- | --- | --- |
| Megatron | 10 月观察到动态 CP 和稀疏路径，11 月月报转向 GTP、MFSDP v2 的布局与 checkpoint，12 月同时有 [Core Release](https://github.com/NVIDIA/Megatron-LM/releases) 和 [整矩阵放置](https://github.com/NVIDIA/Megatron-LM/commit/9df4f8dbdc6969e5b3c007b6a64aa7a1a529cc1f)。12-31 21:22 的 [#9946](https://github.com/NVIDIA/Megatron-LM/pull/9946) 已关闭而未标合入。 | 把版本可得、目标硬件通过、world size/mesh 改变后恢复通过列为三项，不把单步 MoE/Muon 优化当作训练栈全部等价。 |
| AI Infra 推理 | 10/11 月报对 vLLM、SGLang、TensorRT-LLM 的共同信号是低精度、分层 KV 与 PD 分离。季末 12-31 17:35 [SGLang MXFP8](https://github.com/sgl-project/sglang/pull/63532)、20:28 [TensorRT-LLM FMHA](https://github.com/NVIDIA/TensorRT-LLM/pull/24988) 的合入明确作用路径；[vLLM](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) 的修复只证明一个组合点。FastChat 季度连续证据不足。 | 发布矩阵单列 accumulator、KV、输出及回退路径；跨进程缓存失配与 kernel 精度失配需分别归因。不能据局部测量宣称四特性组合已全面验证。 |
| AI Infra 训练 | 10/11 月报的连续主题是 FlashAttention 的 ragged/低精度边界、Triton 的内存序与 DeepSpeed 的并行布局。12-30 16:11 [FA4 beta46](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46) 是预发行；12-31 17:46 [DeepSpeed Ulysses #9437](https://github.com/deepspeedai/DeepSpeed/pull/9437) 合入；16:51 [NCCL #2753](https://github.com/NVIDIA/nccl/pull/2753) 关闭无合入确认。 | 性能回归和数值回归至少各有小样；新版本测试首个 collective、空尾、packed layout 与恢复，不以稳态大 batch 替代。 |
| GitHub Trending | 三个月样本均看到技能/插件和上下文工具，12-31 [日榜](https://github.com/trending?since=daily) 的 [cursor/plugins](https://github.com/cursor/plugins) 与日/周榜的 [MinerU](https://github.com/opendatalab/MinerU) 分别是交付层与输入层例子。较早榜单有核对口径和覆盖缺口。 | 以可重复安装的版本、授权边界和原始证据可回链作评估；热度只是发现线索，不能拼接成季度连续名次或采用规模。 |
| 大模型国内 | 10/11 月报记录模型卡、权重、工具和 API 不同步；12 月有 [Qwen4-35B-A3B 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B)、12-14 [DeepSeek V4.1-Flash-1214 API/产品公告](https://api-docs.deepseek.com/news/news261214/)、12-22 [Kimi K3.2 Flash 产品记录](https://www.moonshot.ai/) 和 12-03 [MiniMax M4 日志](https://platform.minimax.io/docs/release-notes/models)。12-30/31 指定厂商未命中不抵消早期孤点。 | 以实际 model ID、权重许可、API/客户端的独立日期列项；部署适配、回顾文章和论文不代替厂商事件。 |
| 大模型国际 | 10/11 月报记录产品/模型可用方式与定价差异；本季可直接核的例子有 [Mistral 5 预览](https://mistral.ai/news/mistral-5/)（12-17）、[Gemini Helium](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/)（12-18）、[Claude 5.6 双型号公告](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)（12-21）。Meta 连续资料有限，DeepMind RSS 月底有缺。 | 产品接入、API 可用、开放权重与自托管的证据强度不同；缺官方状态时不作厂商排名。任务总成本比较需固定任务、延迟、成功率与失败重试。 |
| verl | 10/11 月报跟踪运行时隔离、refit 生命周期与旧路径移除；12 月的 [分片按块量化 #9598](https://github.com/verl-project/verl/pull/9598) 与 [FSDP 流式权重 #9584](https://github.com/verl-project/verl/pull/9584) 给出合入证据。12-31 的 [Muon 锁定依赖 #9696](https://github.com/verl-project/verl/pull/9696) 已合入，[新副本重播种 #9734](https://github.com/verl-project/verl/pull/9734) 待审。 | 先验同一逻辑 shard、scale、快照版本与首次 rollout，之后再验 PPO 信号和吞吐。确定性种子和正确版本同步缺一不可。 |
| Agentic RL + Agent-Lightning | 10/11 月样本从数值对齐进入信用分配、验证器和失败分母的讨论。12-30 13:11 的 [OpenRLHF 标签](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0) 和 12-31 20:08 [TRL 异步入口测试](https://github.com/huggingface/trl/pull/8784) 是两种正式证据；[Agent-Lightning #749](https://github.com/microsoft/agent-lightning/pull/749) 仍待审。 | 同时记录实际消费的样本、分组、策略版本和终态；只看到增采样、单向裁剪或工具调用更多不能推断有效训练增加。 |

## 三、反例与跨界发现

- **一个“没有更新”的月份不是同一个“没有进展”的季度。** 较早归档在部分框架只看到静默，12-30 却有 [OpenRLHF 正式标签](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0)。月底国内源零发布也与早前的 [DeepSeek 厂商公告](https://api-docs.deepseek.com/news/news261214/) 并存。反面说明应限定项目、来源、证据日期和渠道状态，不用样本闲静断言停更或市场走向。
- **正确性检查可借用账本思路，按逻辑对象和版本对应。** [DeepSpeed Ulysses 序列布局](https://github.com/deepspeedai/DeepSpeed/pull/9437)、[SGLang 跨 PD KV scale](https://github.com/sgl-project/sglang/pull/56766) 和 [Agent-Lightning completion 对齐](https://github.com/microsoft/agent-lightning/pull/749) 分别涉及 token、缓存与轨迹。统一一个测试方法而非统一实现：在入口给可辨识样本编号，改变一个分片或完成次序，再逐层核验身份及对应数值；若身份已丢失，不能用总体吞吐或训练均值判通过。
- **验证器通过不是目标通过。** [The Goodhart mirage](https://arxiv.org/html/2612.39507v1)（2026-12-23）和 [Coverage Is Not Credit](https://arxiv.org/html/2612.48111v1)（2026-12-30）分别从评分与动作覆盖给出反例。可把独立终态验收同时用于文档抽取和异步训练；先公布失误类型、保留失败分母，再比较成本。不能把论文观测直接套用于未测试的具体工具或框架。

## 四、下期具体可验证问题

1. 固定一个 ragged MoE batch 与逻辑权重，分别改变 Megatron 物理分片和图捕获，恢复后第一步的更新范数、mask 和真实 token 是否一致？以 [整矩阵放置](https://github.com/NVIDIA/Megatron-LM/commit/9df4f8dbdc6969e5b3c007b6a64aa7a1a529cc1f) 为单项变量，不混同代码状态与性能结论。
2. 在同一引擎中用冷缓存作为控制，依次加入前缀复用、PD 分离和混合注意力，对照 scale、块身份和逐 token logprob 的首次偏差。若只有其中一条路径不等价，再依据 [vLLM 组合修复](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) 或 [跨 PD scale 提案](https://github.com/sgl-project/sglang/pull/56766) 找变更位置。
3. 对同一开放任务，将没有回报、超时、显式错误分开计数，验证 [TRL 训练入口](https://github.com/huggingface/trl/pull/8784) 和 [Agent-Lightning 路由](https://github.com/microsoft/agent-lightning/pull/749) 能否把原 completion、消费步和终态一一配对；分母不一致就不比较策略升降。

## 五、引用清单

- 下级资料：2026 年 10、11、12 月三份月报；每月只能代表其已说明的样本覆盖。边界以 12 月报告及其原始证据为准，未用新年后的事件补旧窗。
- 工程与发布：[Megatron Releases](https://github.com/NVIDIA/Megatron-LM/releases)、[FA4 beta46](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46)、[vLLM 组合回归](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e)、[DeepSpeed 布局](https://github.com/deepspeedai/DeepSpeed/pull/9437)、[verl 权重传送](https://github.com/verl-project/verl/pull/9584)、[OpenRLHF 标签](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0)。
- 模型与研究：[Qwen 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[Claude 公告](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)、[Mistral 预览](https://mistral.ai/news/mistral-5/)、[评分复核研究](https://arxiv.org/html/2612.39507v1)、[动作贡献研究](https://arxiv.org/html/2612.48111v1)。
