# AI 技术雷达年报 — 2026 年

统计区间：**2026-01-01 至 2026-12-31（北京时间）**，从 2026-01-01 00:00 起，至 2027-01-01 00:00 截止，不含截止时刻。

**覆盖：严重不完整。** 可用的下级原稿只有 2026 年下半年报，且其第三季度缺季报、仅有零散 8 月日报与原始材料，第四季度也有来源缺口。上半年没有可用的半年原稿，年初 01-01 无可由边界索引复核的带时证据。机器连续采集计划仅覆盖 12-30 00:00 至月底，2026-01-01 至 12-30 00:00 没有连续计划，不能从已有原稿还原全年。末日按绝对时间核对，如 12-31 16:15 的 [verl Muon 修复](https://github.com/verl-project/verl/pull/9696) 与 22:34 的 [副本重播种待审](https://github.com/verl-project/verl/pull/9734) 都在年内；排除 1 月 1 日午夜以后事件及当天榜单。12-30 国际模型 RSS 部分缺失、12-31 推理 PR 分页截断继续保留。下面是年内可核样本归纳，不是完整年表、同比、厂商排名或全行业预测。

## 一、年内可核样本支持的三个决策

1. **基础设施选型要比较“正确服务多少请求”，而不只是跑多快。** 8-26 [vLLM v0.28.0](https://github.com/vllm-project/vllm/releases) 给出特定模型的发布信号；12-30 21:23 [PP 与前缀缓存组合修复](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) 给出局部反例。对于长上下文、稀疏注意力、分层 KV 与投机解码，先以参考输出确定正确的服务范围，再测尾延迟、并发与容量。在组合覆盖不足时，不能用一次热缓存吞吐得出全面选型结论。
2. **训练与推理之间值得维护独立的版本、表示和恢复契约。** 12-31 10:13 [Megatron 路由专家整矩阵放置](https://github.com/NVIDIA/Megatron-LM/commit/9df4f8dbdc6969e5b3c007b6a64aa7a1a529cc1f)、09:36 [verl 流式同步](https://github.com/verl-project/verl/pull/9584)、17:46 [DeepSpeed Ulysses 布局](https://github.com/deepspeedai/DeepSpeed/pull/9437) 各自影响不同表示边界。部署前验收逻辑权重、scale 与版本对应，之后才看恢复时长、资源占用与稳态步时。不存在“传得快所以一定是正确权重”的推论。
3. **可验证终态是 Agent 与 RL 评估的必要补充。** 12-23 [The Goodhart mirage](https://arxiv.org/html/2612.39507v1) 审计自动评分，12-30 [Coverage Is Not Credit](https://arxiv.org/html/2612.48111v1) 区分步骤覆盖与任务贡献；12-31 20:08 [TRL 训练入口替身测试](https://github.com/huggingface/trl/pull/8784) 是协议层工程证据。建议分别验证输入完整性、输出证据、失败分母和独立终态，再比较策略效果和成本。三条证据不是整年算法优劣结论。

## 二、八方向趋势与全年外推边界

| 方向 | 本年可核的代表证据 | 能做的决策／不能做的外推 |
| --- | --- | --- |
| Megatron | 8-19 [Core 0.19.0](https://github.com/NVIDIA/Megatron-LM/releases) 和第四季度 Core 0.21.0 可定位为不同版本；12-31 [专家整矩阵放置提交](https://github.com/NVIDIA/Megatron-LM/commit/9df4f8dbdc6969e5b3c007b6a64aa7a1a529cc1f) 明确在年内。 | 选择适配版本时对照恢复第一步及不同 mesh；不推断所有 MFSDP 场景已落地，也不计算全年版本数。 |
| AI Infra 推理 | 12-31 17:35 [SGLang MXFP8 边界合入](https://github.com/sgl-project/sglang/pull/63532)、20:28 [TensorRT-LLM 精度修复](https://github.com/NVIDIA/TensorRT-LLM/pull/24988) 与 [vLLM PP 缓存修复](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) 指向不同计算/存储边界。 | 验收输出 dtype、累加 dtype、KV scale 和缓存块归属，不能据格式名或局部修复做跨引擎全年性能排序；FastChat 缺连续证据。 |
| AI Infra 训练 | 12-30 16:11 [FA4 beta46](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46) 是预发行，12-31 [DeepSpeed Ulysses](https://github.com/deepspeedai/DeepSpeed/pull/9437) 有布局修复；16:51 [NCCL #2753](https://github.com/NVIDIA/nccl/pull/2753) 仅关闭。Triton 的内存序、不同后端的布局问题来自下半年样本。 | 对组合验证加入变长、空尾、子组首个 collective、恢复。版本状态不同，不能从年度样本断言预发行可替换稳定版。 |
| GitHub Trending | 下半年样本可见技能目录、上下文与开发工具；12-31 [GitHub 日榜](https://github.com/trending?since=daily) 看见 [cursor/plugins](https://github.com/cursor/plugins)，日/周榜看见 [MinerU](https://github.com/opendatalab/MinerU)。 | 这些案例便于比较便携性、输入结构、证据回链和权限，不能用于年度排名、净增星标或采用率。 |
| 大模型国内 | 7-16、12-22 [Moonshot 公告索引](https://www.moonshot.ai/) 分列 K3 与 K3.2 Flash；[Qwen4-35B-A3B 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B)、12-14 [DeepSeek Web/App/API 更新](https://api-docs.deepseek.com/news/news261214/) 和 12-03 [MiniMax 模型日志](https://platform.minimax.io/docs/release-notes/models) 提供不同状态的证据。 | 按 model ID、API 实际可用、开放权重及许可分别登记；这些窗口内点位不能覆盖整个 2026 年，更不能由第三方部署推知厂商上新。 |
| 大模型国际 | 12-17 [Mistral 预览](https://mistral.ai/news/mistral-5/)、12-18 [Gemini Helium](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/)、12-21 [Claude 双型号公告](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6) 是第一方例子；OpenAI、Meta 与其它月份资料并不等量，DeepMind 年底部分源缺失。 | 案例能说明预览、产品、API 及权重的状态异质性，不支持全年更新速度和综合能力排名。 |
| verl | 12-30 11:13 [逐请求确定性种子](https://github.com/verl-project/verl/commit/9741c711a944db1793bb4953e3bc4e1a6ae492e6)、17:54 [分片按块量化](https://github.com/verl-project/verl/pull/9598) 与末日 [新副本重播种](https://github.com/verl-project/verl/pull/9734) 是三种独立边界；最后一项仍待审。 | 把运行时拆分、权重生效、缓存失效及训练消费分开验收。固定种子不能代替确保版本一致，入队成功不能代替完成的训练样本。 |
| Agentic RL + Agent-Lightning | 12-30 13:11 [OpenRLHF v0.13.0](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0) 为发布，12-31 20:08 [TRL AsyncGRPO 训练入口测试](https://github.com/huggingface/trl/pull/8784) 为合入，22:27 [Agent-Lightning 路由 #749](https://github.com/microsoft/agent-lightning/pull/749) 为待审。 | 这三条并不证明路线收敛、跨框架性能更强或奖励正确；用同环境、固定预算、实际消费步与独立终态做比较。 |

## 三、反例与跨界发现

- **不把缺测当零、不把关闭当合入。** [NCCL #2753](https://github.com/NVIDIA/nccl/pull/2753) 和 [Megatron #9946](https://github.com/NVIDIA/Megatron-LM/pull/9946) 只确认关闭；[verl Muon Issue](https://github.com/verl-project/verl/issues/9697) 有 [已合入修复](https://github.com/verl-project/verl/pull/9696)。月底厂商指定源未命中，也不否定 [DeepSeek 12-14 官方上新](https://api-docs.deepseek.com/news/news261214/) 等较早事件。对季度与年度报告同样要区分缺失、部分返回、未命中、有事件和可部署。
- **用同一套可追溯方法看数据面和评估面。** 在 [DeepSpeed 序列布局](https://github.com/deepspeedai/DeepSpeed/pull/9437) 保留真实 token，在 [verl 分片导出](https://github.com/verl-project/verl/pull/9598) 保留同一逻辑权重，在 [Agent-Lightning 路由提案](https://github.com/microsoft/agent-lightning/pull/749) 保留对应 completion，在文档解析保留原文和页码。可以借用相同的验收规则：输出得回链到可独立核对的输入及版本。它们不共享实现或性能数字。
- **效率的反例应是“预算一致仍然不同”，而不是不同负载间比较。** [PanPipe](https://arxiv.org/abs/2612.40826)（12-24 初稿）说明应拆出实际工作划分、计算与通信，[Goodhart 审计](https://arxiv.org/html/2612.39507v1) 提醒评测基线可能错误。实验先锁住有效 token、任务和设备，再分别报告性能与偏差。低延迟但丢表格、缓存错位或少计失败响应，不能算相同质量下的提升。

## 四、下期具体可验证问题

1. 同一公开短／长请求集，按冷缓存、热命中、PD 分离加热命中增加变量。块/scale 与逐 token logprob 在哪一步首次偏离？只有正确请求计入有效吞吐；若同步基线已不同则回查精度和布局。
2. 固定训练参数快照，比较完整更新与新副本增量初始化；副本接纳第一条请求前是否已经有同样的逻辑专家权重、scale 和版本？把中断恢复和稳态传输各测一次，不用两者均值掩盖首次错误。
3. 用小规模公开工具任务保留所有尝试（含超时与无评分），同时记实际训练消费步和独立终态检查。若自动分数涨而独立正确率不涨，先核 [验证器审计方法](https://arxiv.org/html/2612.39507v1) 适用性，不升级算法结论。
4. 模型方向下次能否从一手材料同时定位公告日期、确切 model ID、接入方式与许可？用 [Claude 平台更新](https://platform.claude.com/docs/en/release-notes/overview) 或 [MiniMax 模型记录](https://platform.minimax.io/docs/release-notes/models) 作公开抽样对照，不把别名、预览或事后回顾当首次可用。

## 五、引用清单

- 下级原稿：2026 年下半年报（第三季度只有零散低级原稿；第四季度有季报及月报）。上半年半年报缺失，2027-01-01 午夜后的材料不纳入。
- 原始工程与版本：[Megatron Releases](https://github.com/NVIDIA/Megatron-LM/releases)、[vLLM Releases](https://github.com/vllm-project/vllm/releases)、[FA4 beta46](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46)、[DeepSpeed #9437](https://github.com/deepspeedai/DeepSpeed/pull/9437)、[verl #9584](https://github.com/verl-project/verl/pull/9584)、[OpenRLHF v0.13.0](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0)、[Agent-Lightning #749](https://github.com/microsoft/agent-lightning/pull/749)。
- 原始模型材料与论文：[Qwen 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[DeepSeek 12-14](https://api-docs.deepseek.com/news/news261214/)、[Claude 5.6](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)、[Mistral 5 预览](https://mistral.ai/news/mistral-5/)、[Goodhart 审计](https://arxiv.org/html/2612.39507v1)、[工具步骤贡献审计](https://arxiv.org/html/2612.48111v1)。
