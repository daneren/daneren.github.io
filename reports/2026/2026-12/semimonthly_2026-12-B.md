# AI 技术雷达半月报 — 2026 年 12 月下半月

统计区间：**2026-12-16 至 2026-12-31（北京时间）**，即 2026-12-16 00:00 起，至 2027-01-01 00:00 截止，不含截止时刻。

**覆盖：部分。** 可连续定位的采集窗口为 12-30 00:00 至 12-31 24:00，覆盖本期 16 个自然日中的末两日。12-16 00:00 至 12-30 00:00 缺连续采集计划，首日未检出可由边界索引核对的事件，不能据此判定无事发生。12-30 的国际模型源有 DeepMind RSS 解析失败；12-31 期的推理源 vLLM／SGLang PR 分页截断。采集计划索引到 3,402 条候选及 19 份原稿，条数不等于纳入事件数。少量窗内、带原始发布日期的官源为孤点，不用于填补连续覆盖。末日按绝对时间截取：1 月 1 日期报告中只取 12-31 午夜前的证据，不使用 1 月 1 日清晨榜单或 PR。下文为带证据的样本观察，不外推为全半月增速。

## 一、重点结论

1. **恢复后的第一批请求和第一次参数更新，比稳态基准更容易拉开方案差异。** 12-30 11:13，verl [接入逐请求确定性种子](https://github.com/verl-project/verl/commit/9741c711a944db1793bb4953e3bc4e1a6ae492e6)；12-31 22:34，新建或 resize rollout 副本的 [稀疏权重重新播种](https://github.com/verl-project/verl/pull/9734) 仍待审。种子固定只消除一个变量，不证明重启后的权重版本、缓存和 logprob 一致。
2. **相比统一开低精度，应先给每条路径写清计算和存储的精度边界。** 12-31 17:35 合入的 [SGLang MXFP8 边界对齐](https://github.com/sgl-project/sglang/pull/63532) 与 20:28 合入的 [TensorRT-LLM FP16/BF16 计算修复](https://github.com/NVIDIA/TensorRT-LLM/pull/24988) 分别处理格式边界和中间计算。验收先拆开输入、scale、中间累加和输出，再测目标卡、具体形状和尾延迟。
3. **Agent 训练与可观测性出现新的集成证据，但失败样本的分母仍未闭环。** 12-30 13:11 [OpenRLHF v0.13.0](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0) 是正式标签；12-31 20:08 [TRL AsyncGRPO 替身服务测试](https://github.com/huggingface/trl/pull/8784) 已合入，而 22:27 [Agent-Lightning 路由对齐](https://github.com/microsoft/agent-lightning/pull/749) 待审。标签、替身验证和真实策略效果应分别记录。

## 二、八方向趋势与证据

| 方向 | 本期可核实的进展或缺口 | 技术判断与下一验证 |
| --- | --- | --- |
| Megatron | 12-30 04:42 [TP Muon Hyperball 提交](https://github.com/NVIDIA/Megatron-LM/commit/c9d54107881150a216deb1bdf54d0f3e1686aa56)；12-31 10:13 [专家整矩阵放置提交](https://github.com/NVIDIA/Megatron-LM/commit/9df4f8dbdc6969e5b3c007b6a64aa7a1a529cc1f)；[MFSDP 权重释放 #9946](https://github.com/NVIDIA/Megatron-LM/pull/9946) 同日 14:27 待审、21:22 关闭且未标合入。 | 并行和权重生命周期分开，固定参数/专家路由比逻辑张量更新范数和恢复步；不能由某个 Muon 步不需重构矩阵推导整步无通信。 |
| AI Infra 推理 | 12-30 16:38 [TensorRT-LLM 分离式 KV 提前接收](https://github.com/NVIDIA/TensorRT-LLM/commit/ae05fe2c4d09b20e9f239c40f183f7cca092347e) 有提交；同日 21:23 [vLLM PP 与 prefix-cache 组合精度修复](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) 有提交。末日 [SGLang MXFP8 对齐](https://github.com/sgl-project/sglang/pull/63532) 已合入。 | 数据路径缩短不保证命中输出正确。先用冷、热 cache 对照逐 token logprob，再看传输重叠和 p95；推理 PR 上限使本期无法比较三家更新数量。 |
| AI Infra 训练 | 12-30 16:11 [FA4 beta46](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46) 有预发行标签；12-31 17:46 [DeepSpeed Ulysses 序列布局](https://github.com/deepspeedai/DeepSpeed/pull/9437) 和 20:14 [ZeRO-3 singleton DP 修复](https://github.com/deepspeedai/DeepSpeed/pull/9286) 合入；[NCCL splitShare #2753](https://github.com/NVIDIA/nccl/pull/2753) 16:51 转关闭，未标合入。 | 以实际首个 forward、collective、更新对照稳定版本。把训练 layout、精度和 kernel 冷编译分别归因，beta 不等同稳定发布。 |
| GitHub Trending | [日榜](https://github.com/trending?since=daily) 12-30 17:19:55 有一次 11 位快照；12-31 14:32:55／14:32:58／14:33:03 的 [日](https://github.com/trending?since=daily)／[周](https://github.com/trending?since=weekly)／[月](https://github.com/trending?since=monthly) 榜位分别 16／13／23；[MinerU](https://github.com/opendatalab/MinerU) 与 [Horizon](https://github.com/Thysrael/Horizon) 是第二天的资料输入与筛选线索。 | 仅两天、抓取时刻不一致，不能报半月排名或星标增量；将 1 月 1 日快照排除。对文档工具可进一步验收页码回链和跨页表格，而非只测可解析率。 |
| 大模型国内 | 12-30／31 四家指定仓库／发布源未命中。窗内孤点：[Moonshot 官方索引](https://www.moonshot.ai/) 12-22 列 [Kimi K3.2 Flash 产品陆续上线](https://www.kimi.com/news/kimi-k3-2-flash)，不等于 API 或开放权重已到；12-31 22:40 [SGLang MiniMax NVFP4 KV 索引](https://github.com/sgl-project/sglang/pull/63407) 合入，是引擎适配。 | 缺连续模型供给材料。不把引擎上游使用的型号或 Kimi 产品上线外推为其他厂商新模型；后续对照有日期的 model ID、API 实际可用范围及许可。 |
| 大模型国际 | 窗内官源孤点：12-17 [Mistral 5 Nano 与 Flash 的预览](https://mistral.ai/news/mistral-5/)，12-18 [Gemini Helium 公告](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/)，12-21 [Claude Opus/Sonnet 5.6 公告](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)。12-29 [Google 月末回顾](https://blog.google/innovation-and-ai/technology/ai/google-ai-updates-december-2026/) 不再计作发布；12-30 [DeepMind RSS](https://deepmind.google/blog/rss.xml) 部分缺失。 | 预览和实际接入分开，样本不足以比较厂商发布密度。末日第三方 [Mistral Large 4 SM107 优化](https://github.com/NVIDIA/TensorRT-LLM/pull/24952) 12-31 17:13 合入，不能作为 Mistral 5 的状态证据。 |
| verl | 12-30 17:54 [分片按块量化 #9598](https://github.com/verl-project/verl/pull/9598)、12-31 09:36 [FSDP 流式传送 DeepSeek V4 #9584](https://github.com/verl-project/verl/pull/9584) 有合入；末日 16:15 [Muon 锁定依赖 #9696](https://github.com/verl-project/verl/pull/9696) 合入，16:24 [Issue #9697](https://github.com/verl-project/verl/issues/9697) 关闭。 | 窗末最清晰的是可部署依赖与传送边界；先比实际权重/scale、首次 rollout 和 optimizer 更新，不把环境可装当作一致性通过。 |
| Agentic RL + Agent-Lightning | 12-30 13:11 [OpenRLHF v0.13.0](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0)、14:40 [AReaL 训推参数对照测试](https://github.com/inclusionAI/AReaL/commit/4528d67c22b78d683bccc1c9376d503f21c04186)；12-31 20:08 [TRL 测试](https://github.com/huggingface/trl/pull/8784) 合入；22:27 [Agent-Lightning #749](https://github.com/microsoft/agent-lightning/pull/749) 待审。 | 有发布、测试和待审三种强度，不能合并为 Agent-Lightning 发版。固定多个 completion，核对路线、奖励及有效样本归属，显式记录丢弃项。 |

## 三、反例、边界与跨界发现

- **状态关闭不是残缺的合入证明。** [NCCL #2753](https://github.com/NVIDIA/nccl/pull/2753) 和 [Megatron #9946](https://github.com/NVIDIA/Megatron-LM/pull/9946) 都是在 12-31 内由待审变关闭，没有合入记录；[verl #9697](https://github.com/verl-project/verl/issues/9697) 则有 [对应的合入](https://github.com/verl-project/verl/pull/9696)。三者不能统一计作完成修复。若后续找到替代提交，应按其真实合入日期另外记录。
- **跨界发现：同一个“顺序”问题落在训练张量、缓存和轨迹三处。** [Ulysses 布局](https://github.com/deepspeedai/DeepSpeed/pull/9437) 需保留逻辑 token，[DSA 索引元数据的 pinned ring](https://github.com/NVIDIA/TensorRT-LLM/pull/24798)（12-31 16:00 合入）需对应正确缓存块，[Agent-Lightning #749](https://github.com/microsoft/agent-lightning/pull/749) 需对应正确 completion。建议故意排列不同长度的可识别样本，一次只改变布局或缓存，核对原始身份是否还原；跑得更快且顺序错不是收益。三套工程的实现不等价。
- **研究证据也按时间分层。** [PanPipe](https://arxiv.org/abs/2612.40826) 首版 2026-12-24 11:36 UTC，讨论跨注意力机制的长上下文流水线；[Coverage Is Not Credit](https://arxiv.org/html/2612.48111v1) 的首版日期为 2026-12-30。前者帮助拆开 work partition 与通信，后者帮助拆开轨迹覆盖和终态贡献；这只是两类可测假设，不是库合入或实测。月界后出现的 GTP 重放或 Async rollout 事项不反记入本半月。

## 四、下期具体可验证问题

1. [SGLang 跨 PD KV scale 提案](https://github.com/sgl-project/sglang/pull/56766) 能否在缓存关闭和开启两组中，对齐同一请求的 K/V、scale 和逐 token logprob？只在开启复用后有差异时，优先检验缓存键与权重版本；否则回查算子精度。
2. [verl #9734](https://github.com/verl-project/verl/pull/9734) 的新副本能否在第一次真实请求前获得与旧副本一致的有效专家权重？用固定请求和全量传送作参考，对照首次输出与首次更新，不以同步速度代替等价。
3. 同一个公开工具任务，在有一个超时 completion 和没有超时两种情况下，[Agent-Lightning #749](https://github.com/microsoft/agent-lightning/pull/749) 所涉 route 是否仍绑定原 completion，TRL 测试是否保留失败分母？不重放失败或换分母时，不比较策略有效性。
4. 同一厂商下一条公告能否同时给出公告时刻、模型 ID、真实接入状态和权重许可？以 [Claude Platform 更新日志](https://platform.claude.com/docs/en/release-notes/overview) 或 [MiniMax 模型更新记录](https://platform.minimax.io/docs/release-notes/models) 做补查，而不把产品回顾当上新。

## 五、引用清单

- 下级参考：2026-12-30 八方向总报、2026-12-31 总报与八份分报、2027-01-01 总报与八份分报中属于 2026-12-31 的带时刻证据。涉及 1 月 1 日的正文与三个次日榜单快照未纳入。
- 工程原始记录：[Megatron 整矩阵放置](https://github.com/NVIDIA/Megatron-LM/commit/9df4f8dbdc6969e5b3c007b6a64aa7a1a529cc1f)、[vLLM PP 缓存](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e)、[DeepSpeed Ulysses #9437](https://github.com/deepspeedai/DeepSpeed/pull/9437)、[FA4 标签](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46)、[TRL #8784](https://github.com/huggingface/trl/pull/8784)。
- 官源孤点与论文：[Moonshot 官方索引](https://www.moonshot.ai/)、[Mistral 5 预览](https://mistral.ai/news/mistral-5/)、[Gemini Helium](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/)、[Claude 公告](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)、[PanPipe](https://arxiv.org/abs/2612.40826)、[Coverage Is Not Credit](https://arxiv.org/html/2612.48111v1)。
