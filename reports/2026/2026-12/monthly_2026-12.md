# AI 技术雷达月报 — 2026 年 12 月

统计区间：**2026-12-01 至 2026-12-31（北京时间）**，从 2026-12-01 00:00 起，至 2027-01-01 00:00 截止，不含截止时刻。

**覆盖：部分。** 按期号复盘有 12-30、12-31 两个完整纳入复盘统计的日期（2/31）；连续事件计划仅覆盖 12-30 00:00 至月底。12-01 至 12-29 缺连续采集计划；W49–W52 周报与 12 月下半月报提供零散的窗内证据，不当作缺失日的连续记录。月初核对：12-01 无带时的边界事件；W49 提及一条当天 Kimi tokenizer 更新，但未给可直接复核的原始链接，不把它计入确认项，也不纳入 11 月材料。月末核对：从 1 月 1 日期号只取 12-31 午夜前事件，如 22:27 的 [Agent-Lightning 待审 #749](https://github.com/microsoft/agent-lightning/pull/749)，1 月 1 日的 PR 和榜单不纳入。12-30 国际模型部分缺失，12-31 推理两个 PR 通道分页截断；缺少 12 月上半月独立原稿。本报不是全月事件总量、厂商空窗率或增长率统计。

## 一、重点和分阶段观察

1. **这个月最有落地价值的，是把兼容能力写成“配置组合能否正确跑完”的清单。** [Megatron Core Releases](https://github.com/NVIDIA/Megatron-LM/releases) 可定位 0.21.0，周报又记录了 MFSDP v2、MoE 和图捕获的持续演进。12-31 同时看到 [MFSDP v2 延后释放权重提案](https://github.com/NVIDIA/Megatron-LM/pull/9946) 最终关闭、[DeepSpeed singleton DP](https://github.com/deepspeedai/DeepSpeed/pull/9286) 确认合入。版本标签和个案并不矛盾：版本给出可测的基线，而稀少配置仍需明确覆盖。
2. **模型发布、可用方式和后端实现开始需要三份台账。** 月初 [Qwen4-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B) 可查到开放权重，12-14 [DeepSeek V4.1-Flash-1214](https://api-docs.deepseek.com/news/news261214/) 写明 Web、App 和 API 上线，12-17 [Mistral 5 Nano/Flash](https://mistral.ai/news/mistral-5/) 是预览。月底的引擎适配不自动改变任何一项。对选型先核 model ID、权重许可、API 和硬件，再比较预算。
3. **异步 RL 的定向测试增加，端到端因果证据仍稀疏。** 月末 [verl 固定逐请求种子](https://github.com/verl-project/verl/commit/9741c711a944db1793bb4953e3bc4e1a6ae492e6) 与 [TRL 训练入口的替身服务测试](https://github.com/huggingface/trl/pull/8784) 有合入。12-23 [The Goodhart mirage](https://arxiv.org/html/2612.39507v1) 和 12-30 [Coverage Is Not Credit](https://arxiv.org/html/2612.48111v1) 给出独立的测量反例：自动判分和动作覆盖不能等同于正确结果或真实贡献。建议将两个验证层并列，而不是由软件测试通过推断策略提升。

## 二、八方向趋势

| 方向 | 月内证据与覆盖 | 对工程判断的影响 |
| --- | --- | --- |
| Megatron | W51 和 W52 都记录 Core 0.21.0；[官方 Release 列表](https://github.com/NVIDIA/Megatron-LM/releases) 可确认版本存在，但两周报的具体日期不一致，不使用签名日期当发布时间，也不计两次。12-31 10:13 的 [GTP whole-matrix 专家放置](https://github.com/NVIDIA/Megatron-LM/commit/9df4f8dbdc6969e5b3c007b6a64aa7a1a529cc1f) 是窗口内独立提交。 | 迁移时先定同一逻辑张量的更新语义，分别测 DP、CP、PP、EP 和稀疏专家角落。图捕获与分片不是一个开关，不将未证实的版本日期混入因果链。 |
| AI Infra 推理 | W49 至 W52 记录引擎发布和 PD、分层 KV 的演进；末日 [vLLM PP × prefix-cache 修复](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) 在 12-30 21:23 有提交，[SGLang MXFP8 格式边界](https://github.com/sgl-project/sglang/pull/63532) 与 [TensorRT-LLM FMHA 计算位宽](https://github.com/NVIDIA/TensorRT-LLM/pull/24988) 在 12-31 17:35、20:28 有合入。待审的 [跨 PD KV scale](https://github.com/sgl-project/sglang/pull/56766) 初步证据为 12-30 22:23。 | 配置选择以能否匹配块／scale／权重版本为前提；扫不同批次和冷热/复用状态，核 p95 与逐 token 输出。两处 PR 分页截断，不从计数判引擎速度或开发优劣。 |
| AI Infra 训练 | W50–W52 的 FA4 预发行系列是开发信号，月底可直接确认 12-30 16:11 的 [beta46 标签](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46)。12-31 17:46 [DeepSpeed Ulysses 布局](https://github.com/deepspeedai/DeepSpeed/pull/9437) 合入，16:51 [NCCL splitShare #2753](https://github.com/NVIDIA/nccl/pull/2753) 只关闭。12-24 11:36 UTC 的 [PanPipe v1](https://arxiv.org/abs/2612.40826) 是窗内长上下文研究。 | 回归覆盖 packed layout、空尾形状和第一次通信。Triton 后端和 FA4 专用路径须针对硬件单独测试；论文证明的问题设置不能直接推导已发布库的收益。 |
| GitHub Trending | W49/50 侧重技能目录与本地引擎，W51/52 继续记录上下文工具；月末 12-31 的 [同次日／周快照](https://github.com/trending?since=weekly) 中 [MinerU](https://github.com/opendatalab/MinerU) 是 #10／#7，[Horizon](https://github.com/Thysrael/Horizon) 周 #1；[12-31 当次日榜](https://github.com/trending?since=daily) 的 [cursor/plugins](https://github.com/cursor/plugins) 是 #1。 | 榜单只为项目发现，不跨不同抓取时刻比较热度。下游可测结构恢复和证据回链、技能版本可移植性，不把榜位当线上可靠性。 |
| 大模型国内 | [MiniMax 模型日志](https://platform.minimax.io/docs/release-notes/models) 记录 12-03 的 M4；[Qwen4-35B-A3B 权重](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的官源可核实，索引日期 12-04 不等同仓库首次创建。12-14 [DeepSeek API 公告](https://api-docs.deepseek.com/news/news261214/)、12-22 [Moonshot 官方索引](https://www.moonshot.ai/) 的 Kimi K3.2 Flash 产品上新分别是不同可用方式。 | 可以确认若干单点，不能把月底仓库未命中扩写成全月或全部厂商无更新。Kimi 产品可用不自动证明 API 或开放权重。 |
| 大模型国际 | 官源有 [Mistral 5 预览](https://mistral.ai/news/mistral-5/)（12-17）、[Gemini Helium](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/)（12-18）、[Claude Opus/Sonnet 5.6](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)（12-21）。[Google 月末回顾](https://blog.google/innovation-and-ai/technology/ai/google-ai-updates-december-2026/)（12-29）不重复计；月底 DeepMind RSS 曾解析失败，Meta 没有足以单列的可定位新发布。 | 比较 API、预览资格和权重证据，而非汇总文章标题数。月底 [TensorRT-LLM Mistral Large 4 SM107 #24952](https://github.com/NVIDIA/TensorRT-LLM/pull/24952) 的 12-31 17:13 合入仍只属部署。 |
| verl | W49–W52 记录 rollout 调度与权重重排问题；月底 12-30 17:54 [分片按块量化 #9598](https://github.com/verl-project/verl/pull/9598)、12-31 09:36 [DeepSeek V4 FSDP 流式传送 #9584](https://github.com/verl-project/verl/pull/9584)、16:15 [Muon 锁定依赖 #9696](https://github.com/verl-project/verl/pull/9696) 都有合入；22:34 [新副本重新播种 #9734](https://github.com/verl-project/verl/pull/9734) 尚待审。 | 用全量同步做参考，在重启或换权后比较逻辑专家／scale／首次请求。依赖成功解析、快照传送成功和 PPO 数据有效不是同一阶段。 |
| Agentic RL + Agent-Lightning | 12-30 13:11 [OpenRLHF v0.13.0](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0) 是正式标签，反例于「早期周报样本少即项目停滞」；12-31 20:08 [TRL #8784](https://github.com/huggingface/trl/pull/8784) 已合入替身验证，22:27 [Agent-Lightning #749](https://github.com/microsoft/agent-lightning/pull/749) 待审。 | 评估分开看框架协议、真实服务误差和策略贡献。轨迹覆盖、完成项身份及训练消费步均要可追溯，异常路径不从分母中静默消失。 |

## 三、反例与跨界发现

- **代码、版本和测量口径会分别改变。** 12-31 [Muon Issue 关闭](https://github.com/verl-project/verl/issues/9697) 有对应修复；同日 [NCCL #2753](https://github.com/NVIDIA/nccl/pull/2753) 和 [Megatron #9946](https://github.com/NVIDIA/Megatron-LM/pull/9946) 关闭不能当作合入。W51/W52 的 Core 0.21.0 日期差也说明先核 tag 与发布时间字段，再统计。没有厂商一手证据的频次不作为月度结论。
- **把等价性检查移到接口，而不只在端到端平均。** [DeepSpeed 布局合入](https://github.com/deepspeedai/DeepSpeed/pull/9437) 处理数据表示，[verl 权重分块](https://github.com/verl-project/verl/pull/9598) 处理传输表示，[TRL 测试](https://github.com/huggingface/trl/pull/8784) 覆盖输入输出交互。共同的可证伪实验：固定小 batch，从布局、权重和 completion 三个边界分别复算最终值，保持同步参考；若失败最早发生在接口前，后端优化不是真因。未执行此类跨框架对照，不主张已有集成。
- **验证器和文档解析都有“结构正确、内容不对”的反例。** [Goodhart 研究](https://arxiv.org/html/2612.39507v1) 比对基准的自动评分与经审计的有效解；[MinerU](https://github.com/opendatalab/MinerU) 的结构化用途可引出相同测试思路：用公开少样本，分别检验文件可读、页码回链、表格证据与最终答案。如果只证明 JSON 合法或 pass@k 上升，却没有经独立校验的最终结果，就不能当作真实提高。

## 跟踪复盘与下期观察

按期号统计的覆盖复盘，仅 12-30、12-31 两个期号。推理候选条次 1,302、Agentic RL 472，不可视为全月或去重的合入数；两天国内方向 9 条候选主要是论文索引，不能用来计厂商上新。国际模型一日 DeepMind RSS 解析失败、另一日指定源未命中；vLLM 与 SGLang 的 PR 各有一次分页不全。MFSDP v2、组合正确性、MoE 低精度、训推版本同步和验证器可靠性有直接证据，端侧实测、服务证明、权重安全与更广泛模型发布时间仍欠覆盖。

1. **补查建议（尚未配置）：**将公开的 [Claude Platform 更新日志](https://platform.claude.com/docs/en/release-notes/overview) 视作当前 RSS 短板的独立候选，用下一次样本核条目日期、API model ID 与接入范围，和 [Anthropic 公告](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6) 的发布时间分栏。只有来源能持续给日期和产品状态才建议纳入，未改变正式采集源。
2. **组合正确性：**固定权重、输入与采样，比较 cold prefix、hot prefix、再加 PD 分离三组的 KV scale、索引与逐 token logprob；若没有单独保留分母及有效缓存键，不判断 [跨 PD scale](https://github.com/sgl-project/sglang/pull/56766) 已闭环。
3. **权重与恢复：**在 [新 rollout 副本重播种](https://github.com/verl-project/verl/pull/9734) 有进一步结果后，与全量传送和未重启对照，核第一条请求的专家权重、scale 与 logprob；若偏差仅在重启后出现，先排查版本和初始片，而不是提高带宽。
4. **独立验收奖励：**用少数公开可判题保留全量 attempts 与超时，分别核试题可行、规则分数和可验证终态；若 [Goodhart](https://arxiv.org/html/2612.39507v1) 所提示的误判在独立复查中不存在，再调整对判分的信心，不从单条曲线定算法胜负。

## 四、引用清单

- 下级资料：2026-W49（仅 12 月内日期）、W50、W51、W52 周报；12 月下半月报与其带时证据。不假定覆盖完整月初、月中或月末榜单历史。
- 原始工程记录：[Megatron Releases](https://github.com/NVIDIA/Megatron-LM/releases)、[FA4 beta46](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46)、[vLLM 组合路径提交](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e)、[DeepSpeed Ulysses](https://github.com/deepspeedai/DeepSpeed/pull/9437)、[verl FSDP 流式传送](https://github.com/verl-project/verl/pull/9584)、[OpenRLHF 标签](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0)。
- 原始模型和研究：[Qwen 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B)、[DeepSeek API 公告](https://api-docs.deepseek.com/news/news261214/)、[MiniMax 模型记录](https://platform.minimax.io/docs/release-notes/models)、[Claude 5.6 公告](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)、[PanPipe](https://arxiv.org/abs/2612.40826)、[工具贡献审计](https://arxiv.org/html/2612.48111v1)、[Goodhart 基准审计](https://arxiv.org/html/2612.39507v1)。
