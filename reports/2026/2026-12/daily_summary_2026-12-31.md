# AI 技术雷达日报（全方向汇总） — 2026-12-31

统计区间（北京时间）：2026-12-30 17:19 至 2026-12-31 14:32（实际起止 2026-12-30 17:19:34、2026-12-31 14:32:29，不含截止时刻）。

覆盖：八个方向均有独立分报。按方向计 101 个计划公开通道，99 个完整返回、2 个部分返回（vLLM／SGLang 的 PR 更新各触及三页上限）。国内厂商指定仓库和发布源未命中，国内候选皆为论文索引；国际方向指定源 0 条，Claude 无独立采集通道，限时补查未验证到当期公告。日、周、月榜为截止后不足一分钟的实采快照，单列，不记入区间内事件。下面的条数是方向内按链接去重的候选，同一变更的 PR 与提交可能各占一条，跨方向不相加。论文所示 13:00 是 RSS 索引记录，不等于首发时间。

## 一、今日全局要点（TL;DR）

1. **应把前缀命中的输出正确性加入服务验收。** 12-30 21:23 的 [vLLM DeepSeek-V4.1 修复](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) 指向流水线并行叠加前缀缓存命中的精度下降。最小复核：固定权重、输入和采样，比较 PP1／PP 多阶段各自冷缓存与热命中的逐 token logprob；如果目标拓扑上命中与冷基线已经一致，或提交前后差值没有改变，不将问题归因于这一修复。
2. **模型权重的放置、分片和传送需分别验收，不靠一个吞吐数字。** 12-31 10:13 的 [Megatron 路由专家整矩阵放置](https://github.com/NVIDIA/Megatron-LM/commit/9df4f8dbdc6969e5b3c007b6a64aa7a1a529cc1f) 指向 Muon 步的局部通信；12-30 17:54 的 [verl 分片量化导出](https://github.com/verl-project/verl/commit/be6529b29c719143df920c3779a75481583677f1) 和 12-31 11:53 的 [DeepSpeed AffineIR relay](https://github.com/microsoft/DeepSpeed/commit/e2a46dc2cddd8714370a577c190ed2a97ee8fc8f) 则分别影响目标张量表示与跨机流量。先核对同一逻辑张量的 shape、值与 scale，再记录各阶段字节和显存；若只有跨网字节减少而峰值或最慢 rank 步时更差，不承诺端到端收益。
3. **RL 指标改善可能只是聚合口径改变。** 12-30 18:29 的 [OpenRLHF 按 optimizer step 聚合](https://github.com/OpenRLHF/OpenRLHF/pull/1532)、22:21 的 [TRL 异步 rollout 指标快照](https://github.com/huggingface/trl/pull/9130) 和 12-31 10:56 的 [AReaL GRPO 样例调整](https://github.com/areal-project/AReaL/pull/1945) 是不同层面的变化。用同一批 rollout 对照聚合、策略版本及实际参数更新；若训练参数和有效样本不变而曲线移动，应先解释记录方式，不写成策略提升。
4. **部署特化、开源热度与厂商发布是三类证据。** 12-31 13:14 的 [TensorRT-LLM CSA2 变更](https://github.com/NVIDIA/TensorRT-LLM/pull/24384) 有指定模型、硬件与形状条件；12-31 14:32:55 抓取的 [GitHub 日榜](https://github.com/trending?since=daily) 是快照。两者都不能弥补模型通道未命中；只有带绝对时间与模型标识的一手公告或标签才改变发布判断。

## 二、Megatron

**有更新：**7 个通道完整返回、去重 84 条。仓库记录 4 条、PR 更新 80 条；[Release](https://github.com/NVIDIA/Megatron-LM/releases) 与定向论文源未命中。

- **Muon 与量化接口有已合入证据。** 12-31 10:13 的 [GTP 整矩阵放置提交](https://github.com/NVIDIA/Megatron-LM/commit/9df4f8dbdc6969e5b3c007b6a64aa7a1a529cc1f) 使路由专家的指定 Muon 更新可避免跨 rank 重构矩阵，不表明整个训练步无通信。04:03 的 [TE 自定义 recipe 提交](https://github.com/NVIDIA/Megatron-LM/commit/76c5e132fe60ed7610b65654c0da23643fc69977) 增加不绑格式的入口，也不等于所有低精度实现已等价。
- **MFSDP 和内核还在补边界。** 12-31 13:31 的 [非 LSA、非均匀集合通信回退 NCCL 提案](https://github.com/NVIDIA/Megatron-LM/pull/11110) 与 14:27 的 [延后释放权重提案](https://github.com/NVIDIA/Megatron-LM/pull/9946) 分别针对能力和缓冲生命周期；12:04 的 [KDA／fused DSA 确定性 PR](https://github.com/NVIDIA/Megatron-LM/pull/10883) 尚待审，不能外推到全栈逐位确定。
- **技术跟踪。** 续查上一期 TP Muon 的更新范数问题时，固定公式、权重和专家路由，只改矩阵 owner；单测通信量、rank 偏斜和恢复后的第一步。如果恢复后同一逻辑专家的更新偏离，就不把布局变化当作等价提速。

## 三、AI Infra 推理引擎

**有更新，部分缺失：**16 个通道中 14 个完整、2 个部分返回，去重 1,068 条。vLLM 与 SGLang 的 PR 通道有分页上限；[FastChat 仓库](https://github.com/lm-sys/FastChat) 的指定提交、PR、发布未命中，四个引擎的当期 Release 源也未命中。

- **vLLM：组合正确性胜于只看命中率。** 12-30 21:23 的 [PP × prefix-cache 精度修复](https://github.com/vllm-project/vllm/commit/77d4caa00b6b6c3e9b0a319e3ca435318a4fb68e) 涉及输出；22:52 的 [offload block extra keys 修复](https://github.com/vllm-project/vllm/pull/65786) 涉及异步清理后状态保留。分别测试前缀命中前后的 logprob 和 offload 键／块的一致性，不把两个回归混成一次 benchmark。
- **SGLang、TensorRT-LLM：形状与硬件明确才可选测试。** SGLang 12-31 13:00 的 [Blackwell MXFP4 MoE 形状扩展](https://github.com/sgl-project/sglang/commit/285c3f9fe85c6f94d7580b2752dff7982d7830d0) 与 14:27 的 [gfx942 GLM-5.4 tiles](https://github.com/sgl-project/sglang/commit/fb81322ceae42c27ff269ed9744f57b39a68c541) 是不同后端；TensorRT-LLM 13:14 的 [SM103/CEP2 长 prompt Top-512](https://github.com/NVIDIA/TensorRT-LLM/pull/24384) 与 14:20 的 [最大生成 batch drafter 调优](https://github.com/NVIDIA/TensorRT-LLM/pull/24938) 分别看 TTFT 和生成。13:08 的 [dashboard 更新](https://github.com/NVIDIA/TensorRT-LLM/commit/7f6096d6c07041c9a191c467488c7cba1c021529) 不是发版。
- **论文与跟踪。** 12-31 13:00 入索引的 [MoE 投机解码加速问题](https://arxiv.org/abs/2612.47734) 和 [分离式 Agent 服务 KV 复用](https://arxiv.org/abs/2612.48021) 提供受控变量：按请求形状记录接受率、有效复用和排队，不用总体均值遮盖 p95。待审的 [SGLang KV scale 跨 PD 传输（12-30 22:23）](https://github.com/sgl-project/sglang/pull/56766) 则应先验收块与 scale 的配对，避免更快但用错状态。

## 四、AI Infra 训练基础设施

**有更新：**16 个通道完整返回，去重 70 条。四个指定 Release 源均未命中；NCCL 只有 PR 更新。

- **FlashAttention／Triton。** 12-31 12:29 的 [SM100 确定性 packed MHA 反向](https://github.com/Dao-AILab/flash-attention/pull/3400) 按文档长度分流；11:01 的 [Triton AMD WMMA 布局修复](https://github.com/triton-lang/triton/commit/fe69c02563356f7bcf0212d7f734700f97c1c8fe) 修的是单 warp／batched 布局 round-trip。分别用变长梯度参考与编译／运行差分验证，不拿目标硬件以外的数组测量证明收益。
- **NCCL／DeepSpeed。** 12-31 02:16 的 [splitShare NVLS lazy buffer PR](https://github.com/NVIDIA/nccl/pull/2753) 尚待审。DeepSpeed 08:31 的 [AutoEP combine 张量生命周期修复](https://github.com/deepspeedai/DeepSpeed/pull/9105) 已合入；09:54 的 [affine_transfer 配置入口](https://github.com/microsoft/DeepSpeed/commit/26269716421d275ea5cb9e25de897e05da6908e7) 与 11:44 的 [增量元素同步 PR](https://github.com/deepspeedai/DeepSpeed/pull/9447) 分属已合入／待审。验收需覆盖实际第一步通信、空专家、顺序变化及高低变化率，而非配置加载成功。
- **论文与跟踪。** 13:00 入索引的 [PanPipe](https://arxiv.org/abs/2612.40826) 提出跨注意力机制的序列流水线研究问题。固定总 token 改变长度偏斜，可分开诊断 kernel 工作划分、通信和流水空泡；不宣称论文里的方案已经出现在上述库。

## 五、GitHub Trending

**有更新，仅作快照附注：**3 个通道返回 52 个榜位，跨榜去重 43 个仓库。日榜 16 席、周榜 13 席、月榜 23 席；分别于 12-31 **14:32:55 / 14:32:58 / 14:33:03** 抓取，均在统计截止之后。分报保留日榜前 10、周榜实有 13 个位次（未补造第 14–15），不与其他时点拼接。

- **运行规范和垂直技能。** [cursor/plugins](https://github.com/cursor/plugins) 日榜第 1、月榜第 19；[agent-sprite-forge](https://github.com/0x0funky/agent-sprite-forge) 日／周第 2、月榜第 11，说明三窗同次可见。其接入层和领域工作流的用途不同，不能据位次估计采用规模。
- **值得追的输入基础设施。** [MinerU](https://github.com/opendatalab/MinerU) 日榜第 10、周榜第 7；[Horizon](https://github.com/Thysrael/Horizon) 周榜第 1、月榜第 10。分别考察文档结构还原与技术证据聚合的原文可回链性。榜面来源：[日榜](https://github.com/trending?since=daily)、[周榜](https://github.com/trending?since=weekly)、[月榜](https://github.com/trending?since=monthly)。

## 六、大模型国内

**有更新（仅论文候选），指定厂商源未命中：**12 个通道完整返回，去重 4 条。[DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3/releases)、[Qwen3](https://github.com/QwenLM/Qwen3/releases)、[Kimi-K2](https://github.com/MoonshotAI/Kimi-K2/releases)、[MiniMax-M2](https://github.com/MiniMax-AI/MiniMax-M2/releases) 的指定仓库／发布通道未命中；限时官方域名索引补查未核实当期模型发布、预告、开放权重或 API 上线。

- **区分旧论文与新模型。** 12-31 13:00 入索引的 [Qwen3 对比激活干预](https://arxiv.org/abs/2608.03892) 是 2026 年 8 月编号的研究，[Kimi K2.5 技术报告](https://arxiv.org/abs/2602.02276) 为 2026 年 2 月编号；不以重复索引报上新。另两条候选的 minimax 是数学术语，没有证据归入 MiniMax 厂商线。
- **补查与跟踪。** 官域索引找到 [Kimi K3 定价页](https://www.kimi.com/resources/kimi-k3-pricing)，没有可据以纳入本窗的绝对时间和变化证据，故不计动态。优先跟踪带日期和具体模型 ID 的公告／模型卡，再按 API、预览和开放权重分记状态。引擎适配另记，不替代厂商公告。

## 七、大模型国际

**指定源未命中：**10 个计划通道均返回，去重 0 条。[OpenAI 新闻 RSS](https://openai.com/news/rss.xml)、[DeepMind RSS](https://deepmind.google/blog/rss.xml)、[Llama Releases](https://github.com/meta-llama/llama-models/releases)、[Mistral Inference Releases](https://github.com/mistralai/mistral-inference/releases) 等未命中；DeepMind 没有再报上期解析错误，不证明抓取全量。Claude 无独立采集通道，对 [Anthropic 新闻域](https://www.anthropic.com/news) 和 Google／DeepMind 的限时索引补查未验证到当期公告。

- **框架支持不作发布。** 12-31 02:04 的 [TRL AsyncGRPO 适配提交](https://github.com/huggingface/trl/commit/c59cb4cf72e4271dc5187292b1e6ac0cd9fde54d) 以及 14:20 更新的 [TensorRT-LLM SM103 优化 PR](https://github.com/NVIDIA/TensorRT-LLM/pull/24997) 都提及 Mistral Large 4，后者待审。两者提供部署研究线索，不是 Mistral 本窗上新的证据。缺乏足够的当期模型和论文数据，暂不作模型排序或能力比较。

## 八、verl

**有更新：**8 个通道完整返回、去重 82 条（提交 3、PR 70、Issue 9），指定 [Release](https://github.com/verl-project/verl/releases) 和论文源未命中。

- **已合入，权重传送路径变细。** 12-30 17:54 的 [#9598](https://github.com/verl-project/verl/pull/9598) 统一分片取得接口并支持按块量化；12-31 09:36 的 [#9584](https://github.com/verl-project/verl/pull/9584) 在 FSDP 分片后流式传送 DeepSeek V4 权重。验证需覆盖 block scale 跨分片边界与目标布局拼接，不因内存峰值下降就认为行为等价。
- **风险跟踪，非已解决。** 12-31 12:51 的 [Muon 锁定依赖报告](https://github.com/verl-project/verl/issues/9697)、12:12 的 [SGLang/Megatron MoE 对齐跟踪](https://github.com/verl-project/verl/issues/9684) 与 14:19 的 [rollout 重启、版本 fencing 和有界重放 PR](https://github.com/verl-project/verl/pull/8856) 分别涉及环境、样本行为和恢复语义。沿用上期固定请求种子的思路，但先比较同步权重／scale、路由与逐 token 分数，再考察换权、缓存和重启的版本归属。

## 九、Agentic RL + Agent-Lightning

**有更新：**29 个通道完整返回、去重 412 条。Agent-Lightning 指定提交及 Release 未命中，只有 12-31 08:32 的 [rollout 列表参数 PR #748](https://github.com/microsoft/agent-lightning/pull/748) 与 12-30 17:31 的 [Dual-Clip PPO 文档 PR #747](https://github.com/microsoft/agent-lightning/pull/747) 开放，不作版本或算法更新。

- **先对齐样本边界和训练账本。** [OpenRLHF 线性注意力打包修复（12-30 18:28）](https://github.com/OpenRLHF/OpenRLHF/pull/1556) 影响样本状态边界，[TRL 指标快照（12-30 22:21）](https://github.com/huggingface/trl/pull/9130) 影响异步观测时点。对照打包和独立样本的输出，并复算固定版本的每步 loss／KL，不从单一总体曲线判断稳定性。
- **研究与工程连接。** 12-31 13:07 的 [TRL 自持循环 Agent 蒸馏 PR](https://github.com/huggingface/trl/pull/9315) 待审；13:00 入索引的 [Coverage Is Not Credit](https://arxiv.org/abs/2612.48111) 和 [PAGE](https://arxiv.org/abs/2612.48089) 提醒区分工具步骤的可见覆盖和可验证贡献。在固定任务中核对同一轨迹的动作 mask、工具观察、最终状态和 teacher 版本；若训练成功率建立在遗漏失败轨迹上，不认定策略更强。

## 十、跨方向综合观察

1. **显式核对异步状态的所有权。** vLLM 的 KV 键保留、DeepSpeed 的 event 张量生命周期与 verl 的 rollout 版本栅栏分属不同系统，但应共享验收顺序：先对齐逻辑身份、版本和最后消费者，再看重叠带来的延迟变化。最小对照先用同步参考，只打开一次 overlap 或一次缓存路径；若差异已在同步基线出现，就回查格式和布局，不先归责异步执行。
2. **把资源消耗分阶段。** Muon 优化器阶段、AffineIR 的跨机数据流、推理缓存与 TTFT 是不同指标。建议用同一负载分别记录传输字节、准备时间、峰值、最慢 rank／请求 p95 与输出偏差；若网络下降但瓶颈移到 relay 或最慢 rank，应保留反例。
3. **视野外线索：科学文档的内容验收与序列化分开。** 12-31 13:00 入索引的 [PaperGlass](https://arxiv.org/abs/2612.48894) 与 12-31 日／周快照的 [MinerU](https://github.com/opendatalab/MinerU) 可启发一个便宜的检验：用同一批公开文档，分别比对事实和页码回链、Markdown／JSON 结构有效性、进入 Agent 上下文的 token。若序列化能通过而表格证据被漏掉，不能用输出可解析代替正确性。该检验尚未执行，不主张两项目已有集成。

## 附：子报告清单

八份分报均有原稿。公开来源通道按本次完整／部分／计划列出；同一来源可用于不同方向，不将相加结果当作唯一来源数。

| 方向 | Markdown 附件名 | 公开来源通道（完整／部分／计划） | 去重候选 |
| --- | --- | ---: | ---: |
| Megatron | `megatron_2026-12-31.md` | 7／0／7 | 84 |
| AI Infra 推理引擎 | `ai_infra_inference_2026-12-31.md` | 14／2／16 | 1,068 |
| AI Infra 训练基础设施 | `ai_infra_training_2026-12-31.md` | 16／0／16 | 70 |
| GitHub Trending | `github_trending_2026-12-31.md` | 3／0／3 | 43（快照项目） |
| 大模型国内 | `llm_cn_2026-12-31.md` | 12／0／12 | 4 |
| 大模型国际 | `llm_intl_2026-12-31.md` | 10／0／10 | 0 |
| verl | `verl_2026-12-31.md` | 8／0／8 | 82 |
| Agentic RL + Agent-Lightning | `agentic_rl_2026-12-31.md` | 29／0／29 | 412 |
