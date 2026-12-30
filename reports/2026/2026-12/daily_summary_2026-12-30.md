# AI 技术雷达日报 — 2026-12-30

统计区间（北京时间）：2026-12-30 00:00 至 2026-12-30 17:19（实际截止 17:19:34，不含结束时刻）。

覆盖缺口：本期只覆盖当天截至上述时刻。国际模型方向的 Google DeepMind RSS 解析失败，Claude 未有单列采集源；限时官网补查未取得可纳入的当期公告。GitHub Trending 快照实采于 17:19:55，晚于截止 21 秒，仅作附注，不作为区间内动态。

口径：下文时刻均为 12 月 30 日北京时间。提交、正式版本标签、论文索引与榜单快照分开计；论文的 13:00 是本次 RSS 记录时间，不等于首发时间。每节条数为方向内去重后的采集候选数，不是编辑选入数，也不跨方向相加。

## 一、今日全局要点（TL;DR）

1. **推理优化同时在缩短 KV 数据路径和特化计算内核。** TensorRT-LLM 16:38 的 [分离式生成 KV 提前接收改动](https://github.com/NVIDIA/TensorRT-LLM/commit/ae05fe2c4d09b20e9f239c40f183f7cca092347e) 和 vLLM 14:34 的 [KV offload 事件构建优化](https://github.com/vllm-project/vllm/commit/b91d7de1985eb2dc070b2eeb2dc6e72a5212e799) 都瞄准数据路径开销，但一个侧重让提前接收与其他工作重叠，一个侧重主机端开销，不能据此比较引擎吞吐。
2. **RL 的确定性需要贯穿请求种子、权重和缓存。** verl 11:13 的 [SGLang 确定性接线](https://github.com/verl-project/verl/commit/9741c711a944db1793bb4953e3bc4e1a6ae492e6) 把种子下沉到单请求；AReaL 14:40 的 [权重对照测试提交](https://github.com/inclusionAI/AReaL/commit/4528d67c22b78d683bccc1c9376d503f21c04186) 则以推理 dtype 对照训练与推理参数。它们提供了两个可分别验证的环节，不等于端到端已经一致。
3. **训练栈要把发布信号与代码演进分开跟。** Megatron 04:42 记录了 [TP Muon Hyperball 提交](https://github.com/NVIDIA/Megatron-LM/commit/c9d54107881150a216deb1bdf54d0f3e1686aa56)；FlashAttention 16:11 有明确的 [FA4 beta46 发布标签](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46)。前者值得核对并行下的更新语义，后者适合作为受控回归的候选版本。
4. **引擎支持是部署证据，不是模型发布证据。** SGLang 15:59 的 [MiniMax 指定形状 FP8 优化](https://github.com/sgl-project/sglang/commit/a0514398a3c5d35c02da02590364d29c5ef3ecba) 给出了具体硬件和 TP 条件；国内指定厂商源未命中，国际又存在信息源缺口，本期不据第三方适配或论文认定模型上新。

## 二、Megatron

**有更新：**6 个公开通道均完成采集，去重 1 条；发布源及所列论文源未命中。

- **优化器，04:42。** [NVIDIA/Megatron-LM #6422 对应提交](https://github.com/NVIDIA/Megatron-LM/commit/c9d54107881150a216deb1bdf54d0f3e1686aa56) 为 Muon Hyperball 增加张量并行实现。本期证据止于代码记录，不意味着已随稳定版发布，也没有窗口内的收敛或性能对照。
- **技术跟踪。** 优先核对约束所用张量维度、全局统计与分片之间的边界，以及优化器状态恢复。用相同初始化、全局 batch 和数据顺序对比 TP1 与 TP2，记录同一步的参数更新范数、loss 和步时；先区分并行语义差异与通信成本，再谈收敛或吞吐收益。

## 三、AI Infra 推理引擎

**有更新：**10 个通道均完成采集，去重 234 条。TensorRT-LLM、SGLang、vLLM 均有仓库更新，三者指定发布源均未命中；其余还包括按关键词筛出的论文候选。

- **TensorRT-LLM：分离式服务和小形状算子是两条线。** 16:38 的 [DeepSeek-V4 分离式生成改动](https://github.com/NVIDIA/TensorRT-LLM/commit/ae05fe2c4d09b20e9f239c40f183f7cca092347e) 涉及 attention-DP 与提前接收 KV 的重叠；15:02 的 [上下文侧改动](https://github.com/NVIDIA/TensorRT-LLM/commit/beee11aadb914e1213e19321865d68d1536c51de) 将 KV 提交和主机准备工作与 GPU 前向重叠。另有 SM103 上 16:55 的 [DeepSeek V4.1 小 M 路由与 O-A 投影调优](https://github.com/NVIDIA/TensorRT-LLM/commit/b5f3e930b6999067222056d344b94d4c7a88dad5)，以及 16:59 的 [六行 mHC 系数 TF32 MMA 改动](https://github.com/NVIDIA/TensorRT-LLM/commit/b8cdb8666e8738c9ff6d1e7c02b35fa5f70d59b1)。后两项是指定形状与硬件的证据，不是通用精度或性能结论。
- **SGLang：硬件分支的支持范围各异。** 15:59 的 [gfx942 小批量 FP8 GEMM 提交](https://github.com/sgl-project/sglang/commit/a0514398a3c5d35c02da02590364d29c5ef3ecba) 加入 MiniMax-M3.1-Flash 的 TP8 形状；15:28 的 [Ascend A5 提交](https://github.com/sgl-project/sglang/commit/5da14ce723b7c3ac6b996e5ebdb27ebdaaa38546) 则支持 DSA 的 MXFP4 KV cache。15:56 的 [小批 prefill 启动预热](https://github.com/sgl-project/sglang/commit/335d02cd96fc13f2d12cc996dc5256cb9421225c) 是另一类取舍：需要分别测服务就绪时间和首请求延迟，不能只看热态吞吐。
- **vLLM：并行正确性与数据路径优化并行推进。** 15:28 的 [MTP 修复](https://github.com/vllm-project/vllm/commit/cf7709fcc01a39eb5b86f65361e297f150f8557b) 针对 prefill 上下文并行叠加数据并行；14:34 的 [KV offload 提交](https://github.com/vllm-project/vllm/commit/b91d7de1985eb2dc070b2eeb2dc6e72a5212e799) 瞄准落存事件构建的 CPU 开销；13:38 的 [Qwen3.5 提交](https://github.com/vllm-project/vllm/commit/8a147644defbeef6b305de7fc14a07c61bac3b58) 融合 TP 集合通信与 GEMM，明确是 CUDA 上的 dense BF16 路径，不能外推到 MoE 或其他精度后端。
- **论文线索，13:00 入索引。** [Aevum](https://arxiv.org/abs/2612.45611) 指向用确定性重放验证推理；[端侧 KV 压缩实证研究](https://arxiv.org/abs/2612.46622) 区分存储容量与运行峰值。两条线索提示评估应同时看结果一致性和瞬时资源水位，而不是只报缓存体积或吞吐均值。
- **技术跟踪。** 固定模型、硬件、拓扑及请求长短比例，分别考察 KV 传输是否离开关键路径、主机事件开销是否下降；记录 p50/p95 首 token 延迟、逐 token 延迟和峰值显存。带 TF32 或低精度的试验另报逐 token 的 logprob 差异，不将性能收益与数值影响混成一个结论。

## 四、AI Infra 训练基础设施

**有更新：**12 个通道均完成采集，去重 7 条；NCCL 与 Triton 的指定提交和发布源均未命中。

- **FlashAttention，16:11。** [FA4 `fa4-v4.0.0.beta46` 发布](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46) 有明确版本标签，但仍是 beta。本期不将标签本身解释为已验证的新硬件覆盖或性能提升；升级评估需固定 CUDA、dtype、mask 和序列形状。
- **DeepSpeed，10:42。** [ZeRO-3 `restart_trace()` 提交](https://github.com/microsoft/DeepSpeed/commit/831d170bc9c76a7976a10a90abed64db5ded12b3) 在参数协调器增加显式的公开入口。它为回归测试提供了一个可定位的调用边界，建议先验证动态执行路径变化时参数协调能否正确恢复；同方向的 10:24 [CPU 非本地归约回退提交](https://github.com/microsoft/DeepSpeed/commit/ef8ffa136aa6461089208279b97c0bc8a042931a) 明确属于推理路径，不当作训练通信加速。
- **论文线索，13:00 入索引。** [BFPS](https://arxiv.org/abs/2612.46190) 的题目将双向折叠前缀扫描与线性注意力的上下文并行相连。值得核对边界状态交换和最长 rank 的耗时，但本期没有足够证据将它泛化到 softmax 注意力。
- **技术跟踪。** FA4 先做冷编译、热态和数值容差三项回归；ZeRO-3 以静态与动态分支各跑一组，观察参数 gather 顺序、峰值显存和步时。不要用单一固定形状代替动态路径验证。

## 五、GitHub Trending

**有更新（快照附注）：**1 个公开通道成功，[GitHub Trending 日榜页面](https://github.com/trending?since=daily) 返回 11 条去重快照。实采时间是 17:19:55，不并入截止 17:19:34 的事件统计；它不是昨日排名，也不是历史星标变化记录。

- **Agent 执行与知识访问值得分开看。** 同一次快照里有 [Hermes Agent](https://github.com/NousResearch/hermes-agent)、[Agent-Reach](https://github.com/Panniantong/Agent-Reach) 和 [RAGFlow](https://github.com/infiniflow/ragflow)。并列出现可以作为选题线索，不能说明功能替代关系或采用率。
- **技能和工作流项目同场出现。** [mattpocock/skills](https://github.com/mattpocock/skills) 与 [impeccable](https://github.com/pbakaus/impeccable) 可用作后续目录对照：核对哪些工作流有独立版本、测试或可复用输入输出，而不是按仓库名判断成熟度。
- **技术跟踪。** 下一次保留同一时点和同一榜单口径的快照，先看重复出现和类别变化；本次数据不含可用于比较的历史星标增量，不外推增长趋势。

## 六、大模型国内

**有更新（论文线索）；指定厂商源未命中。**12 个通道均完成采集，方向内去重 5 条。[DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3/releases)、[Qwen3](https://github.com/QwenLM/Qwen3/releases)、[Kimi-K2](https://github.com/MoonshotAI/Kimi-K2/releases)、[MiniMax-M2](https://github.com/MiniMax-AI/MiniMax-M2/releases) 的指定仓库和发布通道未出现窗口内记录；限定官方域名补查也未得可核实的当期公告。这不代表上述厂商的全部渠道均无变化。数学术语 minimax 命中的候选不作 MiniMax 公司动态。

- **DeepSeek 相关系统研究，13:00 入索引。** [REDKNOT-MLA](https://arxiv.org/abs/2612.46785) 关注 DeepSeek-V4.1-Flash 多 Agent 场景下的跨前缀深层状态复用。它提供了一个可跟踪的复用设计问题，不是 DeepSeek 的模型公告或兼容性承诺。应先核对可复用状态和匹配前提，再设计命中率与输出偏差对照。
- **MiniMax 相关部署研究，13:00 入索引。** [Tandem](https://arxiv.org/abs/2612.46549) 以 MiniMax-H3-Image 和 AMD Ryzen AI MAX+ 395 为对象，讨论统一内存上的双引擎推理；硬件、任务和内存模型都有明确边界，不外推到数据中心多卡部署。
- **Qwen 与 Kimi。** 13:00 索引有 [Codex 与 Qwen 的形式化证明重构研究](https://arxiv.org/abs/2611.31762)，属于应用评估线索，不是 Qwen 版本更新；Kimi 本期没有足以单列的新增证据。后续分别核查厂商发布、模型卡和引擎适配记录，避免把第三方论文中的模型名当作发布日期。

## 七、大模型国际

**部分失败（采集状态：部分缺失）。**计划 10 个通道，9 个成功，去重 3 条。[Google DeepMind RSS](https://deepmind.google/blog/rss.xml) 报 `ParseError4`；[OpenAI 新闻 RSS](https://openai.com/news/rss.xml)、[Meta Llama](https://github.com/meta-llama/llama-models/releases)、[Mistral Inference](https://github.com/mistralai/mistral-inference/releases) 的指定来源未命中。Claude 未单列采集；对 Claude、Gemini 的官方域名补查未验证窗口内的新公告，不据此判定没有更新。

- **长输入与推理成本，13:00 入索引。** [Think Long, Read Once](https://arxiv.org/abs/2612.46915) 的研究问题是推理模型仍需承担随输入长度变化的成本。本期不引述具体倍率或跨模型排序。可固定问题、答案预算与硬件，只改变无关背景长度，以首 token 延迟、总时延和正确率分离输入成本与生成成本。
- **跨域策略优化与评估，13:00 入索引。** [Harmony in Diversity](https://arxiv.org/abs/2605.25443) 提供多域推理策略优化的论文线索；[跨模型安全评估](https://arxiv.org/abs/2601.10527) 涉及 GPT、Gemini 与 Qwen 等，属于外部评估，不是厂商发布。两者均按本期索引记录，不能用来给今天的产品版本定级。
- **技术跟踪。** 优先恢复 DeepMind 官方源的连续覆盖。核验国际模型更新时分清公开公告的日期、具体模型标识与 API 可用范围，在缺失时保留“未证实”的状态。

## 八、verl

**有更新：**6 个通道均完成采集，去重 3 条，均为仓库提交；指定发布与论文源未命中。

- **11:13，确定性接线。** [#9647](https://github.com/verl-project/verl/commit/9741c711a944db1793bb4953e3bc4e1a6ae492e6) 将 `full_determinism` 接到 SGLang 确定性推理，并使用逐请求采样种子。可测试批次重排时同一请求是否复现，但请求级种子不消除 kernel、dtype 或权重同步差别。
- **09:59，缓存标识与清理分离。** [#9230](https://github.com/verl-project/verl/commit/5ce18558edf344140dc046934cca7701e1358741) 解耦 prefix-cache salt 与外部 KV cache 失效，并携带会话 salt。回归时应分别验证同一会话是否按预期复用、跨会话是否隔离，以及权重切换后的缓存行为，不把 salt 视为权重版本检查的替代品。
- **12:22，后端兼容性。** [#9658](https://github.com/verl-project/verl/commit/95bf1ca38de7806a27c69efdf74e35532e8d7347) 修复 gfx950 上 Gluon 线性交叉熵在 Triton 3.9 的执行；证据限于指定组合，不能外推为通用训练性能提升。
- **技术跟踪。** 固定模型快照与提示词，做基线、仅重排批次、仅改变会话 salt 三组对照；报告 token 序列、逐 token logprob 差异、前缀命中和请求延迟，并另测权重切换后的第一批请求。

## 九、Agentic RL + Agent-Lightning

**有更新：**21 个通道均完成采集，去重 60 条，包含代码、发布与论文候选；[Microsoft Agent-Lightning](https://github.com/microsoft/agent-lightning/releases) 的指定仓库和发布源未命中，不用其他 RL 框架的变化替代其状态。

- **OpenRLHF：发布与指标口径要分读。** 13:11 有 [v0.13.0 正式标签](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0)。同日仓库记录中，09:52 的 [动态过滤通过率修复](https://github.com/OpenRLHF/OpenRLHF/commit/ccdf666d4fa1c08271526e9721994d4358152542) 校正每个提示多样本时的分母口径；12:17 的 [score centering 提交](https://github.com/OpenRLHF/OpenRLHF/commit/4a9122e6b3c115fc1e794490e34505100c747f97) 引入分数中心化选项。不能据这些时间相近的提交断定都已纳入标签，也不能把口径变化看作策略效果提升。
- **AReaL：测训练到推理的参数链。** 14:40 的 [FSDP 对照测试](https://github.com/inclusionAI/AReaL/commit/4528d67c22b78d683bccc1c9376d503f21c04186) 以推理 dtype 对比参数；14:39 的 [Intel XPU 端到端测试提交](https://github.com/inclusionAI/AReaL/commit/adde9a4be83d6a6cc069f6c11dcfc8b7d2528920) 覆盖磁盘权重更新。两条都是测试覆盖信号，不是参数、采样和输出自动全等的证明。
- **算法线索，13:00 入索引。** [Deleted Rare Successes](https://arxiv.org/abs/2612.45716) 将重要性比率掩码与低频成功轨迹保留联系起来；[Privileged Critics](https://arxiv.org/abs/2612.46772) 指向 critic 使用额外信息的问题。应拆分量化目标：前者看过滤前后稀有成功保留率，后者核验 critic 所用信号是否只在训练侧可见。
- **技术跟踪。** 固定同一批 rollout，先按提示与 completion 复算通过率，再分别考察 score centering 和比率掩码对优势分布、低频成功样本与训练方差的影响；确认指标可比后再开在线试验。

## 十、跨方向综合观察

1. **引擎竞争的共同问题是等待，解法取决于瓶颈在哪。** 分离式服务以 KV 传输和主机准备与计算重叠为目标；offload 做的是事件构建成本；FA4 与各硬件特化路径属于算子问题。建议按「启动／首请求、稳态、长尾」分别画出时间开销，先验证本地瓶颈，再选择优化项。
2. **训推一致性应分阶段验收。** 先核对传输后的权重与 dtype，再固定批次和逐请求种子比对 token 与 logprob，最后把批次、并行布局、缓存和数值路径逐项加回。对比时固定一批样本，标明偏差首次出现的阶段；不把单一配置的结果外推到其他硬件与拓扑，参数一致也不能替代行为一致。
3. **观测口径可以比算法改动更早解释指标变化。** RL 的通过率分母、有效样本过滤与推理的峰值显存都容易被单一汇总数字遮蔽。建议保留分子分母、过滤前后分布、峰值发生阶段，再把新算法和旧版本放在同一口径下比较。
4. **部署证据与上新证据必须分仓记录。** 架构适配、特定卡型优化和论文使用的模型都能触发技术跟踪，但正式模型、API 或权重发布仍应由厂商的对应公告或版本记录确认；本期的模型源缺口不用于判断技术进展停滞。

## 附：子报告清单

本期八个方向合并在同一份日报中。公开来源通道按「成功／计划」列示，仓库提交、发布、RSS 与快照分别计通道；同一来源可在多个方向复用。

| 方向 | 公开来源通道 | 去重候选 | 覆盖说明 |
| --- | ---: | ---: | --- |
| Megatron | 6／6 | 1 | 有更新；发布源未命中 |
| AI Infra 推理引擎 | 10／10 | 234 | 有更新；三引擎发布源未命中 |
| AI Infra 训练基础设施 | 12／12 | 7 | 有更新；NCCL、Triton 指定源未命中 |
| GitHub Trending | 1／1 | 11 | 仅 17:19:55 快照，晚于截止，作附注 |
| 大模型国内 | 12／12 | 5 | 论文线索有更新；指定厂商源未命中 |
| 大模型国际 | 9／10 | 3 | 部分失败：DeepMind RSS 解析错误 |
| verl | 6／6 | 3 | 有更新；均为仓库提交 |
| Agentic RL + Agent-Lightning | 21／21 | 60 | 有更新；Agent-Lightning 指定源未命中 |
