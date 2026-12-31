# AI 技术雷达日报（全方向汇总）— 2027-01-01

北京时间采集区间：**2026-12-31 14:32 至 2027-01-01 07:30（截至 07:30:13，不含截止时刻；实际起点 14:32:29）**。八方向均有分报，指定公开采集通道 101 个，未报告通道错误。六个方向有更新或榜单快照；国内、国际大模型指定源各 0 条，官方补查未确认窗口内新增。GitHub Trending 是启动后 07:30:44–07:30:51 的实时快照，不计作窗口内事件。PR 和 Issue 时刻为采集到的活动时间，未注明的时刻均为北京时间。

## 一、今日全局要点（TL;DR）

1. **低精度上线先核对计算路径，再比较精度格式。** 12-31 17:35 [SGLang #63532](https://github.com/sgl-project/sglang/pull/63532) 合入 MXFP8 边界对齐，20:28 [TensorRT-LLM #24988](https://github.com/NVIDIA/TensorRT-LLM/pull/24988) 合入未量化 KV 保持 BF16/FP16 的修复。用固定值、scale 和混合 batch 验收中间计算与输出；如果同格式在下溢或非有限输入上仍分歧，就不能把同名精度当成兼容。
2. **并行优化要在第一次执行与版本切换后测，而不只看稳态。** 12-31 17:46 [DeepSpeed #9437](https://github.com/deepspeedai/DeepSpeed/pull/9437) 已合入 Ulysses 序列布局修复；01-01 05:52 [Megatron #11142](https://github.com/NVIDIA/Megatron-LM/pull/11142) 仍在处理部分 CUDA Graph 重算可能引用旧权重。用 eager 参考连跑两步，比对实际 token 布局和第二步更新；若 eager 已经偏离，先查布局或同步，不把差异归于图捕获。
3. **异步 RL 的失败路径不能改变训练分母而不留痕。** 01-01 01:33 [verl #9061](https://github.com/verl-project/verl/pull/9061) 待审，针对取消后的 rollout group；12-31 22:27 [Agent-Lightning #749](https://github.com/microsoft/agent-lightning/pull/749) 待审，针对 completion 和专家路线错配。最小对照是同一组多 completion 中取消一条，只变取消事件，核对组与完成项身份、奖励分母和逐 token logprob；其余样本错配时，平均奖励更高也不是策略进步。
4. **模型端无核实新增，不用部署动向补足发布清单。** 12-31 21:30 [DeepSeek V4.1 Flash SM107 适配提案](https://github.com/NVIDIA/TensorRT-LLM/pull/24593) 和 17:13 [Mistral Large 4 NUMA 复制改动](https://github.com/NVIDIA/TensorRT-LLM/pull/24952) 一个待审、一个已合入，均是引擎证据。只有出现带日期、型号及接入/权重状态的第一方资料，才改变本期模型判断。

## 二、Megatron

覆盖 7 个公开通道、52 条 PR 更新；[仓库提交](https://github.com/NVIDIA/Megatron-LM) 和 [Release](https://github.com/NVIDIA/Megatron-LM/releases) 本窗未命中，不把 PR 写成主线交付。

- **动态 CP 先比真实 token 和最慢 rank。** 01-01 06:20 的 [数据域分块](https://github.com/NVIDIA/Megatron-LM/pull/11146)、[按 rank 建运行时组](https://github.com/NVIDIA/Megatron-LM/pull/11145) 与 [packing 时补齐](https://github.com/NVIDIA/Megatron-LM/pull/11143) 都在待审。固定真实 token、改变样本长度偏斜和最后微批有效比例，分别记录 padding、建组和通信等待；若后两项吞掉省下的计算，不算端到端获益。
- **MFSDP v2 的权重归属继续跟踪。** 12-31 21:22 [延后释放权重 #9946](https://github.com/NVIDIA/Megatron-LM/pull/9946) 从上一期的待审变成关闭，未标合入；01-01 02:58 [内外 DP stream 收尾梯度 #11130](https://github.com/NVIDIA/Megatron-LM/pull/11130) 仍待审。下一轮找替代变更，并在固定分片和参数下核对梯度收尾以及对共享参数的零计数口径。

## 三、AI Infra 推理引擎

覆盖 16 个公开通道，去重 2,075 条（vLLM、SGLang、TensorRT-LLM 有提交及 PR 活动；[FastChat](https://github.com/lm-sys/FastChat) 的指定渠道未命中）。四家 Release 本窗均无命中，不能把主线代码当现有安装版本。

- **缓存的收益与出错可观测性一起量。** 01-01 03:21–03:24，vLLM 已合入 [跨 chunk 的触发节流](https://github.com/vllm-project/vllm/pull/79021) 和 [合并连续块的存储通知](https://github.com/vllm-project/vllm/pull/78940)；03:17 的 [promotion 失败原因计数](https://github.com/vllm-project/vllm/commit/217461bfb6db2c0a9d3d7c23183f108d80fa2d2f) 提供更细观测。用重复前缀和不共享前缀各一组，取消一条请求并核对结果、块引用与 TTFT p95；通知下降但失败变多不是收益。
- **专用内核只在目标配置谈结论。** 01-01 01:49 [TensorRT-LLM #24956](https://github.com/NVIDIA/TensorRT-LLM/pull/24956) 已合入 SM103 视觉注意力的 BF16 FA4。06:42 [SGLang #57820](https://github.com/sgl-project/sglang/pull/57820) 是 AMD 上 QSA 与 FP8 KV 写入的待审融合，两者硬件、算子和精度条件不同。上一期的 [跨 PD KV scale 跟踪项](https://github.com/sgl-project/sglang/pull/56766) 本窗没有新活动；验证先对比单引擎 KV 值、scale 与索引，再开启 PD 分离和复用。

## 四、AI Infra 训练基础设施

覆盖 16 个公开通道和 33 条去重记录，四家 Release 未命中。[FlashAttention SM100 TMEM 等待提案](https://github.com/Dao-AILab/flash-attention/pull/3447)（01-01 01:02）仍待审；[Triton AMD 布局保护](https://github.com/triton-lang/triton/pull/13416)（00:26）是编译器待审项。前向多跑一致和后向参考梯度是不同指标；新 kernel 须单测架构、形状边界和回退。

- **DeepSpeed 两条合入覆盖不同配置。** 12-31 17:46 的 [Ulysses HF 布局 #9437](https://github.com/deepspeedai/DeepSpeed/pull/9437) 应在相同 pack 的 Q/K/V 上对照 token 顺序和梯度；20:14 的 [ZeRO-3 singleton DP #9286](https://github.com/deepspeedai/DeepSpeed/pull/9286) 应用预分片参数验证单成员组实际走完第一次更新。不能以常规多卡训练通过代替。
- **NCCL 续查未证实落地。** 12-31 16:51，[splitShare NVLS lazy buffer #2753](https://github.com/NVIDIA/nccl/pull/2753) 由待审转为关闭，未标合入。下一期找替代提交；测试覆盖子组第一次 collective，而不止建组成功。[PanPipe](https://arxiv.org/abs/2612.40826)（初稿 2026-12-24 11:36 UTC，窗口外）只提供长上下文流水线研究背景，不等于这些库已使用该方案。

## 五、GitHub Trending

3 个通道、39 个去重项目。北京时间 **07:30:44** [日榜](https://github.com/trending?since=daily) 采得 11 条、分报列前 10；**07:30:46** [周榜](https://github.com/trending?since=weekly) 仅 14 条，第 15 条缺；**07:30:51** [月榜](https://github.com/trending?since=monthly) 23 条，只作跨度对照。不得用它们回填 12-31 榜单或估计历史增星。

- [agent-sprite-forge](https://github.com/0x0funky/agent-sprite-forge) 日 1、周 2、月 4 指向有明确产物的 Agent 技能；[MinerU](https://github.com/opendatalab/MinerU) 日、周均为 4，指向可结构化的文档输入。最小验收分别看内容可编辑性、表格完整性和证据回链，不用榜位代替功能评估。
- 周榜第 12 的 [OR-Tools](https://github.com/google/or-tools) 与月榜第 2 的 [basalt](https://github.com/jesdga95/basalt) 是非同类观察：前者是约束求解，后者是 Blackwell 本地推理。榜单并非评价两者性能或证明它们有本期版本。

## 六、大模型国内

12 个指定公开通道均未命中。官源补查未确认窗口内发布、权重开放或预告：[DeepSeek API 更新](https://api-docs.deepseek.com/updates/)、[Qwen 官方案例公告](https://qwen.ai/blog?id=qwen3.8)、[Kimi 官方产品公告](https://www.kimi.com/news/kimi-k3-2-flash)、[MiniMax 模型更新记录](https://platform.minimax.io/docs/release-notes/models) 所见条目或属窗口外，或不足以给出窗口内绝对时间。12-31 22:40 已合入的 [MiniMax NVFP4 KV 索引存储改动](https://github.com/sgl-project/sglang/pull/63407) 只说明引擎维护进展。跟踪具体模型 ID 的首次可用时间、API 入口和开放许可；没有官方来源不作排名。

## 七、大模型国际

10 个指定公开通道均未命中；Claude 额外补查，不计入固定通道数。未核实窗口内新增：[Google 12 月回顾](https://blog.google/innovation-and-ai/technology/ai/google-ai-updates-december-2026/) 日期 12-29，是回顾；[Claude 两个 5.6 型号公告](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6) 为 12-21；[Mistral 5 公告](https://mistral.ai/news/mistral-5/) 12-17 标为预览；[OpenAI 模型说明](https://help.openai.com/en/articles/9624314-model-release-notes) 可查到 12-11 的旧 API 条目；[Meta 模型 Release](https://github.com/meta-llama/llama-models/releases) 未命中。只有当 API model ID、地域或预览资格、权重许可由第一方实际披露，才调整相应状态。

## 八、verl

8 个公开通道、76 条去重记录；[Release](https://github.com/verl-project/verl/releases) 无新增。上一期的 [Muon 依赖 Issue #9697](https://github.com/verl-project/verl/issues/9697) 于 12-31 16:24 关闭，16:15 的 [#9696](https://github.com/verl-project/verl/pull/9696) 已合入；用干净锁定环境验一步参数更新，不把依赖可导入当作正确性。

- **换权先看基线，再看吞吐。** 12-31 22:34 的 [新建或扩缩 rollout 副本重新播种 #9734](https://github.com/verl-project/verl/pull/9734) 与 01-01 01:27 的 [流式 checkpoint #9605](https://github.com/verl-project/verl/pull/9605) 均待审。用新副本首个请求对照原副本，先核权重、scale、路由与 logprob；关闭缓存仍偏离时优先查权重基线。
- **问题报告与修复状态分开。** 12-31 19:39 的 [多轮异步熵异常 #8250](https://github.com/verl-project/verl/issues/8250) 和 17:49 的 [FSDP2 VLM 预取 #9709](https://github.com/verl-project/verl/issues/9709) 仍开放。前者先看样本年龄和取消率，后者先看预取缓冲是否被真实 forward 消费；不能将两个症状都归因于异步。

## 九、Agentic RL + Agent-Lightning

29 个公开通道、106 条去重记录。Agent-Lightning 只有 [#749](https://github.com/microsoft/agent-lightning/pull/749) 的窗口内待审活动，无独立提交或 [Release](https://github.com/microsoft/agent-lightning/releases) 命中。12-31 20:08 [TRL #8784](https://github.com/huggingface/trl/pull/8784) 合入替身 vLLM 测试覆盖 AsyncGRPO 入口；这只能说明测试覆盖到训练入口与协议，不能外推真实性能。

- **数据和指标的身份是训练验收的一部分。** 12-31 20:53 [TRL 训练消费步 #9211](https://github.com/huggingface/trl/pull/9211) 与 01-01 01:52 [OpenRLHF 不同日志键下的 rollout 对齐 #1483](https://github.com/OpenRLHF/OpenRLHF/pull/1483) 仍待审。下一轮配对 completion、policy version、训练步、失败标识和奖励，不只按同一个 prompt 聚合。
- **论文不是本期发布。** 新增论文源未命中；[Coverage Is Not Credit](https://arxiv.org/html/2612.48111v1)（2026-12-30 v1）用作上一期问题的背景：步骤覆盖与真实结果分开计。测试应保留成功、失败、取消分母；只因缺少失败样本而上升的成功率不会支持改善判断。

## 十、跨方向综合观察

1. **先确认状态属于谁，再度量重叠收益。** 图重放中的权重 [Megatron #11142](https://github.com/NVIDIA/Megatron-LM/pull/11142)、低精度 KV 的 scale [vLLM #78449](https://github.com/vllm-project/vllm/pull/78449)（01-01 03:29 待审）和训练组的取消语义 [verl #9061](https://github.com/verl-project/verl/pull/9061)，适合统一成可逆的小对照：同步参考、单次状态切换、比较逻辑身份，再开 overlap。若在同步参考已不同，先回查输入掩码与布局；若仅切换时不同，再看版本栅栏与缓存失效。
2. **视野外线索：用约束求解器检查 Agent 的最终排程。** 周榜 [OR-Tools](https://github.com/google/or-tools) 和窗口外 [工具贡献审计研究](https://arxiv.org/html/2612.48111v1) 提供一条无需相信自评分的小实验：让算法只提出同一公开排程题的候选，由已知约束和目标函数独立打分，并保留原始尝试数量与超时。若工具调用变少但可行率下降，不能称更有效；若约束过于简单或终态并不可形式化，这套验证不能外推。没有证据表明两项目已实际集成。

## 附：子报告清单

| 方向 | 可用 Markdown 原稿 | 公开通道数 | 指定源去重记录 |
| --- | --- | ---: | ---: |
| Megatron | `megatron_2027-01-01.md` | 7 | 52 |
| AI Infra 推理 | `ai_infra_inference_2027-01-01.md` | 16 | 2,075 |
| AI Infra 训练 | `ai_infra_training_2027-01-01.md` | 16 | 33 |
| GitHub Trending | `github_trending_2027-01-01.md` | 3 | 39 |
| 大模型国内 | `llm_cn_2027-01-01.md` | 12 | 0 |
| 大模型国际 | `llm_intl_2027-01-01.md` | 10 | 0 |
| verl | `verl_2027-01-01.md` | 8 | 76 |
| Agentic RL + Agent-Lightning | `agentic_rl_2027-01-01.md` | 29 | 106 |
