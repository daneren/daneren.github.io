# 技术雷达日报（全方向汇总）— 2027-01-02

统计区间（北京时间）：2027-01-01 07:30 至 2027-01-02 07:30（截止；精确区间 2027-01-01 07:30:13 至 2027-01-02 07:30:13，左闭右开）。  
覆盖：Megatron、AI Infra 推理、AI Infra 训练、GitHub Trending、国内大模型、国际大模型、verl、Agentic RL + Agent-Lightning，八份分报均已生成。自动采集覆盖未报错；FastChat 指定源无命中，国内外厂商新模型公告未核实，Claude 不在自动新闻源而由定向补查，Trending 周榜仅 14 席、三榜在截止后数十秒抓取。PR 的活动时间、arXiv 索引时间、榜单快照时间均不等同于首次发布时刻。

## 一、今日全局要点（TL;DR）

1. **推理升级先测缓存生命周期。** [vLLM 的待写 KV 保护](https://github.com/vllm-project/vllm/pull/78797)（01-01 14:25）、[SGLang 的 HiSparse 投机钩子门控](https://github.com/sgl-project/sglang/commit/3cc47920c5a418356ebf00e3741bbe9c89c1aab4)（01-01 20:34）、[TensorRT-LLM 冷前缀恢复 preflight](https://github.com/NVIDIA/TensorRT-LLM/pull/25033)（提交 01-02 00:32）是不同边界的主线证据。先固定模型和请求比较冷、热、热+分离三组，检查 scale、索引和 logprob；任一组不一致即推翻「只影响性能」的预期。
2. **精度、通信配置要验到实际消费点。** [Megatron 非量化导出 dtype](https://github.com/NVIDIA/Megatron-LM/pull/11132)（提交 01-01 14:12）和 [DeepSpeed 子进程组超时](https://github.com/deepspeedai/DeepSpeed/pull/9476)（提交 01-01 14:24）均有合入证据，但分别只覆盖导出与参数传播。独立重载逐参数检查 dtype、对新组检查实际超时；只证明进程能启动，不足以验收。
3. **Agent 训练的失败样本不能从分母消失。** [Agent-Lightning #750](https://github.com/microsoft/agent-lightning/pull/750)（01-01 19:18，开放）提议部分计数不取满分；[verl #9756](https://github.com/verl-project/verl/pull/9756)（01-01 19:36，开放）关注全拒绝 ESS。固定公开题集，把正确、部分正确、无效、超时都计入并用独立终态复核；若提升只在排除失败后出现，不能宣称训练更稳。
4. **本期不把索引、榜单或计费变化当新模型。** 四家国内厂商指定仓库及多个国际厂商指定源未命中；[Gemini 官方计费说明](https://aistudio.google.com/docs/whats-new-gemini-3.8) 有 2027-01-01 的日期级变更，缺北京时间精确时刻。[周榜](https://github.com/trending?since=weekly)仅采到 14 席，跨榜同现反映不同统计尺度，不构成历史升降。

## 二、Megatron

7 个渠道、51 条按链接去重记录。唯一采到的提交是 [ModelOpt 非量化导出修复](https://github.com/NVIDIA/Megatron-LM/commit/ff7fe98d1575d9a9b7a676e6919e83e8aa011e3a)（01-01 14:12）。建议把权重 dtype、参数值和重载一次推理拆开验；不能外推到量化导出。[官方 Release](https://github.com/NVIDIA/Megatron-LM/releases) 和四个 arXiv 分类在本方向无命中。

MFSDP v2 的 [优化器状态卸载和预取 #9975](https://github.com/NVIDIA/Megatron-LM/pull/9975)（01-01 17:20）与 [图内存复用 #11154](https://github.com/NVIDIA/Megatron-LM/pull/11154)（01-02 00:34）均开放。[按 token loss + PP #9970](https://github.com/NVIDIA/Megatron-LM/pull/9970)（01-01 16:32，开放）和 [已关闭、未见合入证据的部分图议题 #9977](https://github.com/NVIDIA/Megatron-LM/pull/9977)（01-01 16:14）不能用一条「PP 已支持」概括。最小验收取有效 token 不等的微批，对照无 PP 的 loss 分母和参数梯度；对预取另看首次图捕获、实际峰值与稳态等待时间。

## 三、AI Infra 推理引擎

16 个渠道、1,854 条按链接去重记录，包含大量活动 PR，四引擎均未见新 Release。vLLM 的 [pause 与在途 KV load 修复](https://github.com/vllm-project/vllm/pull/77969)（01-02 01:23，已合入）关注缓存所有权，[权重直载的 KV scale 默认值 #78449](https://github.com/vllm-project/vllm/pull/78449)（01-01 15:09）仍开放。SGLang 的 [gpt-oss SM120/BF16 KV 默认 FA4](https://github.com/sgl-project/sglang/commit/fdcc10c123002d529252840d190e0f2f3b0f255a)（01-01 20:46）是限定后端组合，不代表所有模型。TensorRT-LLM 的 [Qwen MTP 行裁剪](https://github.com/NVIDIA/TensorRT-LLM/commit/700486b4a4c1d84e14939698cc638870095a7cc9)（01-02 02:20）是主线代码，而 [稀疏 attention metadata v2 + MTP-Eagle #25017](https://github.com/NVIDIA/TensorRT-LLM/pull/25017)（01-02 03:59）是提案；不能拿前者为后者背书。FastChat 的 [仓库](https://github.com/lm-sys/FastChat)、[PR](https://github.com/lm-sys/FastChat/pulls)、[Release](https://github.com/lm-sys/FastChat/releases) 全窗口未命中。

验证优先级是冷/热/热+PD 分离逐 token 对照、offload × pause 竞争下最终状态，以及投机接受序列准确性；本次未取得组合复现。论文索引 [DChord](https://arxiv.org/abs/2612.49951)（01-01 13:00，2026-12 编号）可作为 schema 合法率与投机接受效率联合评估的线索，不代表引擎已采用。

## 四、AI Infra 训练基础设施

16 个渠道、36 条去重记录，四仓库 Release 均无新增。DeepSpeed [#9476](https://github.com/deepspeedai/DeepSpeed/pull/9476) 已合入，将初始化超时传入新组；与外层作业超时是两个验收对象。NCCL 的 [按 NVML 参数建模 PCIe #2782](https://github.com/NVIDIA/nccl/pull/2782)（01-02 03:52）和 [双节点 AllReduce 动态 FP32 输入检查 #2783](https://github.com/NVIDIA/nccl/pull/2783)（01-02 04:55）均开放；一个是模型假设，一个是正确性护栏，尚无性能数据。Triton [TMA wait pending #10567](https://github.com/triton-lang/triton/pull/10567)（01-01 10:10，开放）应以边界块输出和实际等待指令验证；FlashAttention 本体仅见 [Windows 编译告警 #1748](https://github.com/Dao-AILab/flash-attention/pull/1748)（01-01 17:55，关闭），不据此写发布。唯一论文索引 [PGT-I](https://arxiv.org/abs/2507.11683) 的已查版本为 2025-09-15，作时空 GNN 数据管线背景。

## 五、GitHub Trending

3 个渠道，54 个榜位、49 个去重项目。日榜 15 席、周榜 14 席、月榜 25 席；[日](https://github.com/trending?since=daily) / [周](https://github.com/trending?since=weekly) / [月](https://github.com/trending?since=monthly) 分别在 01-02 07:30:40、07:30:42、07:30:47 抓取，均晚于采集截止而作为快照附带。可见的差别是日榜 [Firecrawl](https://github.com/firecrawl/firecrawl)（3）做网页入口、周榜 [MinerU](https://github.com/opendatalab/MinerU)（3）做文档入口；[agent-sprite-forge](https://github.com/0x0funky/agent-sprite-forge)（周 1/月 4）、[Horizon](https://github.com/Thysrael/Horizon)（周 2/月 8）在两时间尺度同现。传统工具 [OSV-Scanner](https://github.com/google/osv-scanner)（日 9）、[Ladybird](https://github.com/LadybirdBrowser/ladybird)（日 10）也是反例，不把榜面一概视为 Agent 热度。分报保留原名次和语言；没有历史同口径对照，不报涨幅或连续上榜天数。

## 六、大模型国内

12 个渠道、3 条去重记录均为论文索引。DeepSeek-V3、Qwen3、Kimi-K2 与 MiniMax-M2 的指定仓库和 Release 无命中。补查 [DeepSeek API](https://api-docs.deepseek.com/updates/)、[Qwen 博客](https://qwen.ai/blog?id=qwen3.7)、[Kimi 平台](https://platform.kimi.com/docs/changelog)、[MiniMax 模型日志](https://platform.minimax.io/docs/release-notes/models)，未取得落在窗口内的厂商新模型、预告或开放权重原始条目。这是已查渠道的结论，非断言产品无变化。[Bandit minimax 论文](https://arxiv.org/abs/2612.50388)（01-01 13:00 索引）不属于 MiniMax 发布；[TensorRT-LLM 的 Qwen MTP 主线提交](https://github.com/NVIDIA/TensorRT-LLM/commit/700486b4a4c1d84e14939698cc638870095a7cc9)（01-02 02:20）也不证明 Qwen 有新权重。后续分别核对公告绝对时刻、API model ID、权重与许可证。

## 七、大模型国际

10 个自动渠道、3 条去重论文索引。[OpenAI 新闻](https://openai.com/news/rss.xml)、[DeepMind RSS](https://deepmind.google/blog/rss.xml)、[Meta Llama](https://github.com/meta-llama/llama-models) 与 [Mistral 指定仓库](https://github.com/mistralai/mistral-inference) 无窗口内官方模型条目。补查 [Claude Platform 日志](https://platform.claude.com/docs/en/release-notes/overview) 可找到 Sonnet 5.6 的 ID 线索，对应 [2026-12-21 旧公告](https://www.anthropic.com/claude-opus-5-6-and-sonnet-5-6)，未确认本期新增或实际接入条件。[Gemini 3.8 Flash 定价](https://aistudio.google.com/docs/pricing) 标记 2027-01-01 起 context caching 一项价格变化，缺时区与时刻，不能当精确窗口内事件或发布。研究层面的 [PAREX](https://arxiv.org/abs/2612.50363) 和 [Stop-Harm 预测](https://arxiv.org/abs/2612.50663)（均 01-01 13:00 索引）应在同一权重、题集、预算下对照长题错误率，不把 token 变少视为能力提升。

## 八、verl

8 个渠道、40 条去重记录，6 条开放 Issue 和 34 条 PR 活动，无采到主线提交、新 Release 或本方向论文。[引导工具调用轨迹差异 #9750](https://github.com/verl-project/verl/issues/9750)（01-02 01:03）是开放报告，量级未独立验证；[VLM FSDP2 预取次序 #9709](https://github.com/verl-project/verl/issues/9709)（01-01 13:36）也待复现。优先看 [流式分片权重引擎 #9605](https://github.com/verl-project/verl/pull/9605)（01-01 21:33，开放）和 [EP 本地 Qwen expert MXFP8 导出 #9502](https://github.com/verl-project/verl/pull/9502)（01-01 13:37，开放）：传输吞吐不是一致性证据。待验的是新副本首请求前专家 ID、逻辑权重与 scale 对照全量初始化是否匹配，再比逐 token logprob；当前没有结果可关闭该跟踪项。

## 九、Agentic RL + Agent-Lightning

29 个渠道、85 条去重记录。Agent-Lightning [#750](https://github.com/microsoft/agent-lightning/pull/750)（01-01 19:18）是唯一 PR 且仍开放，无新提交或版本。已合入的是 TRL [Gemma 4 assistant-only loss #8493](https://github.com/huggingface/trl/pull/8493)（01-02 00:34）和 DeepSpeedExamples [按请求窗口计量](https://github.com/microsoft/DeepSpeedExamples/commit/c4048ea5df47c5a832c882eb969d3aba3f9c5ba6)（01-01 11:36）；前者应验角色掩码，后者防止口径改变被误判为提速。[OpenRLHF top-k #1579](https://github.com/OpenRLHF/OpenRLHF/pull/1579)（01-01 14:12）、[AReaL 冻结采样 mask #1934](https://github.com/areal-project/AReaL/pull/1934)（01-01 13:14）与 [ROLL padding/GAE #48](https://github.com/alibaba/ROLL/pull/48)（01-02 01:54）均待审，反映训练需保留真实有效 token 与采样支持。回访的独立终态对照未得到公开复现；不要从示例或开放 PR 推出生产效果。

## 十、跨方向综合观察

**把实际执行的状态写进验收。** [Megatron 的导出修复](https://github.com/NVIDIA/Megatron-LM/pull/11132)、[vLLM 异步 KV 所有权](https://github.com/vllm-project/vllm/pull/77969) 和 [verl 版本化快照 RFC](https://github.com/verl-project/verl/issues/8919) 分别落在离线工件、请求态缓存和在线权重版本。建议用同一固定请求串联三个断点：导出后 dtype 与摘要、接流前版本及 scale、首请求逐 token logprob。若第一处一致而第三处不一致，再隔离缓存与调度，不将问题直接归于量化；不同框架的独立变更并不证明已互操作。

**视野外线索：GPU 仿真可能提供可测的环境终态。** [Warp](https://github.com/NVIDIA/warp) 在 01-02 07:30:42 的 [周榜](https://github.com/trending?since=weekly) 第 14，与 [Agent-Lightning #750](https://github.com/microsoft/agent-lightning/pull/750) 的部分计数议题没有集成证据，但可相互启发：固定公开、无副作用任务和种子，用 CPU 参考与 GPU 仿真比较终态离散判据，再对照自动奖励；若接近阈值时两个终态判定不同，应先修评估，不因仿真吞吐更高而直接训练。榜单截面只用于发现线索。

## 附：子报告清单

以下渠道数为本次自动采集的方向内公开渠道计数；定向网页补查未并入该数。八份 Markdown 均已生成，未发现缺稿。

| 方向 | Markdown 附件名 | 公开渠道数 | 去重记录数 |
|---|---|---:|---:|
| Megatron | `megatron_2027-01-02.md` | 7 | 51 |
| AI Infra 推理 | `ai_infra_inference_2027-01-02.md` | 16 | 1,854 |
| AI Infra 训练 | `ai_infra_training_2027-01-02.md` | 16 | 36 |
| GitHub Trending | `github_trending_2027-01-02.md` | 3 | 49 |
| 大模型国内 | `llm_cn_2027-01-02.md` | 12 | 3 |
| 大模型国际 | `llm_intl_2027-01-02.md` | 10 | 3 |
| verl | `verl_2027-01-02.md` | 8 | 40 |
| Agentic RL + Agent-Lightning | `agentic_rl_2027-01-02.md` | 29 | 85 |
