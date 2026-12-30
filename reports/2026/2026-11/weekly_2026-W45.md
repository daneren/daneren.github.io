# AI 技术每周进展汇总 — 2026-W45

**周期**：2026-10-31 ~ 2026-11-06
**生成时间**：2026-11-06 08:00 (Asia/Shanghai)
**数据来源**：daily_reports/*_2026-11-06.md（📄 标注均来自当周日报）

---

## 1. Megatron / 训练框架

- **Megatron Core 0.20.0（10/29 发布，本期边界）是路线声明**：完整支持 DeepSeek V4、mHC、GDP、Wide Residual、MTP-only 训练，加 FSDP v2（含 hybrid ZeRO）与 GTP，明确押注 hybrid + MTP + 稀疏注意力 📄
- **batch invariance 升格为系统级不变量**：#8602（sigmoid 路由 Triton top-k）、#8645（squared ReLU + MXFP8 融合）、#7798（MXFP8/NVFP4 MoE train-gen parity）三条并行推进，驱动力是 RL 的 rollout/learner 数值对齐 📄
- **多 stream 内存生命周期是本周 bug 高发区**：4 条修复同一根因模式（#8666 / #8823 / #8850 / #8637）——对象在一个 stream 释放、另一个 stream 仍在读，**不报错只算错** 📄
- **配置系统「去全局化」破坏性重构**：#8234 / #8205 / #8851 / #8558 / #8401 / #9031 组成流水线，把巨型 config 拆为 Model / DDP-FSDP / FaultTolerance / Checkpoint / Tokenizer 独立容器；对内部 fork 影响最大 📄
- **指标口径被系统性校正**：#7972（DSv4 attention FLOPs）、#5993（packed-schedule 真实 token 计数）、#7132（overlapped gather 下 LayerWise norm）、#8844 → 历史 MFU 数据可能不可直接比较 📄
- **推理侧转入生产运维期 + PR 队列治理**：MInf token 级 snapshot（#8137）、prefix caching 拆类（#5119）+ 4 条 P2 生产修复；1,467 个开放 PR 逼出配额制（#8781 / #9007 / #9003） 📄

## 2. AI Infra — 推理

- **vLLM v0.33.0：平台跳迁 + 硬性弃用 CUDA 12.9**（927 commits / 389 人），全面转 PyTorch 2.14 + CUDA 13.0；集群驱动栈与自定义 plugin 需立即盘点 📄
- **SGLang v0.5.23：low-latency 模式的 megakernel/monokernel** 把整个 decode step 编成一个 persistent kernel，单用户 decode 提升 GB300 +44% / MI350X +75%，代价是与模型结构强绑定（目前仅 DeepSeek-V4.1-Flash） 📄
- **TensorRT-LLM 本期无 release，主干清技术债**：推进 SM103/Rubin 路径（GLM-5.2 NVFP4 on Rubin、MiniMax-M3 Rubin），checkpoint I/O policy 有 BREAKING 变更、KV cache manager V1 退场 📄
- **PD 分离瓶颈从算力转向网络**：ARK（大象流路由）/ DolphinRouting（二值路由）/ OCS（光电路静态配置）/ cμ（KV 容量调度）四篇同期，KV cache 传输调度成为下一阶段吞吐主约束 📄
- **投机解码有理论最优目标**：TVP 证明接受率 = 1 − TV 距离，用 TV 训 drafter 可匹配或超过 CE/KL —— 低成本可立即 A/B 📄
- **量化战场转向 MXFP4/NVFP4 原生存算**：vLLM LUT-B + MXFP8、Jet-QSparse NVFP4 + FP4 QK、MXCode VQ↔MX 桥接、TRT-LLM NVFP4 KV exemption 四条路线同指「不要 dequant 回 FP16」 📄
- **端侧/单机大模型四条线并进**：Paged Experts（消费级卡跑超显存 MoE，比 CPU offload 快 30×）、HyPAIC（HBF 单机 1T MoE）、GAAC（无损 KV 压缩）、Layer-wise CPU-GPU Scheduling 📄

## 3. AI Infra — 训练

- **flash-attention 本周动作最大**：CuTe 后端从硬编码迁到 typed config + explicit benchmark + autotune（#2735 → #2743 → #2733/#3044/#3054），同一次编译可按 H100/B200/GB300/SM120 下发不同调度 📄
- **Blackwell FP8 长头维度 attention 即将可用**：MXFP8 × hd256 整套 forward/backward/autograd（#3122–#3130）+ beta38 的 hd256 确定性反向 dQ 信号量优化；另 #3137 修了 KV cache 静默漏 append（正确性风险） 📄
- **CLC（cluster launch control）在 Blackwell 上默认化**：flash-attention #3062 让 SM100 causal forward 默认走 CLC，Triton #12639 同步把 CLC coordinate ranges 暴露给 LLVM → 已过验证期，成为 baseline 假设 📄
- **Triton 重心：正确性工具 + 低精度数据通路**：ConSan 补齐 async-copy mbarrier 语义、Gluon 打通 FP6 的 TMA/tcgen05 shared tile；#12212 的 BC breaking lowering 变更需防回归（本周 73 个新 PR） 📄
- **NCCL 下一步是弹性而非带宽**：22 个 PR 中 suspend/resume、checkpoint 支持、IB 恢复、状态丢失修复占大半；`contrib/tide` 的 FSDP2 布局感知 collective（#2563）是最值得单跟的一个 📄
- **DeepSpeed 一周 60 个 PR，bug 密度暴露结构性问题**：主体是 ZeRO offload 状态残留/重复分配/生命周期错配，说明 state machine 复杂度过高；生产用 ZeRO offload 的团队值得拉一次 v0.19.9+ nightly 📄
- **确定性训练被系统性补齐**：flash-attention #3143 补 hd256 确定性反向（Hopper）、DeepSpeed #8917 加 opt-in deterministic execution policy —— RL/对齐训练 bit-wise 复现从「能用但不敢开」转正 📄

## 4. GitHub Trending

- **Agent Skills 是本周唯一超级主线**：周榜 16 席中 7 席是 skills 仓库，日榜 15 席中 5 席带 “skills” 字样（anthropics / google / mattpocock / scenario-labs / ConardLi 同期集体发力）；「技能」已从概念变成分发单位 📄
- **榜首 t3code（pingdotgg）周增 +14,580**，总星 48.2k，TS 编码 agent/代码协作工具；obra/superpowers 总星破 313k（+5,565），skills 框架已成熟 📄
- **「AI 味」成了明确的产品敌人**：pbakaus/impeccable（+10,921，总 103.9k）、Nutlope/hallmark（+7,622）、Leonxlnx/taste-skill（+5,935）三个项目合计吸星约 2.4 万 —— agent 瓶颈从「写得对」转向「好不好看」 📄
- **记忆与并行是 agent 基础设施两个抓手**：thedotmack/claude-mem（+8,822，跨会话记忆，兼容 Claude Code/OpenClaw/Codex/Copilot）与 max-sixty/worktrunk（+1,261，worktree 隔离跑并行 agent），对应 agent 的时间/空间维度扩展 📄
- **厂商把产品能力做成 skill 分发**：cloudflare/security-audit-skill 是大厂首次以 skill 形式发布安全审计能力，且强调结论可机器验证，此模式可能被复制 📄
- **新面孔**：morluto/rea（月增 43 万，逆向工程 agent 化）、milind-soni/OpenMausBot（+5,847，开源 Grok Bot + 虚拟机）、calesthio/OpenMontage（+3,743，agentic 视频制作，700+ skill 文件） 📄
- ⚠️ **数据可信度**：Trending 不做去重与真实性校验（t3code +1.46 万、rea 月增 43 万等异常值），本期 web_search 不可用未能交叉核实 —— 相对排名可信，绝对数字存疑 📄

## 5. LLM 国内

- **本周无新基座模型，但四家同月下了同一个赌注：Agent 运行时 + 插件市场**。DeepSeek（harness + superagent）、Qwen（qwen-code + MM-Plugins + plugins-hub）、MiniMax（minimax-code + MiniApps + Code-Plugins + OpenAgentCore）、Kimi（kimi-code + kimi-agent-sdk）；四家合计 20+ 仓库 7 天内有推送 📄
- **路线实质分化**：MiniMax OpenAgentCore 走「厂商中立」（让别人用自家模型跑 Codex/Claude Code，做层不做点）；Qwen open-computer-use 走操作系统级接入；Kimi TCSExam 走可验证性；DeepSeek 走自研全栈 + 方法论输出 📄
- **MoE 推理的「安全债」首次被量化（本周唯一会直接改变工程实践的结论）**：SafeStart 证明「少激活专家」这类公认无损加速会削弱拒绝有害请求能力（15–28% 解码加速但带安全代价），过去验证只看准确率 → 上线前必须补越狱/拒绝率回归 📄
- **稀疏注意力成本模型被两篇论文同时重写**：Multi-layer Indexer 与 LeanSparse 独立得出「DSA 类架构长上下文成本中心是 indexer（全量扫描 + 完整历史 keys 驻留 GPU），不是注意力计算」→ 推翻「稀疏注意力 = 省 KV 显存」叙事 📄
- **基准设计从「难度竞赛」转向「污染与反馈控制」**：TCSExam 用 Lean 证明 + Online/Offline 双协议强制分开汇报，Trace2Eval 用真实轨迹动态重建任务 —— 直击静态基准被污染、判题反馈被 agent 刷两个旧病 📄
- **硬件后端多元化成既定事实**：DeepSeek DeepEP-Ascend / DeepGEMM-Ascend、Kimi TPU 线性注意力 co-design、Qwen TileLang kernel 库 —— 「CUDA 单后端」在国内头部已结束 📄
- ⚠️ **覆盖缺口**：本期 web_search 不可用，无中文媒体/官方博客信源，闭源模型发布、定价、第三方榜单均未覆盖（DeepSeek V 系、Qwen Plus/Max、Kimi K3、MiniMax M3 状态无法确认）；另注意 issue 积压已成共同风险（qwen-code 1.7k open issues、kimi-code 1.2k） 📄

## 6. LLM 国际

- **OpenAI GPT‑6 Cyber（11/5，本周最重要发布）**：ExploitGym 得分 48.5%（GPT‑5.6 Cyber 32.1%，相对 +51%）；实战产出 **948 个 Linux 提权 exploit** + Firefox **81 个此前未知高危漏洞**（Mozilla mfsa2026-118 已修）；加部署提示词后越界率 0% 📄
- **Mistral 把开放权重上限推到 1T**：Mistral Large 4（Le Chonk，10/29 开权重）1 万亿参数原生多模态，官方称开放权重中编码第一；全程欧洲基础设施训练，把「开放」重定义为「可自托管 + 可追溯」；11/5 Mistral Studio 提供 cloud/VPC/on-prem 三形态 📄
- **成本/效率成跨公司共同关键词**：DeepMind Gemini Omni 1.2 Flash（11/5）原生 15 秒视频生成+编辑且**降价 30%**；OpenAI Images 2.6 **提速 50%** 并拆 Flare/Sunburst 两档（全平台周产 40 亿张） 📄
- **Anthropic 窗口内无新模型**，主力仍 Opus 5.5；10/26 已递交 **S‑1 启动 IPO**，10/27 与 6 家新药研发机构建立合作 📄
- **Meta 开源通道长期静默是本期硬信号**：`meta-llama/llama-models` 最新 release 仍为 v0.2.0（2025‑04‑05），近一年半无正式版本动作 → Llama 在开源叙事里的位置正被 Mistral 与 Qwen 系挤占 📄
- **推理瓶颈从「想得不够久」转为「得出的东西没传下去」**：上下文压缩、多轮时间约束、跨语言关系推理三篇独立论文指向同一病灶「状态交接」→ 投资回报更高的方向是上下文交接协议与行为级控制，而非继续堆 token 预算 📄
- ⚠️ **数据缺口**：Anthropic 公告页/研究页为 JS 空壳，Meta 官方博客与 llama.com 抓取失败、GitHub REST 匿名限流 403 —— 两项属「没看见」而非「没发生」（是否有 Opus 5.5 补丁、Llama 新发布） 📄

## 7. verl / RL 框架

- **本周无新 release**，最新仍为 v0.9.1（2026-09-20），main 为 `0.10.0.dev`，已距上版 7 周 → v0.10.0 窗口临近；升级需盯已公告的破坏性变更（uv 依赖管理、Multimodal Continuous Token API、`filter_groups.metric` 默认改 `reward`） 📄
- **低精度 RL 进入「可交付」阶段**：NVFP4 从「能跑」（#7971）走到「训推一致性可控」（#8494，per-token 激活量化使 k3_kl 降 18 倍），配合 TileLang kernel 与 KV cache scale 修复，为 v0.10.0 低精度路线收口 —— 本周最具含金量改动 📄
- **权重同步从「同步阻塞」转向「发布/提交解耦」**：架构级改动 #8542 + #8530，加 open 的 #8526（one-sided read 拉取），指向「trainer 不等 rollout」的异步范式 📄
- **规模与硬件双突破**：Qwen3.5-397B-A17B 全参 GRPO 首次在 TPU v7x 跑通（GSM8K 91.4%），但 MFU 仅 ~3.8%，性能优化是下一阶段重点；DeepSeek-V4-Pro、Kimi K3、Ascend 950 + Megatron-Core 0.18 + MXFP8 配方同步推进 📄
- **多后端已成常态**：TPU / Ascend / Intel XPU（独立镜像）/ ROCm（26Q4 roadmap）并行，测试体系向 device-agnostic 迁移（#8437）提供可维护性基础 📄
- **Bug 节奏健康但存在 bus factor 风险**：13 个新 issue 中 6 个当天闭环；但 CI/Ascend 工作高度集中于 `lxb007981`、低精度集中于 `wuxibin89`/`zhangyimi`、TPU 在 `jialei777` 📄
- **待跟进**：#8536 的 KL 惩罚 RFC、#8504 指标聚合对齐 bug（影响实验可信度）、#8526 异步 trainer 落地进度 📄

## 8. Agentic RL

- **「有效但有限定条件」成为主流叙事**：2611.06483 用 `Pass@(K,T)` 证明多轮 RL 收益依赖 turn 预算，2611.05266 指出 naive on-policy 受覆盖度限制 → **训练的交互预算分布必须匹配部署分布**，BudgetMix RL 是首个显式处理这点的方案 📄
- **信用分配从「轨迹级 vs 步级」下沉到「跨任务复用」**：BLPO（共享 task-progress advantage）与 TriGRPO（hindsight 树 + 跨组补充）都在不增加 rollout 的前提下榨取稀疏成功样本 📄
- **RLVR 被拆成两个可独立优化的问题**：GIST 用 Gibbs 最优策略解「训什么」（省 66.6% token），RcRL（ICML 2026）用成对偏好 + rubric 课程解「怎么给分」（不可验证域拿到 70.5% 人类胜率） 📄
- **Agent‑Lightning v1.0.3（11/3）**：Score Centering + top-K behavior-prob capture（#651/#677）、INT8 权重/激活 rollout + INT4 Attention KV cache、低内存 MoE routing replay（#636）；发布后补 AGL‑SKILL 技术报告（#654）与全数据集校验修复（#676） 📄
- **高价值静默 bug**：AReaL `#1854` 是「新权重 + 旧版本号」的权重发布时序错误 —— 教科书级异步 RL 静默错误，建议自查自研框架有无同类问题 📄
- **形式化验证可能成为下一代 reward 来源**：MSR 的 PDD Kit 提示绕过 reward hacking 的路径 —— 与其训 judge，不如让规格说话，与 RcRL「judge 会过拟合所以要课程化」形成对照 📄
- **框架层竞争焦点转移**：从「支持哪个算法」转到「异步一致性 + 超大 MoE 规模化」；verl 完成 Qwen3.5‑397B 与 DeepSeek‑V4‑Pro（1.6T）GRPO 验证，TRL 公开 AsyncGRPO rollout loop，SLIME 适配 Megatron core 0.20，OpenRLHF/ROLL 无功能性提交 📄

---

## 本周最重要的 5-8 条

**1. 采集链路完全恢复，8/8 方向全部到位。** W43 为 0/8、W44 为 3/8，本周回到 8/8（06:11–07:21 全部产出）。11-01 的错峰 + 1500s + fallback 整改生效，W44 被冻结的 5 个方向条目本期已全部补证并解除。

**2. CUDA 13.0 分水岭已过，这是一条有 deadline 的技术债。** vLLM v0.33.0（927 commits / 389 人）单方面弃用 cu129、全面转 PyTorch 2.14 + CUDA 13.0，TRT-LLM 同步推进 SM103/Rubin 路径。**若集群还在 CUDA 12.x，未来两个季度会被两个主流引擎同时甩下** —— 本周最该立即执行的动作是盘点驱动栈与自定义 plugin 兼容性。

**3. batch invariance + 训推数值同构成为跨框架共同主线。** Megatron 至少 5 个独立 PR 在做（#8602 / #8645 / #7798），verl 的 NVFP4 per-token 量化（#8494）把训推 KL 失配压低 18 倍。驱动力高度一致：**RL 的 rollout 与 learner 必须数值对齐**。训练框架正从「训推一体」走向「训推数值同构」。

**4. SGLang 的 megakernel 是 CUDA Graph 之后的下一个数量级手段，但有强绑定代价。** 把整个 decode step 编成单个 persistent kernel，单用户 decode 提升 GB300 +44% / MI350X +75%；代价是目前只对 DeepSeek-V4.1-Flash 生效。可预期 vLLM/TRT-LLM 跟进。

**5. MoE 推理的「安全债」被首次量化 —— 本周唯一直接改变工程实践的结论。** SafeStart 证明「少激活专家」这类公认无损加速会削弱拒绝有害请求的能力（换来 15–28% 解码加速），而过去的验证流程只看准确率。**任何 MoE 专家裁剪/量化上线前必须补拒绝率与越狱回归。**

**6. 安全智能体的价值证明方式变了。** OpenAI GPT‑6 Cyber 的产出不是 benchmark 分数，而是 **948 个已合入上游的 Linux 提权 exploit + Firefox 81 个此前未知高危漏洞**（Mozilla mfsa2026-118 已修），越界率 0%。「发现了多少此前未知的问题」取代「能通过多少测试」。

**7. 开源权重上限被推到 1T，而 Meta 的通道在静默。** Mistral Large 4（Le Chonk）1 万亿参数原生多模态开权重，全程欧洲基础设施训练，把「开放」重定义为「可自托管 + 可追溯」；同期 `llama-models` 最新 release 仍停在 v0.2.0（2025‑04‑05）。Llama 在开源叙事里的位置正被 Mistral 与 Qwen 系挤占。

**8. Agent Skills 成为分发单位，竞争从模型能力转向装机量。** GitHub 周榜 16 席中 7 席是 skills 仓库，Cloudflare 首次把产品能力做成 skill 分发；国内四家同月全部押注 Agent 运行时 + 插件市场（本周无新基座模型），合计 20+ 仓库 7 天内有推送。

---

## 跨方向观察

**A. 「静默失效」是当前最高密度的风险面。** Megatron 的 4 条跨 stream 生命周期 bug（不报错只算错）、FA 的 KV cache 静默漏 append（#3137）、AReaL 的「新权重 + 旧版本号」（#1854）、verl 的指标聚合对齐（#8504）、SafeStart 的安全回归盲区，全部是同一类：**测试全绿但结果是错的**。建议把「数值/生命周期/安全」三类回归作为独立测试维度，而不是指望单测。

**B. 长上下文的成本中心判断需要修正。** Multi-layer Indexer 与 LeanSparse 独立证明：DSA 类架构长上下文的瓶颈是 **indexer（全量扫描 + 完整历史 keys 驻留 GPU）**，不是注意力计算。省的是 FLOPs，没省索引器显存 —— 若在做长上下文高并发服务，优先审计 indexer 而不是继续优化注意力核。

**C. 端侧/单机路线达到可用门槛。** Paged Experts（消费级卡跑超显存 MoE，比 CPU offload 快 30×）、HyPAIC（HBF 单机 1T MoE，TDP 归一化 3.59×）、GAAC（无损 KV 压缩）、Layer-wise CPU-GPU 调度四条层次不同的工作同期出现。已从 watchlist 升为 active。

---

## 跟踪列表变更（本周）

**升级 watchlist → active（3 条）**
- 端侧 / 小模型 / 本地优先（count 2→3）
- 「可验证世界状态」奖励 / 环境可自动构造（count 1→2）
- rollout 与训练运行时隔离（count 2→3；判据「同进程训推共存被判反模式 + 出现独立运行时方案」已满足）

**active 续期（7 条，全部 +1）**：MFSDP v2（6）、MoE 低精度训练链路（7）、Agent Harness / Skills（8）、正确性与可复现性（6）、长上下文与稀疏注意力（5）、训推低精度一致性（4）、上下文工程与 token 经济性（4）

**watchlist 留存**：训练配置自动化（count 1→2，距 active 仅差一次「训练侧并行/批次配置自动规划」的直接证据）

> W44 因缺采被冻结的条目（MFSDP v2、长上下文）本期已补证解除，未做任何无证据的降级。

---

## 行动建议

**本周必做**
1. 盘点 CUDA 13.0 迁移影响面（vLLM wheel/镜像、TRT-LLM SM103、驱动版本）—— 有 deadline
2. 若在跑 MoE 服务，为「少激活专家」类加速补拒绝率/越狱回归（SafeStart）
3. 把 `Pass@(K,T)` 加进长程 agent RL 的 eval，并按 BudgetMix 随机化训练 turn 预算
4. 自查自研异步 RL 框架有无 AReaL #1854 同类「新权重 + 旧版本号」问题

**两周内**
5. 评估 Megatron 配置重构（#8234 家族）对内部 fork 的兼容性 —— 未来 1–2 个月影响最大的变更
6. SGLang v0.5.23 在 DeepSeek-V4.1 场景灰度 megakernel 与 Paged Experts 两个 opt-in 开关
7. 自训 draft model 的话用 TV 目标函数做 A/B（TVP：接受率 = 1 − TV 距离）
8. 审计长上下文服务的 indexer KV 驻留与全量扫描开销

**持续跟踪**
- Megatron #6801 动态 CP 何时落地；#3137 / #2563 / #8536 / #8526 的进展
- HELIX（vLLM-based 异构算子级分区）开源进展 —— 若可用是对 PD 分离范式的降维打击
- verl v0.10.0 发布窗口（已距上版 7 周）与已公告的破坏性变更

---

*数据基准：daily_reports/*_2026-11-06.md（8/8 齐全）｜ 仅读取「新发现」与「总结」章节，未做实时抓取*
*本期无缺失方向，无需输出采集链路故障告警。*

