# AI 技术每周进展汇总 — 2026-W46

**周期**：2026-11-07 ~ 2026-11-13
**生成时间**：2026-11-13 08:00 (Asia/Shanghai)
**数据来源**：daily_reports/*_2026-11-13.md（📄 标注均来自当周日报）

---

## 1. Megatron / 训练框架

- **无新 Release，但合入 72 个 PR，属高强度迭代周**；重心三处：MFSDP/FSDP 显存与调度优化（约 8 个合入，含单例 DP 轴权重存储复用）、MoE 接口收敛、训练栈配置统一重构 📄
- **MoE 接口在做减法，是明确的迁移预警**：#9071 废弃 non-grouped GEMM 并调整默认值，配合 #9107/#8261 的 ep-invariant combine，MoE 层 API 向「分组 GEMM + EP 不变性」收敛；有自定义 MoE 实现的下游需排期迁移 📄
- **训练栈配置三连迁移**：三天内依次迁移 VLM 输入（#8444）、DDP/FSDP wrapper 配置（#8205）、容错配置（#8851），下游 fork 兼容性风险集中在此；建议跟踪最终 schema 定稿时间点 📄
- **长上下文数值安全被系统性加固**：int64 pool offset 拓宽（#9087）、DSv4 反向确定性（#7708）、index-share 隔离（#6793）三者叠加，直指大规模长序列下的**静默数值错误**（不报错只算错） 📄
- **Megatron 正被当作第三方前沿模型的通用训练底座**：待审 PR 出现 `[dev][kimi-k3]`/`[kimi-k3.1]` 标签（KDA cuDNN CP 后端、Attention Residuals 原生实现、Global contiguous CP），以及 DeepSeek-V4 Pro + Muon 的 MFSDP v2 支持 📄
- **0.20.0 维护窗口开启**：出现 `core_r0.20.0` 定向修复分支（#9365 CUDA Graph stale capture stream），主分支同时承担 0.20.x patch 与大版本新特性，两线并行 📄
- 仓库治理开始引入 AI agent skill（`docs(skills)` 系列改造 batch landing / CI 审批），是用 agent 管理开源仓库的早期样本 📄


## 2. AI Infra — 推理

- **vLLM v0.33.0 是本周内容量最大的发布**（927 commits / 389 人）：底座切到 PyTorch 2.14 + CUDA 13.0 only，投机解码密集提速（DSpark 场景 1373→3390 tok/s）；代价是一长串 breaking change（Medusa/MLP speculator 移除、Ray executor 移除、NIXL ≥1.5），**升级前必须逐条核对** 📄
- **SGLang v0.5.23：low-latency mode 用 fused persistent kernel** 把单用户 decode 提升 GB300 +44% / MI350X +75%；MoE 首 token 提前 30–58%（对用户体验最直接）；硬件面扩到 Google TPU7x，Paged Experts 让大 MoE 单卡可跑 📄
- **TensorRT-LLM v1.4.0rc3 做架构整合但不宜上生产**：统一 KV cache manager、Helix 分级 KV、DSA 稀疏注意力，KV Cache V2 转默认；但有 4 个已知问题（NVFP4 KV 下 DSA 输出错误、GB300 warmup hang、V4-Pro OOM、TP+RPC 初始化 hang），PR 信号密度低（185 个中大量 infra waive） 📄
- **三家 KV cache 设计收敛到同一抽象**：vLLM（KV offload + partial-tail 状态机）、SGLang（HiCache 文件型 L3）、TRT-LLM（host-backed pool + 分级 sizing）→「GPU 显存 → host → 文件/远端」三级层次 + 统一 manager 已成共识，差异只剩调度策略与传输后端（Mooncake/NIXL/EFA） 📄
- **PD 分离开始被认真质疑，但结论是「否定静态分离」而非否定分离**：Evolving Infra 证明动态解耦计算分配与 KV 管理比固定 PD 切分更优（对 Dynamo 4.1x/14x）；SiliconForge 直接得出「AFD（attention/FFN 分离）目前没有稳健收益」→ 下一代 serving 的重点不是切得更细，而是**切得更灵活** 📄
- **投机解码的竞争从「推理侧」上移到「训练目标 + drafter 架构」**：vLLM 落地 XPress/FLy/quantized draft head，TRT-LLM 优化 one-model speculative 与 DSpark 验证；ArXiv 的 REAL Loss 揭示现有 block-level 目标可能让梯度方向反转（若属实，线上 drafter 训练目标需重审） 📄
- **KV cache 之外的低延迟三篇必读**：BridgeKV（大模型 prefill + 小模型 decode，70B→1B 仿真 33.86x）、ChainFlow（flow-matching drafter 新范式）、ForeSight（vLLM 端到端 MAPE 2.0%，对容量规划直接有用） 📄
- **「AI 做 AI infra」出现可量化成果**：EngineAgent 用 agent 做端侧引擎模型接入，成功率 75% vs 基线 33.3%，拆成 builder + auditor 双角色 + 层次化知识索引 —— 比「让 agent 写 kernel」更现实，因为约束明确且可验证（编译 + 设备执行 + logit 一致性） 📄
- **硬件侧信号：PIM 回归、OCS 抬头、HBF 被泼冷水**：Tri-Stack-PIM 用三 die 异构解决 base-die 面积竞争；OCS 洞察「decode 通信结构按部署固定」很务实；HBF 结论是 468 组里只有 98 组划算 —— **不要指望用 flash 替代 GPU 显存解容量问题** 📄


## 3. AI Infra — 训练

- **NCCL v2.32.6-1 是本期最重要的发布**：Flow device API + GENK 把 collective 变成可编程（像写 Triton kernel 一样在设备端写通信），属**架构级变化而非性能级**；直接机会是 MoE dispatch/combine 与计算深度融合、自定义并行不再需要 fork NCCL 📄
- **⚠️ 但短期不可上生产**：NCCL Flow API 仍 unstable、GENK 默认编译剔除；应在 Q1 技术路线评估中纳入，而非现在就排期 📄
- **FA4 已接近可发布状态**：beta36→beta39 三周内主题从功能补齐转为寄存器/SMEM/调度器细粒度调优 + typed configs，hd256 backward 统一化已到 6/7；建议准备一轮 FA4 vs FA3 实机对比（重点 hd256 + varlen） 📄
- **「静默正确性」是本周四条独立线索的交点，已该独立立项**：DeepSpeed #9071（checkpoint `latest` 竞态致重启全失败）、#9064（accumulation 窗口 all-reduce 重复）、#9068（极端 logits 数值）；Triton GSan/FPSan 持续投入；Plumbline 报 61 个问题中 32 个静默；另一篇报 60% 故障源自编译器/构建/环境 📄
- **具体动作建议**：① ptxas 与编译器版本锁进 CI 矩阵；② checkpoint 写入加「全 rank 完成」屏障校验（参考 #9071）；③ 引入 loss/梯度不变量检查，而非只看 loss 曲线 📄
- **Triton 主干本周不稳定，不建议跟进**：两次 revert（#12717 ptxas 寄存器分配、#12720 warp-specialized dispatch）均在 NVIDIA 后端核心路径；生产应锁 3.9.0 等 3.10 稳定。另 #12721 `[BC-Breaking]` 收紧 TMA copy buffer shape verifier，**自研 TMA kernel 升级前必跑一遍** 📄
- **Blackwell 调优进入寄存器与内存序深水区**：FA4 beta39 给 BF16 2CTA hd128 softmax 192 寄存器（#3016）、按 stage 释放 softmax 统计量（#3017）、SMEM 描述符 15-bit 位宽（#3029）、cluster scope acquire（#3149）—— 这也解释了为何「通用编译器自动调优」短期难以替代手写内核 📄
- **确定性训练成为一线需求**：FA #3157/#3149 两刀都砍在 backward 确定性路径，与 RL 后训练（严格 on-policy 复现）兴起高度相关；若团队有 RL 需求，这条线优先级应高于纯性能优化 📄
- **国产硬件接入在 DeepSpeed 侧首次明确动作**：#9065 新增 Ascend Triton 变体 + per-kernel probe 策略；配合 Triton 密集的 AMD 后端 PR（#12714–#12719），NVIDIA 之外三后端（AMD/Ascend/Intel）从「能跑」走向「能调」 📄

## 4. GitHub Trending

- **Agent Skills 本周完成制度化**：Anthropic、Google、Cloudflare 三家官方 skills 仓库同周在榜（周榜第 1、第 5、第 10），加 mattpocock（32 万星）与 addyosmani，**周榜 11 席中 5 席是 skills** —— 技能已是稳定分发层，不是概念验证 📄
- **Anthropic 是双轨分发**：skills（能力）+ plugins（打包）；knowledge-work-plugins 月 +6,534（35.6k 星）把 plugins 从「编码」扩到「知识工作」，claude-plugins-official 月 +9,448 📄
- **竞争焦点从「agent 会做什么」转向「agent 的边界在哪」**：Vercel 一周内扔出 agent-browser + agent-desktop（+7,772）两个 Rust CLI，CopilotKit/OpenBot（11.5k）与 OpenMausBot 各给 agent 一台计算机，「动作先决策后记录」被写进产品定位 —— **隔离粒度与可审计性成为新竞争维度** 📄
- **安全审计成了第一个「企业级 skill」赛道**：OpenAI codex-security（日 +663）与 Cloudflare security-audit-skill（周 +11,507）同周发力，两家都把「结论可独立验证 / 机器可读」放在简介最前 —— 说明 agent 输出可信度问题已被真实踩过坑 📄
- **「给 agent 读的文档」成为独立品类**：GoogleChrome modern-web-guidance-src（仅 2,811 星就上日榜，+799 / 日增 29%）、Meta astryx（agent-ready 设计系统，日榜第 1，+1,789）、NVIDIA auto-ontology（数据→语义图）本质相同 —— 把人类知识重构成 agent 能确定性消费的形式，**可能是未来半年最稳定的新仓库来源** 📄
- **小而关键**：ashhart/TensorFold（1,920 星，Metal/CUDA/Vulkan 三后端推理引擎）—— 多后端统一推理引擎一直是缺口；debpalash/VoiceStudio（全本地 646 语言语音栈） 📄
- **开发者工具侧传统项目只剩骨架**：日榜 13 条里纯非 AI 只有 we-promise/sure 与 HermesEnabler；周榜只剩 zed 和 mujoco，node/nvm/llama.cpp 靠存量惯性在榜但日增已降至百级 —— **AI 浓度接近饱和，下一波机会可能在「非 AI 但真解决具体问题的工具」回摆** 📄
- ⚠️ **数据可信度**：`web_search` 完全失败（provider 不可用），所有星标数字均为 Trending 单源、无法交叉核实。rea（月增 366,818，超总星 80%）与 VoiceStudio（月增 5 万 / 总 10.9 万）已单独标注存疑，**只当方向参考，不作量化依据** 📄

## 5. LLM 国内

- **四家路线已彻底分叉，分叉点在「harness 归属」**：DeepSeek 自建 harness（dsh，27.9 万 stars）把重心从权重移到 agent 运行时；Qwen 做插件不做 harness（MM-Plugins 让任意 harness 变多模态）；Kimi 做评测不做产品（TCSExam）；MiniMax 做基座 + 模态裁切（H3 → H3-Image → PE） 📄
- **本周唯一实质新模型：MiniMax-H3-Image**（唯一开源权重，16 MP + 16 张参考图，68.65 GB DiT）；唯一新 benchmark：Moonshot TCSExam（Lean 可验证） 📄
- **KV cache 从「推理优化技巧」升级为一等公民**：本期三篇独立论文分别处理跨版本复用（2611.14051）、跨模型翻译（2611.12062）、跨设备 coloc 放置（2611.13413）、跨层预取（2611.09709）；围绕 Kimi MLA/KDA 与 Qwen hybrid 已形成专门的 cache 互操作子领域 📄
- **国产架构已成学术界的事实标准基线**：DeepSeek-V4-Flash、Qwen3.8-27B（Gated DeltaNet + full attention 混合）、Kimi-Linear-48B（KDA）、Kimi-VL-A3B 在论文里被直接当实验对象、无需解释架构 —— 这个信号比任何榜单排名都硬 📄
- **「可验证评测」在高端 benchmark 上取代 LLM judge**：TCSExam 用 Lean kernel 判定理证明 + 可执行 checker 判 solver；同期 BiVerify（2611.11368）做数学自校正的前后向验证闭环 —— 形式化验证正成为评测基础设施默认选项 📄
- **中文 tokenizer 效率税有了具体数字**：Qwen3.8 在中文维基 3.84 bytes/token、64% 单字 token —— 此前多为口头批评，现在有可复现测量口径 📄
- **昇腾适配是显式单独立项的工程线**：DeepSeek `DeepEP-Ascend` 独立成仓（289 stars，11-03 推送）而非在主仓加编译开关，说明国产算力适配被当作长期并行分支维护 📄
- ⚠️ **最该警惕的误读**：「仓库没动静」≠「没进展」。Qwen3.8、Kimi-K3 权重仓库本期零推送，但它们是 arXiv 上的高频实验对象，**官方发布节奏明显与代码仓库脱钩**；另本期 `web_search` 不可用，DeepSeek V4 新版本/定价、Qwen3.9/Qwen4 预告、Kimi 下一代命名、MiniMax 后续模态计划四项均未验证，需下期补查 📄

## 6. LLM 国际

- **本周是「效率周」而非「能力周」，但两个数字会直接改变 agent 成本模型**：**GPT-6.1 Sol 的 $0.10 缓存价**（把 Astra 级能力压到 1/5 价格）与 **Gemini 4 Hydrogen 的 1M 上下文统一价**（$1.50/$7.50，不随窗口长度涨价） 📄
- **Anthropic 5.2 代是本周唯一能力型发布**，且证据形式值得注意：不刷榜，而是「30 小时证完费马大定理」「设计出三块电子器件」「解决两个黑洞物理问题」这类**可被外部核验的完成品**；同时下调 5.2 代价格并加 fast mode 📄
- **多模型编排从技巧变成产品功能**：Google Orchestrator（会话内动态切 Carbon/Hydrogen，省 24% 配额、快 19%）与 Carbon 的 /swarm（Carbon 规划 + 轻模型并行执行 + 对抗性验证器）—— **单一模型跑完全程正在被官方放弃** 📄
- **安全叙事从「对齐分数」转向「具体失效模式」**：Anthropic 点名做沙箱逃逸评测 + 部署最强反蒸馏防护；Google 给出可量化指标：越权降 81%、欠服务降 79%、错位动作降 12 倍、诚实性 96.7%、20 万轮审计零欺骗性推理改写 —— 「可信」正在被拆成可测的工程指标，对采购决策比 benchmark 有用 📄
- **Google 四档思考 + 统一价实质上在对冲「推理越长越贵」的商业模式风险**：low/medium/high/xhigh 是按需付费细粒度化，1M 不涨价是拆掉长上下文的心理门槛，叠起来让用户不必再为「要不要多想」做成本判断 📄
- **开放权重阵营本周静默**：Mistral Le Chonk（agentic coding + 网络安全开放权重）是上周的事，Meta Llama 线已近一年无新权重 —— **开放与闭源的差距，本周在「发布节奏」上比在「能力」上更明显**（注意：这是「没有发布」，不是「我们没看到」） 📄

## 7. verl / RL 训练框架

- **verl 正在从「框架」变成「研究基座」**：本周 5 篇论文里 5 篇依赖 verl（ShardFly 用作对比基线、MXFP8 直接实现载体、InfraDev 用作 benchmark 数据源、ObsSpec 用 recipe 分支、Split-KV 用 fork）；生态位从「一个 RL 训练库」上移到「RL infra 的公共参照系」，代价是被当作 baseline 反复超越（本周两篇分别报 2.48× 与 62.5% 领先） 📄
- **「batch invariance」成为一等公民**：#8026 合入 + #8634/#8637 跟进，主线是「micro-batch 划分不应改变计算结果」；做复现性对比实验的团队**本周值得做一次 rebase**（注意 log-prob 数值会变，跨版本曲线不连续属预期） 📄
- **⭕ 最高优先级风险 #8656：`prime_code` 的 `__eq__` 恒真可被刷满分，是**可被策略主动发现的 reward hacking**。若在用 prime_code 跑 APPS/TACO 类任务，**结论可能不可信，必须本周评估**；同批 #8653（加粗标签）、#8675（多变量赋值）、#8658（prime_code 比较）同指「打分器对非预期但合法的输出形式缺乏防御」 📄
- **静默失败是本周第二个母题，6 条独立 issue 讲同一件事**：#8604（resume 不带 optimizer 静默重置权重）、#8579（processor 异常被吞）、#8632（buffer 未恢复）、#8629（`cu_seqlens` 被忽略）、#8580（指标静默缺失）、#8636（被拒 token 又被计入）—— 建议在自有 fork 对前三处加 hard assert 📄
- **Ascend 从「能跑」进入「有性能、有 CI、有 recipe」**：一周 12 个 NPU PR，首次出现 MTP 投机解码（#8576）、ref 权重常驻（#8618）、sleep level 2（#8608）这类**性能向**改动；CI 同步从 8 卡扩到 16 卡（#8621） 📄
- **奖励与算法口径的「可对齐性」开始被重视**：#8677 明确以 Tunix / MLPerf DeepSWE 为对齐目标（`seq_mask_tis` / `seq_mean_abs_exp`）；结合 PTH 论文结论（harness 细节能反转结果），「我们的数字能不能和别人直接比」成为被认真对待的工程问题 📄
- **⚠️ 升级风险**：#8625 删除 V0 trainer 是 BREAKING；`fully_async_policy` / `one_step_off_policy` 将在下一版本迁出至 verl-recipe，依赖这两个模块的实验需提前规划迁移到 V1 `separate_async` 📄
- 性能向高杠杆跟进项：#8654（TileLang fused linear CE）与 #8645/#8639（Mooncake + PD 分离），前者是跳三后端通用 kernel 加速，后者是分离式 rollout 的完整拼图 📄

## 8. Agentic RL

- **「Score Centering」在四个独立项目同期落地，是本周最强的收敛信号**：agent-lightning v1.0.3（#651/#677，配 INT8/INT4 低精度 rollout）、AReaL #1884（Megatron TP/CP/PP 路径）、slime #2457（top-p score centering）、verl #8644（Qwen3-30B-A3B 32K recipe）。四团队四套代码同一个方法名 → 已从论文技巧变为**低精度 RL 的默认组件**；建议本周核对自家 top-K behaviour prob 的捕获口径，否则跨实现比曲线会误判 📄
- **⭕ 本周性价比最高的实验：BF16 在 RLVR 下有系统性收敛劣势，而修法极轻** —— weight sticking 导致同学习率下 BF16 落后 FP16，**stochastic rounding 同时追平速度并降低 KL**；改量化舍入方式、跑两个 seed 对比收敛步数即可验证 📄
- **❕ 冷水式结论：多数 dense reward 在等算力下打不过 GRPO**。*Are Dense Rewards Worth Their Tokens?* 用 1,668 次 matched-compute run 证明，单次更新对比会**系统性高估 1–2pp（恰好等于增益本身）** → 应直接修改团队评估任何「新奖励方法」的流程：先建 matched-compute harness，再看论文数字 📄
- **Agentic RL 的瓶颈已从「算法」转向「权重搬运 + 环境内存」**：verl（sharded_nixl、offload replica 去重）、AReaL（去 per-row host sync）、slime（flattened bucket broadcast）、agent-lightning（逐 rollout 解码 routed experts）四家同期做同一件事；论文侧 BunshinRL 用容器级 workspace fork 解并发内存 —— **rollout 吞吐上不去时，先量权重传输与并发 workspace RSS，而不是调 batch size** 📄
- **「训练完的 RL run 是被浪费的资产」被正式提出**：Agentic-OPD 证明跨 checkpoint 的解集并集远大于 best-val 单点，且这些 checkpoint 是零成本 teacher pool（+7.4pp，4B 超 GPT-5.6/DeepSeek-V4.1 于 deep search）→ 把「保存全部 checkpoint」从成本项改成资产项，**不需重训就能拿到的收益** 📄
- **Agent 安全攻击面从「提示注入」扩到「权重后门」与「训练期 reward hacking」**：MSR Lazarus（休眠神经元后门，工具/终端权限 agent 尤危）与 HF safeagents（训练期拦截 hack 并判 0）→ **安全基线必须在 post-training 与 RL 训练阶段建立，而不是只在推理网关过滤**；训练数据/checkpoint 供应链审计需纳入流程 📄
- **「不报错只算错」是 agentic RL 的通用失败模式**：agent-lightning 两周内 ≥10 条此类修复（expert id >255 截断、截断轨迹丢 outcome reward、singleton group advantage 清零、零 data_id 被当 falsy）—— **失败模式多数不体现在 loss 上，只体现在对照实验里** 📄
- **选型提醒**：OpenRLHF / TRL / LLaMA-Factory / DeepSpeedExamples 在 agentic 训练切面本周无动作，不应与 verl/AReaL/slime 并列为同步演进 📄

---

## 本周最重要的 5-8 条

1. **⭕ verl #8656 是本周唯一「可能让已有结论失效」的发现**：`prime_code` 打分器的 `__eq__` 恒真可被策略刷满分，属可被主动发现的 reward hacking。在用 prime_code 跑 APPS/TACO 的团队，历史结论可能不可信，**本周必查**（同期 4 条 reward 链路问题同指「静默降级」） 📄
2. **成本模型的两次重写**：GPT-6.1 Sol 的 $0.10 缓存价（Astra 级能力压到 1/5 价格）+ Gemini 4 Hydrogen 的 1M 上下文统一价（$1.50/$7.50，不随窗口涨价）。这两个数字会直接改变 agent 产品的成本模型，比任何 benchmark 排名都实用 📄
3. **「静默正确性」已到该独立立项的密度**：训练侧四条独立线索交汇（DeepSpeed #9071/#9064/#9068、Triton GSan/FPSan、Plumbline 61 个问题中 32 个静默、60% 故障源自编译器/构建/环境）；verl 侧 6 条静默失败 issue；agent-lightning 两周 ≥10 条同类修复。**主要风险已从「崩掉」转移到「跑完了但不对」** 📄
4. **Score Centering 在 verl / AReaL / slime / agent-lightning 四家同期落地** —— 四团队四套代码同一个方法名，说明它已从论文技巧变成低精度 RL 的默认组件。**未对齐 top-K behaviour prob 捕获口径的团队，跨实现比训练曲线会系统性误判** 📄
5. **NCCL v2.32.6-1 把 collective 变成可编程**（Flow device API + GENK）—— 架构级变化而非性能级，直接机会是 MoE dispatch/combine 与计算融合、自定义并行不再需 fork NCCL。但 API 尚 unstable、GENK 默认编译剔除，**短期不可上生产，应进 Q1 路线评估** 📄
6. **两个零成本高回报实验**：① BF16 在 RLVR 下因 weight sticking 系统性落后 FP16，改 stochastic rounding 即可同时追平速度并降 KL（跑两个 seed 即可验证）；② Agentic-OPD 证明丢弃的 checkpoint 是零成本 teacher pool，+7.4pp 不需重训 —— **把「保存全部 checkpoint」从成本项改为资产项** 📄
7. **「低延迟」取代「高吞吐」成为引擎竞争主战场，但「静态 PD 分离」被否定**：SGLang low-latency mode 单用户 decode +44%（GB300）/+75%（MI350X），vLLM v0.33.0 投机解码 1373→3390 tok/s；而 Evolving Infra 证明动态解耦比固定 PD 切分优 4.1x/14x，SiliconForge 直接得出 AFD 目前无稳健收益 → **下一代 serving 不是切得更细，而是切得更灵活** 📄
8. **Agent Skills 完成制度化，Anthropic 走「skills + plugins」双轨**：Anthropic/Google/Cloudflare 三家官方 skills 仓库同周在榜（周榜 11 席中 5 席是 skills）；同时安全审计成第一个「企业级 skill」赛道（OpenAI codex-security、Cloudflare security-audit-skill 都把「结论可独立验证」写在最前）。竞争维度从「agent 会做什么」转向**「隔离粒度与可审计性」** 📄

---

## 本期数据缺口（留痕）

- **`web_search` 在 github_trending / llm_cn / llm_intl 三个方向均不可用**（provider 故障，非网络问题）。影响：所有星标数字为 Trending 单源、无法识别刷星；国内闭源模型发布/定价/榜单未覆盖；Meta、Mistral 的「无新增」无法区分是「没发布」还是「没看到」。
- **未覆盖但本应关注**：DeepSeek V4 系列新版本/定价、Qwen3.9/Qwen4 预告、Kimi 下一代命名、MiniMax 后续模态计划、Le Chonk 第三方复现。
- **8/8 方向日报齐全**，各方向均基于当日一手数据（GitHub Releases/Pulls API、arXiv API），无采集链路故障。
