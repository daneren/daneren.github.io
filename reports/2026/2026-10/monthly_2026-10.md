# AI 技术每月进展汇总 · 2026 年 10 月

**月份**：2026-10（2026-10-01 ~ 2026-10-31）
**生成日期**：2026-11-01
**数据来源**：本月周报 weekly_2026-W41 / W43 / W44 + 各方向 10 月最新一期报告

---

## 1. Megatron

> 数据可用性：本月仅 W41（10-09）与 W42（10-16）有产出，10-23 起连续两周缺失。以下为「10 月可见部分」，不代表全月。

- **版本密集但稳定版停滞**：26.09 系列在 10-06~10-13 连发 alpha.rc1/rc2/rc3/lambda.rc1/beta.rc1 共 5 个 RC；稳定 tag 仍停在 **Megatron Core 0.19.2**（09-18）。beta.rc1 引入**注意力与 GDN 的整块选择性重算**（whole-block selective recompute），是本月最实质的性能特性。
- **MoE 内核优化做成小步快跑**：`#7897` paged-stash 拷贝/弹出 kernel 的 block size 与 program 数可配置，fp8 `[32768,7168]` 拷贝 **119us → 52us**；`#7660` MXFP8 permute 融合、`#7096` 消除冗余确定性分配。
- **DCP V2 动态上下文并行分阶段落地**：`[1/4]~[4/4]`，其中 `#7046` 让 MoE losses 在运行时可感知，是本季架构级主线之一。
- **MFSDP v2 / DBuffer 内存与通信原语持续演进**：延迟梯度同步 `#7854`、TensorAtomic 布局 `#7672`、uneven collectives `#7671`；10-16 当周又补 ExecutionOrder 替换 IndexedOrder、dense/expert 独立分片、`partial_grad` 支持 `grad_comm_dtype`、共享层 MTP 反向修复。
- **稀疏注意力投入明显加大**：DSA attention 最小内存 kernel `#7152`、KPool DSA indexer + NoPE MLA + FP8 控制 `#7522`、fused compact DSA indexer workspace 共享 `#8104`（已合并）。叠加国产侧的 DSA/MSA/QSA，稀疏注意力成为 10 月跨阵营的共同选择。
- **从功能转向健壮性**：10-16 当周修补 NVLS MoE Dispatcher 掩码 bug、对称内存 barrier slot、KV handoff 失败处理、流式 partial 与合并记录对齐；同时 `#8124` 明确等待 TransformerEngine `TE#3205` 才能修 CUDA Graph + CP——**跨项目依赖已成实际协调瓶颈**。
- **论文生态**：MoE 通信优化密集（Expert Coupling 相关专家放置+token 洗牌，all-to-all 降 **1.16–2.63×**；RelayMoE 环形重路由，吞吐最高 **2.02×**），均以 Megatron-LM 为基线；仓库并开始内建 agent skill（`#7982`）。

## 2. AI Infra · 训练

> 数据：W41（10-09）+ W42（10-16）为日报，W43 缺，W44（10-30）成功。

- **版本三线齐发（10-27~10-29）**：Triton **3.9.0**（10-27）、DeepSpeed **v0.19.9**（10-29）、FlashAttention **fa4-beta37**（10-28）。NCCL 连续两周无动作。
- **正确性修复压过性能优化，且是跨项目同步行为**：FA4 beta37 七条变更中**六条**属「未使用/越界数据污染输出」类修复（前向 NaN、后向 dQ、SM90/SM100 双路径、ragged descriptor）；Triton 同期修 Multi-CTA 同步、非对齐 TMA、E8M0 解码等静默错数。**此类 bug 在 varlen / KV cache / MoE 场景最易触发**——与 verl 侧四条正确性 bug 同构，不是巧合。
- **Triton 3.9.0 补齐原子访存原语**：新增 `atomic_load` / `atomic_store`（默认 acquire/release）+ `atomic_poll`（带超时等值等待），覆盖此前必须写 inline PTX 才能表达的语义；自研 all-gather、流水线同步类 kernel 可直接迁移。另修 `#12538`「inactive gather 行被当作非零输入」。
- **DeepSpeed 重心转向 MoE 专家并行 + RL 后训练**：`#8838` 新增 **vocab-parallel logprobs / entropy / KL** 三个 kernel（PPO/GRPO 在 vocab 并行下的必备算子）；AutoEP 融合 kernel、ZeRO-3 分区组顺序一致性同向推进。
- **Blackwell 内核收敛与去特化**：FA4 将 hd256 专用前/后向内核并入通用 `FlashAttentionForwardSm100`；SM100 解码引入 S/P ping-pong。Triton 的 AMD 后端本月提速明显（近半合并 PR 与 CDNA5/RDNA4 相关：FP8/FP4 硬件转换、packed FMA）。
- **安全**：FlashAttention **2.8.3.post2** 回移植 **CVE-2026-31253**（`torch.load` 的 `weights_only=True`），2.8.x 用户建议尽快升级。
- **NCCL 静默 = 下一个大版本信号**：v2.32.3 已含 sm107、CX9 rail/plane 检测、MPS+MoLpart 等 Rubin 初版支持，但明确声明「不含 Rubin 性能调优，下版本补齐」。
- **论文侧出现成对工作**：JustGoal（AI 生成 kernel 超过专家）+ InfraDev（如何评估 agent 开发 AI infra）；内核**验证**方向（WarpDRF、RESOLVE 在 llama.cpp / mega-kernel 中发现未知数据竞争）——方向已从「能不能做」进入「怎么可信验证」。

## 3. AI Infra · 推理

> 数据可用性：本月仅 W41/W42 有产出（最后成功 10-16）。11 月需补查。

- **vLLM v0.31.0（10-05）：717 commits / 307 贡献者**（96 位新贡献者）。核心是全面适配 **DeepSeek-V4.1-Flash**：**NVFP4 压缩 KV cache 成 SM100 默认路径**、FlashMLA mega attention、Mega-Gate/MegaMoE 融合、Engram 分片与跨 DP 共享；CUDA 13.0 设为默认，新增 XPU/CPU/macOS wheel。
- **SGLang v0.5.21（10-02）：779 PR / 227 贡献者**。最大亮点是 **PD 实例可在线切换 prefill/decode**（`#28403`，无需重启）+ **前缀缓存迁到 Rust core**（`#39627`）；DeepSeek-V4.1 长 prompt 首 token **+22%**、Kimi K3 prefill **+20.6%**；新增 `/v1/decisions`、`/v1/score` API。
- **TensorRT-LLM v1.4.0rc0（10-14）**：新增 GLM-5.3-Flash、K-EXAONE-2、Qwen-Image-Layered；MiniMax-M3 NVFP4 KV cache；Mooncake store pool + V2 调度器抢占；稀疏 KV cache 配置与分级 offload。⚠️ **KVCacheManagerV2 破坏性 API 变更**；且 1.3.0 线已移除 AutoDeploy、升级 PyTorch 2.14 / Triton 3.8 / C++20。
- **四条共同趋势**：① 稀疏注意力 + 压缩 KV 后「索引 / 选专家」成新瓶颈；② 解码器边界算子大融合（Mega-Gate/MegaMoE/FlashMLA）；③ PD 分离从静态调参走向**运行时可变**；④ 正确性与可复现性开始与引擎实现「对账」（Vosti 点名 vLLM batch-invariant / SGLang deterministic）。
- **KV cache 量化是本月论文绝对主线**：PN-Mix（pair-norm 引导）、MultiAlloc（预算感知分配）都在 **2.2 bit** 附近追求更优精度–压缩 Pareto。
- **两个被点名的生产盲区**：RadixFlow 揭示前缀缓存调度器在 **hybrid attention 模型**下「匹配前缀即就绪」假设失效；CSNB 给出低成本 ABFT 替代，应对**静默数据损坏（SDC）**，MoE 场景仍需校验和兜底。
- **硬件多元化提速**：vLLM 多个 ROCm PR、SGLang 支持 GLM-5.3-Flash 跑 AMD MI355X（FP8/MXFP4 MoE + MTP）；消费级方向有 SparPR 在 8GB 级 GPU 上用重算换显存。

## 4. verl

> 数据：W41 日报 + W43（缺）+ W44（10-30，22 PR / 15 Issue）。

- **全月无新 tag**：稳定版仍为 **v0.9.1**（09-20 发布），连续 5 周以上无发布，开发线在 `0.10.0.dev`。高活跃、低发布的典型形态——主干每周稳定 20+ PR 合入、Issue 新建 15 上下。
- **硬件矩阵扩到 5 条线，插件化是关键设计**：GPU / NPU（Ascend 910B + 800i 集群）/ TPU（v6e, v7x）/ AMD ROCm / Blackwell。10-24~10-30 的 22 个合并 PR 中约 **14 个**属硬件后端补齐；`verl-hardware-plugin` 让新后端「No changes to verl Python code」（`#8382`：TPU v7x 上 Qwen3.5-35B-A3B，GSM8K **55%→96%**）。
- **Qwen3.5 成为事实上一等公民**：一周内 FSDP（`#8400`）、TPU v7x（`#8382`）、Megatron（v0.9.1 已含）、NPU（`#8251` 顺带验证 35B）四条路径同时补齐。社区已形成「发布即覆盖全后端」的节奏。
- **DeepSeek-V4 支持进入攻坚期**：`#8251`（NPU + FSDP-Turbo）、`#8371`（ROCm + VeOmni）、`#8381`（MXFP4 专家强制 `deep_gemm` 与 vLLM 默认冲突）、`#8361`（QAT causal mask）四条独立线索均指向 V4。**MoE 权重布局与量化（MXFP4/QAT）是当前最集中的兼容性战场**；`#8251` 的「两维相等导致双重转置」是典型静默精度 bug 范式。
- **权重同步 = 异步 RL 第一瓶颈（同时是性能与正确性问题）**：`#8397` 单条修复省 **5–14 s/次**同步；`#8315` 引入 rl-insight 按阶段追踪 weight-sync；`#8352` 重构 LoRA bucket staging；`#8273` 提供绕过门闩的 keep path。论文侧给出 **7 条必须保持的不变量，其中 5 次失败是静默的**。
- **正确性债务集中显形（四条都会让 A/B 结论反向）**：`#8406` GMPO 的 `geo_mean` 忽略 IcePop 零 IS 权重（被拒 token 仍保留梯度）、`#8362` SGLang rollout 忽略 `rollout.logprobs_mode`、`#8376` logprob 及其梯度被舍入为精确 0、`#8367` agent-loop 的 outcome score 被 GAE/REINFORCE++/ReMax/OTB 丢弃。另有 `#8423`（k3 蒸馏 true reverse KL 可能上升）、`#8449`（markdown 装饰的 Minerva 答案被判 -1.0）。
- **架构提案（4 个 RFC）指向下一阶段痛点**：`#8452` PPO 可插拔自定义 dataloader、`#8388` 隔离 rollout 与训练的 Python 运行时（vLLM/SGLang 版本互相打架）、`#8380` separate_async 的 trainer/rollout 独立重启容错、`#8342` VeOmni 端到端低精度训练。
- **工程/打包债显现**：`#8447` `setup.py` 的 extras 被 `pyproject.toml` 丢弃但文档仍写 `.[trtllm]`；`#8433` SFT resume 未保留全局 CPU RNG，续训数据顺序不可复现。⚠️ 下个版本 `fully_async_policy` / `one_step_off_policy` 将迁往 verl-recipe，是破坏性变更前兆。

## 5. Agentic RL

> 数据：W41（轻量实时抓取）+ W43 缺 + W44（10-30，agentic_rl_2026-10-30.md，22KB）。

- **本月主线：异步 RL 数值正确性的集体清算**。理论侧 `2610.34044` 给出 **sampler mismatch 的熵符号律**——rollout 用 top-k/top-p/temperature 采样而 learner 不做同样截断时，一个常数级 advantage shift 就能改变策略熵方向；工程侧 TRL v1.17 候选集归一化、Agent-Lightning `#651`/`#662`、verl FSDP-Turbo 与 barrier 修复在同一周处理同一根因。
- **TRL v1.17.0（10-29）是本月最重框架发布，且带破坏性变更**：支持 Mistral Large 4 单节点 1T LoRA、重要性采样无偏化、score centering 转默认。⚠️ 若用 vLLM 且开启 importance sampling correction，**必须显式设 `top_k`**，否则 `GRPOConfig` 直接抛错（旧版则静默偏置，更危险）。
- **「可验证世界状态」奖励打开比「可验证答案」宽一个量级的奖励面**：Microsoft × Hugging Face 的 ThinkingBox-Training（10-22）用**数据库状态 diff** 做 reward（507 个任务，最终 DB 状态直接返回 1/0）。Qwen3.8-27B 在 **50 步 GRPO** 内：平均成功率 **51.70% → 60.78%**，「20 次全对」任务数 **38 → 107**。数据瓶颈从「标注答案」变成「构造可 diff 的环境」，后者可自动化生成。
- **全失败样本是 RLVR 吞吐的隐形税**：`2610.36849`（全失败时 GRPO/RLOO 梯度塌为 0，「学习悬崖」）+ TRL `#7609`（AsyncGRPO 过滤零 advantage 组）。**行动：统计「零 advantage 组占比」。**
- **无监督 self-reward 规模化被证不可行**：`2610.37553` 显示无标签 RLVR 会出现自我评估奖励升到 1.0 而真实准确率下降、最终对所有问题给同一答案，且崩塌**只在训练用大量问题时出现**（dataset-size 依赖的跨任务耦合）。
- **「回到 critic」的暗流**：`2610.35518` S3AC 在 critic-free 与 critic-based 之间找第三条路（critic-free 缺 token 级信用分配，长 CoT 的 critic 又受覆盖不足拖累）。
- **硬件多平台化提速**：AReaL 一周内补上 Intel XPU 与 AMD ROCm，文档主推切到华为 Ascend；verl 把 Ascend nightly 迁到 800i runner。国产/非 NVIDIA 卡正从「能跑」走向「有 CI」。
- **Agent-Lightning 进入可靠性打磨期**：一周 10 个 PR 中 **7 个是 fix**，集中修静默失败与数值精度，Issue↔PR 一一对应且 1~2 天内响应；方向性动作是 `#654` 的 **AGL-SKILL**（把「优化 agent」本身 skill 化）；v1.0 已作为 3,500 行、零改动接入真实 harness 的框架对外叙事（原生 K8s Job 支持）。
- ⚠️ **仓库活跃度分化**：TRL（20+ commit + release）、verl（20）、AReaL（16）活跃；SLIME（2 commit）、LLaMA-Factory（1）放缓；**OpenRLHF 自 9-17 起 6 周无更新**，ROLL 与 DeepSpeedExamples 亦无活动——社区 recipe 正加速向 verl/TRL/AReaL 集中。

## 6. 大模型 · 国内

> 数据可用性：本月仅 W41/W42 有产出（最后成功 10-16）。10-23 起缺失，本月后半月的发布（含 Mistral/Qwen3.5 生态推进）无法确认。

- **共同转向：从「发布更大模型」到「发布更好的 Agent 运行时与推理内核」**。一周内集中开源：DeepSeek **`deepseek-harness`（`dsh`，"everything is a plugin"，基于 Cordis）**、MiniMax **`OpenAgentCore`**（自托管 OpenAI Agents API + 多 Harness）、Kimi `kimi-code` / `kimi-agent-sdk`、Qwen `Qwen-Live-Harness` / `qwen-code`、`minimax-code`。
- **「开放 3T 级」竞赛开启**：Kimi **K3（2.8T，KDA+AttnRes，1M 上下文）** 宣称世界首个开源 3T 级模型；MiniMax-M3（**428B/23B**，MSA，1M 上下文）与 Qwen3.8（Max 级首次开源 + Qwen3.8-Flash-Next 预览 Qwen4）同周发力，开源规模天花板被明显抬高。
- **稀疏注意力三家同周推进**：DeepSeek **DSA**、MiniMax **MSA**、Qwen **QSA/GDN 混合**，目标一致——长上下文效率，已量化为数倍到十几倍的 prefill/decode 加速。DeepSeek 侧配套 `DeepSelect`（DSA 稀疏注意力 TopK 内核）与 FlashMLA。
- **Agent 评测从「结果」转向「过程」**：新基准 BizBench、CTXGAP 关注中间执行合法性与状态可恢复性。Qwen3.8 / DeepSeek-V4 在这些新维度上暴露「达成率高但严格成功率低 / 执行开销大」。
- **国产算力适配持续补齐**：DeepSeek 连续提交 `DeepGEMM-Ascend`、`DeepEP-Ascend`、`clangd-ascend`，昇腾侧内核已成形（对应 verl `#8251` 的 NPU 落地路径）。
- **论文亮点 EngramEdit**：把 DeepSeek Engram 条件记忆改造为**可编辑知识接口**，CoT 多跳准确率约为最强基线 **3×**。
- ⚠️ **待核实**：DeepSeek-V4.x-Flash、GLM-5.3-Flash、Qwen3.8-27B 等多次仅出现在第三方论文评测中，官方仓库未同步，需以官方渠道为准。
- **观察**：Qwen 系是事实上的「评测基座」；Kimi / Qwen 系已稳定进入第三方横评。

## 7. 大模型 · 国际

> 数据可用性：本月仅 W41/W42 有产出（最后成功 10-16）。以下覆盖 10-01~10-16；**10-17 之后仅有两條旁证**（Mistral Large 4 10-29、ThinkingBox 10-22），来自交叉方向。

- **OpenAI：GPT-6 全面开放 + 全新「Intelligent UI」**（10-07）。模型自主以文本/图表/按钮/表单组织回答、思考与作答交错、联网搜索问题平均**提早 44% 开始作答**；Sol/Pro 分层。官网导航已推进到 **GPT-6.1 Sol / GPT-6 Astra**。
- **Anthropic：Claude Haiku 5.5（10-07）**——迄今最便宜/最快的小模型，较 Haiku 4.5 **便宜约 75%**、首个支持**可调 effort**；Sonnet 5.5 缓存读取价格减半。非模型动作密集：新加坡办公室 + 政府 MOU、独立评测方说明、Cyber Mission。
- **Google：Gemini 4 Argon 系列三连发（10-13）**——主线模型 + Robotics 版本 + 安全说明，是本月份量最重的模型发布；配套 EmbeddingGemma 2（10-06，开源轻量多模态嵌入）。
- **Mistral 双线**：**Mistral Large 4（Le Chonk，10-29 发布，1T 总参 / A52B 激活，开放权重）**——单台 8×B300 即可做 LoRA 微调；另有 **Timestral（10-15）**：仅 **209M 参数**的概率预测模型，CPU 可跑且在预测任务上**超越更大模型**。
- **Meta Llama 全月开源侧沉寂**：llama-models 最新 release 仍为 v0.2.0（2025-04），窗口内无新增。
- **小模型 / 端侧两次被强化**：Mistral Timestral（209M 反超大模型）+ DeepMind × 新加坡端侧 Gemma 反诈骗（私聊场景零云端外泄）。
- **研究主线**：推理 scaling 从「堆长度」转向**解耦探索（ExpDis / RLVR）、预测条件执行、可编辑记忆**；学术侧三篇从目标分布、投票校正、投机搜索服务化切同一问题。「更长 ≠ 更好」成为共识。
- **评测方法论警示**：Pass@1 与 Pass@N 可能背离，说明 RL 更像「策略重加权」而非单纯「能力扩容」。

## 8. GitHub 热门 / 生态

> 数据可用性：本月仅 W41/W42 两份榜单（最后成功 10-16）。

- **Agent 生态是绝对主线**：TOP10 有 **8 个**与 AI Agent 直接相关，官方（Anthropic、NVIDIA、Cursor）与大厂（阿里、腾讯）同时发力，**插件 / 技能 / 运行时三层生态**快速成型。
- **「能力外挂」取代「模型崇拜」**：榜单由给 Agent 装专业能力主导——`morluto/rea`（用 Agent 逆向一切，单周 **+214,837** star 登顶）、`text-to-cad`（+1,994/周）、`diagram-design`（44 种图类型，+10,706）、`hyperframes`（HTML→视频，+5,123）、`SwiftUI-Agent-Skill`。
- **「记忆 + 上下文」成最热技术方向，本质是省 token**：`claude-mem`（跨会话记忆）、`context-mode`（工具输出沙箱化，号称减 **98%**）、`billion-context`（+628/周）、`xerj`（号称 **40× 省 token** 的 AI 搜索索引，+725/日）、`tokenspeed`（2,456 star）。
- **Skills 生态爆发，已成独立品类**：`mattpocock/skills`（**292,756** star，+12,292/周）、`addyosmani/agent-skills`、`cursor/plugins`、Anthropic / Spotify 官方插件齐上榜。
- **本地优先 / 数据自主走强**：`VoiceStudio`（本地版 ElevenLabs，当月 **+34.6k**）、`colibri`（纯 C 本地跑前沿 MoE）、`openGym`（自托管健身，+5,132/周）。
- **Agent 化的逆向工程意外走红**：`morluto/rea` + NSA `ghidra`（+5,613）同榜，说明安全/逆向是 Agent 能力的高价值落点。
- **非 AI 硬核仍有一席**：`AnyPS5`（PS5 可执行文件移植，+28,240）、`raddebugger`、`gods-eye-view`（卫星模拟）。
- **建议关注**：`agent-substrate/substrate`（Go，Agent Substrate 核心系统，+3,286/月）——Agent 运行时底座可能成为下一轮争夺点。

---

## 本月 3 条范式级变化

> 不是事件罗列，而是「什么东西今年和去年不一样了」。

### 1. 竞争面从「模型权重」移到「Agent 运行时」——harness 开始被当作可训练对象

去年的比较单位是 base model 的 benchmark 分数；今年 10 月的比较单位变成了**工具接口 + 反馈格式 + 控制流**。证据是三条独立的：

- **国产四强同周发的不是更大的模型，而是 harness**：DeepSeek `deepseek-harness`（everything is a plugin）、MiniMax `OpenAgentCore`、Kimi `kimi-code`/`kimi-agent-sdk`、Qwen `Qwen-Live-Harness`——一周内密集开源。
- **GitHub TOP10 有 8 个是「给 Agent 装能力」**：Skills 已成独立品类（`mattpocock/skills` 29.3 万 star），`cursor/plugins` 变成官方规范，`agent-substrate/substrate` 在做 Agent 运行时底座。
- **学术侧开始把 harness 当变量**：CoHARL（`2610.36469`）主张 harness 与 policy 协同演化，直接对冲 Agent-Lightning「部署时真实 harness、零改动」的立场。

**含义**：如果你的评估还停在「模型 A vs 模型 B」，你已经测错了对象——同一个模型换 harness，差异可能大于换模型。

### 2. 正确性从「不许崩」变成「不许静默错」——infra 从性能工程转向计量学

去年 infra 的 KPI 是吞吐、显存、OOM；今年 10 月最密集的产出是**不报错但算错**的修复：

- **verl 一周四条**（`#8406` 零 IS 权重被忽略、`#8362` logprobs_mode 被忽略、`#8376` logprob 舍入为 0、`#8367` outcome score 被丢弃）——四条都会让 A/B 实验结论**反向**。
- **FA4 beta37 七条变更中六条**是「未使用/越界数据污染输出」；Triton 3.9.0 同期修 Multi-CTA 同步、非对齐 TMA、E8M0 解码。
- 由此长出三个新研究面：内核**验证**（WarpDRF、RESOLVE 在 llama.cpp 里找到未知数据竞争）、**SDC 防护**（CSNB 的低成本 ABFT）、引擎级**确定性对账**（Vosti 点名 vLLM batch-invariant / SGLang deterministic）。

**含义**：loss 曲线不再是正确性证据。logprob mismatch、权重级 refit 校验、零 advantage 组占比这类「计量指标」应直接进监控告警——这是本月最该落地的工程结论。

### 3. 奖励面从「可验证答案」扩到「可验证世界状态」——数据瓶颈从标注变成造环境

去年 RLVR ≈ 数学题 + 代码单测，奖励信号只能来自「答案对不对」。今年 10 月出现了可复制的第二类：**世界状态 diff**。

- ThinkingBox-Training（Microsoft × HF，10-22）：507 个任务，直接拿**数据库最终状态**返回 1/0 当 reward；Qwen3.8-27B 在 **50 步 GRPO** 内平均成功率 **51.70% → 60.78%**、「20 次全对」任务数 **38 → 107**。
- 推论已被说透：数据库、文件系统、Git 状态、部署健康检查——**凡能被 diff 的都能当 reward**，奖励面比数学题宽一个量级。
- 同一逻辑反向渗透到 infra 自身：JustGoal（AI 写 kernel 超过专家）+ InfraDev（怎么评估 agent 造 infra）——**infra 也变成了 RL 环境**。

**含义**：瓶颈从「标注正确答案」（人工、线性、贵）变成「构造可 diff 的环境」（可自动生成、可规模化）。叠加本月 **Mistral Large 4 开放 1T 权重 + 8×B300 单节点 LoRA**，1T 级模型的 RL 后训练不再是闭源厂商专属。

---

## 跟踪列表月度评估

> 评估口径：「缺文件 ≠ 零产出」。10 月有 5 个方向在 10-16 后连续两周无采集，相关条目**不加不减**，仅在本月有实质证据时更新。

**本周/本月变动（已写入 tracking_list.json）**

| 主题 | 月度证据 | 处置 |
|---|---|---|
| **上下文工程与 token 经济性** | GitHub 双周榜单持续霸榜：`claude-mem`、`context-mode`（减 98%）、`billion-context`、`xerj`（40× 省 token）、`tokenspeed`；count 3 | watchlist → **active** |
| **推理/训练正确性与可复现性** | 四条 verl 静默 bug + FA4 6/7 + Triton 静默错数 + WarpDRF/RESOLVE/CSNB/Vosti + sampler mismatch 熵符号律；已跨 4 方向 | count 4 → **5**，并标注「转为应落地监控项」 |
| **Agent Harness / Agent Skills 生态** | 国产四家同周发 harness、Skills 成独立品类、CoHARL 提出 harness 可训练 | 升级为**第 9 方向的提请按默认否决永久关闭**（详见下）；主题本身仍留在 active 跟踪 |
| **MFSDP v2 生产化** | 10-16 当周有实质进展（ExecutionOrder 替换 IndexedOrder、dense/expert 独立分片、`partial_grad` 支持 `grad_comm_dtype`、共享层 MTP 反向修复）→ 本月**算有动态**，不降级 | 保持 active，count 5 |
| **长上下文与稀疏注意力** | 10-16 证据充分（Megatron `#7152`/`#7522`/`#8104`；DeepSeek DSA / MiniMax MSA / Qwen QSA+GDN 三家同周），此前「连续 2 期不可验证」的降级提议**撤销** | 保持 active，count 3 → **4** |
| **训推低精度一致性** | VeOmni QAT bf16 假量化、FSDP-Turbo 权重转置修复、MXFP8 on Blackwell 论文 | 保持 active，count 2 → **3** |
| 端侧 / 小模型 / 本地优先 | Mistral Timestral（209M 反超）、DeepMind 端侧 Gemma 反诈、`VoiceStudio`/`colibri` | 保持 watchlist，count 1 → **2** |
| 环境/执行基础设施效率 | Agentic RL 环境构造、verl 执行复用 | 保持 watchlist，count 2（未达 3） |
| 「可验证世界状态」奖励 | ThinkingBox 38→107，CoHARL 协同演化 | 保持 watchlist，count 1（本月首次） |
| 训练配置自动化与运行时自适应并行 | SGLang PD 在线切换、vLLM 调度控制项、TP/PP trade-off 论文 | 保持 watchlist，count 1 |

**removed：无。** 所有 watchlist 条目在 10 月均有活动（或本月新入），不满足「连续 2 月无动态」条件。

**🔴 长期未决项结算**

1. **Agent Harness 是否新增为第 9 方向** —— 已第 5 次提请（count 7），按 W44 约定的「11-01 月脑无回复即默认否决」规则，**永久关闭该提请**，不再占用每周决策带宽。主题继续在 active 跟踪列表中维护，证据照常累积。若后续要重开，需你明确发起。
2. **采集链路可靠性（P0，已第 3 周）** —— 这是本月最大的产出质量风险，且已从「偶发」变成「结构性」：W43 全缺（0/8）、W44 缺 5/8，且**缺失严格按批次分布**（06:00 批 5 个全失败、08:00 批 3 个全成功）。**已定位为晨间模型端点不可用，不是提示词或数据源问题。** 两条待你批准的动作：① 给 5 个失败任务配 fallback model；② 把 06:00–06:25 批整体挪到 08:00 后。**在此之前，月报的 5 个方向只能覆盖到 10-16，这是硬约束。**
3. **汇总三件套处置** —— 本月报即 11-01 运行，是「2700s 超时是否够」的验证窗口。仍建议方案 B：保留周 + 月，disable 季 / 半年 / 两年 / 三年。

---

## 数据可用性声明

| 方向 | 10 月覆盖 | 最后成功 | 说明 |
|---|---|---|---|
| Megatron | 10-01 ~ 10-16 | 2026-10-16 | 后半月缺失 |
| AI Infra 训练 | 10-01 ~ 10-30 | 2026-10-30 | ✅ 完整 |
| AI Infra 推理 | 10-01 ~ 10-16 | 2026-10-16 | 后半月缺失 |
| verl | 10-01 ~ 10-30 | 2026-10-30 | ✅ 完整 |
| Agentic RL | 10-01 ~ 10-30 | 2026-10-30 | ✅ 完整 |
| 大模型国内 | 10-01 ~ 10-16 | 2026-10-16 | 后半月缺失（含重要发布窗口） |
| 大模型国际 | 10-01 ~ 10-16 | 2026-10-16 | 后半月仅 2 条旁证 |
| GitHub 热门 | 10-01 ~ 10-16 | 2026-10-16 | 后半月缺失 |

**未做任何实时抓取**。缺失方向按流程红线标注，未据此判废或降级任何跟踪条目。

---

*报告生成：2026-11-01 07:5x (Asia/Shanghai) ｜ 数据基准：weekly_2026-W41 / W43 / W44 + 各方向 10 月最新一期*

