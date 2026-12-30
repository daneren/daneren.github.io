# AI 技术每周进展汇总 · 2026-W41

- **周次：** 2026-W41（2026-10-02 ~ 2026-10-09）
- **生成日期：** 2026-10-09（周五）
- **覆盖方向：** Megatron / AI Infra 推理 / AI Infra 训练 / GitHub 热门 / 大模型国内 / 大模型国际 / verl / Agentic RL
- **来源标注：** 📄 = 来自本周各方向周报文件（daily_reports/<方向>_2026-10-09.md）；🌐 = 实时抓取（本周该方向无周报文件）

---

## 1. Megatron　📄

- **版本：** 26.09 系列本周连发 **alpha.rc1 / alpha.rc2 / beta.rc1**（10-06~10-08）；beta.rc1 引入 **注意力与 GDN 的整块选择性重算**（whole-block selective recompute）——本周最值得关注的性能特性。稳定版仍为 Megatron Core **0.19.2**。
- **代码主线三条：** ① MoE 性能（MXFP8 permute 融合 #7660、冗余确定性分配消除 #7096）；② **DCP V2 动态上下文并行**（[2/4] MoE losses 运行时可感知 #7046，1/4~4/4 分阶段落地）；③ **MFSDP v2 / DBuffer** 内存与通信原语（延迟梯度同步 #7854、TensorAtomic 布局 #7672、uneven collectives #7671）。
- **PR：** Open PR ≈ 1,129、Issues 458；社区 KDA 混合层（#7054，38 评论）与 mHC 支持（#7521）进入 Final Review。
- **论文：** 本周 MoE 通信/显存优化密集——**Expert Coupling**（相关专家放置 + token 洗牌，all-to-all 降 1.16–2.63×）、**RelayMoE**（环形重路由，吞吐最高 2.02×），均以 Megatron-LM 为基线。
- **信号：** MFSDP v2、DCP V2 持续推进；仓库开始内建 agent skill（#7982）。

## 2. AI Infra 推理　📄

- **vLLM v0.31.0（10-05）：** 717 commits / 307 贡献者，全面适配 **DeepSeek-V4.1-Flash**——**NVFP4 压缩 KV cache 成 SM100 默认路径**、FlashMLA mega attention、Mega-Gate / MegaMoE 融合、Engram 分片与跨 DP 共享；CUDA 13.0 设为默认，新增 XPU/CPU/macOS wheel。
- **SGLang v0.5.21（10-02）：** 779 PRs；最大亮点 **PD 实例可在线切换 prefill/decode**（#28403，无需重启）+ **前缀缓存迁到 Rust core**（#39627）；DeepSeek-V4.1 长 prompt 首 token +22%、Kimi K3 prefill +20.6%；新增 `/v1/decisions`、`/v1/score` API。
- **TensorRT-LLM：** 处 1.3.0 RC 稳定期（rc29）；**破坏性变更**——移除 AutoDeploy、升级 PyTorch 2.14 / Triton 3.8 / C++20。
- **共同趋势：** ① 稀疏注意力 + 压缩 KV 后「索引 / 选专家」成新瓶颈；② 解码器边界算子大融合；③ PD 分离走向运行时可变；④ 正确性/可复现性开始与引擎实现「对账」（Vosti 论文点名 vLLM batch-invariant / SGLang deterministic 模式）。

## 3. AI Infra 训练　📄

- **主线：** SM100/SM103（Blackwell）内核**收敛与去特化**——FA4 将 hd256 专用前/后向内核并入通用 `FlashAttentionForwardSm100`；SM100 解码引入 S/P ping-pong。
- **FlashAttention：** fa4-v4.0.0.beta34（10-07，CUDA 13 + PyTorch 2.15 修复）；⚠️ **安全**：2.8.3.post2 回移植 **CVE-2026-31253**（`torch.load` 的 `weights_only=True`），2.8.x 用户建议尽快升级。
- **Triton：** AMD 后端提速明显（本周近半合并 PR 与 AMD CDNA5/RDNA4 相关：FP8/FP4 硬件转换、packed FMA）；NVIDIA LLVM PTX 上限升至 9.4。
- **NCCL / DeepSpeed：** NCCL 继续 GIN/CFT 与 Rubin（SM107）支持；DeepSpeed 转向 **AutoEP/MoE 专家并行、Muon 优化器、连续批处理 rollout**。
- **论文热点：** 内核**验证**（WarpDRF、RESOLVE——在 llama.cpp / mega-kernel 中发现未知数据竞争与 bug）、Agent 生成内核（D2K-Bench、MetaKernelBench）。

## 4. GitHub 热门　📄

- **Agent 主线继续统治榜单**：`Agent-Reach`（+6.9k，给 Agent「互联网之眼」）、`mattpocock/skills`（+6.9k）、`thedotmack/claude-mem`（跨会话记忆）、`heygen-com/hyperframes`、`mvschwarz/openrig`（多 Agent「持久团队」）。
- **「记忆 + 上下文」成最热技术方向**：`claude-mem`、`vectorize-io/hindsight`、`mksglu/context-mode`（工具输出沙箱化，号称减 98%）。
- **Skills / 插件生态爆发**：`mattpocock/skills`、`addyosmani/agent-skills`、`cursor/plugins`、Anthropic / Spotify 官方插件齐上榜。
- **本地优先 / 数据自主走强**：`VoiceStudio`（本地版 ElevenLabs，本月 +34.6k）、`colibri`（纯 C 本地跑前沿 MoE）、`openGym`（自托管健身）。
- **非 AI 硬核**：Epic `raddebugger`、`gods-eye-view`（卫星模拟）、`text-to-cad`（文生 CAD）。

## 5. 大模型国内　📄

- **共同转向：从「发布更大模型」到「发布更好的 Agent 运行时与推理内核」。**
  - **DeepSeek：** `DeepSelect`（DSA 稀疏注意力 TopK 内核）+ `deepseek-harness`（★245.7k，插件化 Agent 框架）。
  - **MiniMax：** `minimax-code` + **`OpenAgentCore`**（自托管 OpenAI Agents API + 多 Harness，均 10-08 提交）。
  - **Kimi：** `Kimi-K2.5`（视觉 Agent）、`kimi-code`、`kimi-agent-sdk`。
  - **Qwen：** `Qwen3-TTS`、`Qwen-AgentWorld`（语言世界模型）、`Qwen-MM-Plugins`。
- **论文：** **EngramEdit**（把 DeepSeek Engram 条件记忆改造为可编辑知识接口，CoT 多跳准确率约为最强基线 3×）、子 Agent 动态并发实证（13 类失败模式）、SemanticFold（上下文压缩非单调，给「压缩」泼冷水）、EncBank（可复用编码器记忆，prefill +1.40x）。
- **观察：** Qwen 系是事实上的「评测基座」；Kimi / Qwen 系已稳定进入第三方横评。

## 6. 大模型国际　📄

- **OpenAI：** **GPT-6 全面开放 + 全新「Intelligent UI」**（模型自主以文本/图表/按钮/表单组织回答、思考与作答交错、联网搜索问题平均提早 **44%** 开始作答）；Sol/Pro 分层。
- **Anthropic：** **Claude Haiku 5.5**——迄今最便宜/最快的小模型，较 Haiku 4.5 **便宜约 75%**、首个支持可调 effort；Sonnet 5.5 缓存读取价格减半。
- **Google DeepMind：** 本周官方 blog 无新增发布（前沿进展仍处上月区间）。
- **Meta Llama：** 本周无新模型/仓库更新，开源侧沉寂。**Mistral：** 仅工程/客户端提交（llm-d-router、mistral-vibe），无新基座。
- **研究主线：** 推理 scaling 从「堆长度」转向「解耦探索（ExpDis / RLVR）、预测条件执行、可编辑记忆」；「更长 ≠ 更好」成为共识方向。

## 7. verl　📄

- **无新版本**，稳定版仍为 v0.9.1（09-20），开发线进入 `0.10.0.dev`。
- **代码改动偏低：** 主分支近 7 天仅 7 次合并（集中在 10-08），聚焦 **Ascend NPU 硬件适配**、CI 与 profiler/padding 基础设施。
- **社区提交活跃：** 新建约 40 PR / 6 Issue，两大主线——① **MXFP8 量化 rollout 系列 PR（连续 7 篇 #8127–#8132）**，打通 Megatron 训练侧与 vLLM/SGLang rollout 侧一致性；② 多硬件后端（ROCm MI355X / Intel XPU / TPU / Ascend）。
- **正确性议题（值得警惕）：** Issue #8154（FSDP BF16 加载量化 FP32 RoPE `inv_freq`，改变 log 概率）、#8091（融合 kernel 绕过 FSDP2 LM-head hooks）。
- **论文：** 多篇以 verl 为载体揭示**训练框架隐性 bug 与比较陷阱**（PTH 对照检查、Filter Metric 幻影优势、Interface-Induced Trajectory Censoring），verl 正成为 RL 后训练研究的事实基线。

## 8. Agentic RL　🌐（本周无周报文件，轻量实时抓取）

- **可扩展性/效率：** **NeMo-DCR**（arXiv:2610.08430，10-06）——面向**万亿参数规模**的位精确（bit-exact）delta 压缩 refit，服务大规模 Agentic RL 训练-推理权重同步；**ThunderSyncRL**（arXiv:2610.05935，10-05）——Agentic RL 的无损加速。
- **应用侧：** **VideoEvolve**（arXiv:2610.10183，10-07）——用交替 Agentic RL 协同演化「记忆 + 检索」，服务长视频理解。
- **多智能体 RL 活跃：** 交错参与下的合作（2610.07578）、共享约束下的责任分配（2610.07491）、零样本协调（2610.06025）、一步在线多智能体流策略（2610.01882）等。
- **与 verl 的呼应：** 本周 verl 的 agent 请求恢复优先（#8135）与 MXFP8 rollout 打通，正对应 Agentic RL 训练-推理一致性与吞吐问题。
- **备注：** 该方向自 2026-09-25 后无周报文件，本条为一次轻量实时抓取（ArXiv），未做深度挖掘。

---

## 动态跟踪列表更新（tracking_list.json）

**规则执行：** 新发现 ≥2 次 → watchlist→active；连续 4 周无进展 → active→watchlist。

| 主题 | 本周证据（跨方向） | 处置 |
|---|---|---|
| **MFSDP v2 生产化** | megatron：#7854 延迟梯度同步、GlobalLayout、TensorAtomic、DBuffer 原语密集提交（第 4 期） | watchlist → **active** |
| **MoE 低精度训练链路（NVFP4/FP4/MXFP8）** | megatron（MXFP8 permute 融合 #7660 / #7992）+ ai_infra_training（Triton NVFP4+MXFP4 #12135）+ verl（MXFP8 rollout 7 连发 #8127–#8132） | watchlist → **active** |
| **Agent Harness / Agent Skills 生态** | github_trending（skills / claude-mem / openrig 霸榜）+ llm_cn（DeepSeek harness / OpenAgentCore / kimi-code）+ llm_intl | watchlist → **active** |
| **推理/训练正确性与可复现性**（新） | ai_infra_inference（Vosti 确定性推理）+ verl（PTH / Filter Metric / Trajectory Censoring）+ ai_infra_training（WarpDRF / RESOLVE 内核验证） | 新增 **watchlist**（cross 3 方向，需再次出现则升级） |

---

## 本周最重要的 5–8 条

1. **DeepSeek-V4.1-Flash 成为三大推理引擎共同靶心，压缩 KV 是关键杠杆** —— vLLM v0.31.0 把 NVFP4 压缩 KV + FlashMLA mega attention 设为 SM100 默认；SGLang 长 prompt 首 token +22%。
2. **SGLang PD 实例可在线切换 prefill/decode（无需重启）** —— 推理系统从「静态调参」迈向「运行时自适应」；前缀缓存同时迁到 Rust core。
3. **OpenAI 发布 GPT-6 + Intelligent UI** —— 生成式 UI 成为模型原生能力（流式渲染组件、思考/作答交错、联网作答提早 44%）。
4. **Anthropic Claude Haiku 5.5 降本约 75%** —— 小模型军备升级，厂商竞争重心从「最强」转向「最强性价比」。
5. **Megatron 26.09-beta.rc1 引入注意力 + GDN 整块选择性重算**；DCP V2、MFSDP v2 两条架构级主线持续推进。
6. **国产四强一致转向 Agent 运行时/推理内核** —— DeepSeek `DeepSelect`+`harness`、MiniMax `OpenAgentCore`、Kimi `kimi-code`、Qwen `AgentWorld`。
7. **verl 打通 MXFP8 训练-推理一致性（连续 7 篇 PR）**，同时暴露 FSDP BF16 量化 FP32 RoPE 的静默精度隐患（#8154）。
8. **内核「验证」成为新热点** —— WarpDRF / RESOLVE / Vosti 共同指向：AI 写内核之后，瓶颈从「生成」转向「可信验证」。

---

*生成方式：优先提炼本周各方向周报文件（7/8 方向 📄）；Agentic RL 因本周无文件，做一次轻量实时抓取（🌐）。*
*注：web_search 提供方当前不可用，实时抓取改用 ArXiv API / web_fetch。*
