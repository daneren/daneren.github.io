# AI 技术每周进展汇总 — 2026 年第 48 周（W48）

**周期**：2026-11-21 ~ 2026-11-27
**生成时间**：2026-11-27 08:00 (Asia/Shanghai)
**数据来源**：daily_reports/ 各方向周报（2026-11-27）

---

## 1. Megatron / 训练框架

**一句话：本周是 GTP 的一周——论文与代码同期落地，Megatron 的并行抽象层正在被重写。**

- **GTP 论文+代码同步落地** 📄：arXiv 2611.32057《Generalized Tensor Parallelism》11/24 上 arXiv，把 DP/TP/SP/CP/FSDP 统一成「按 GEMM 做 all-gather」的框架；**2T MoE 在 12,288 张 GB300 上跑到 13.0 EFLOP/s、98% 弱扩展效率**，512 卡可跑 1M token。同周代码库出现 #9622（GTP checkpoint 走 TE 原生 subclass dispatch）、#9408（修 partial CUDA graph 反向捕获）、#9737（测试链路补齐）三条工程化提交，作者即论文一作 Shiqing Fan / Jiangfei Duan。**功能转正信号明确，是 Megatron-FSDP 的定向继任者。**
- **MTP / 投机解码成为工程主线** 📄：#8936 阻止 MTP draft-KV 前缀复用跨轮次级联（正确性修复）、#9489 把 MTP 层纳入 Hybrid block 单 TE graph 捕获、#9688 用单 Triton kernel 写 MTP draft-step attention metadata。与论文 2611.34092（HSM/HSGD）同波。
- **HSM/HSGD 零开销 MTP drafter 训练法** 📄：2611.34092 给出零推理开销方案，**平均接受长度最高 +52.2%**，EAGLE-3 场景训练峰值显存**低 48%**，实现已进 Megatron-LM；长 draft 用 HSM、短 draft 用 HSGD。
- **MFSDP / FsdpMuon 密集优化（本周提交量最大）** 📄：7 条，含 #9652 恢复 DP-Outer 梯度归约与反向重叠、#9549 按记录执行顺序为重计算预取、#9681 Newton-Schulz 迭代与通信跨 FSDP group 重叠、#9005 Muon 支持 HSDP/HFSDP、#9702 缓存 rank range。配套 #9817 新增 Muon/LayerWiseDistributedOptimizer **用户指南**——「准备对外推荐」的典型信号。
- **checkpoint 一致性成最大痛点** 📄：PR 队列中 #9488（torch DCP safe metadata load，已 Approved）、#9816/#9803（混合优化器 checkpoint 拓扑加载前校验）、#9819、#9434（CheckpointManager）五条独立工作都指向「改并行度/换优化器/重启续训时状态能不能正确恢复」。#9426 支持 ckpt adapter-only save/load（LoRA 场景省空间）。
- **Bridge 转换并入主仓** 📄：#9608 / #9517 把 Llama、GPT-OSS、DeepSeek-V3、Nemotron、Qwen 转换脚本全部 Port 进 MLM，#9428 加 Bridge 训练配置项；外部格式互转不再需要单独装 MBridge。
- **版本态**：本期无新 Release，0.20.1（11/19）处维护态；backport 含 MFSDP v2 EP checkpoint、MoK、THD attention graphs、DSv4 FLOPs、fused MLA KV RoPE MXFP8。main 分支 47 个 commit（11/23–11/25 峰值）。

## 2. AI Infra — 推理

**一句话：大版本后的修整周——TRT-LLM v1.3.0 是唯一正式发布，vLLM 在消化 v0.34.0 破坏性变更，SGLang 重心外移到 diffusion。**

- **vLLM：生产升级建议延后** 📄：v0.34.0 破坏性变更（block size 16→64、`gpu_memory_utilization` 语义变更、Model Runner V1 移除、ROCm 7.2 下线）才过一周，本周仍在修 Mamba prefix cache 与 KV offload 边界 bug（#67064 / #70068 / #69626），**建议等 v0.35，或专门回归「Mamba/混合模型 + prefix cache + PD 分离」三件套**。本周合并约 366 个 closed PR。
- **TRT-LLM v1.3.0 值得立即评估** 📄：Rubin 预览 + KV Cache Manager V2 默认开启 + 四类 drafter + Anthropic Messages API，覆盖面四家中最完整；同时上了 MXFP8 / W4A16 NVFP4 / 可调 NVFP4 **三套量化路径**（本周约 173 个 closed PR）。
- **SGLang v0.5.23 支持 TPU7x** 📄：通过 TorchTPU 插件接入；本周约 370 个 closed PR，重心外移到 diffusion（含租户隔离 PR）。引擎从「NVIDIA 优先」转向多后端并行维护。
- **KV cache 状态一致性成三引擎共同瓶颈** 📄：vLLM（Mamba checkpoint 切断、state 回滚错误）、SGLang（PP 下 sparse state 配对）、TRT-LLM（NIXL agent 恢复）同步在修同一类问题——prefix cache × PD 分离 × 混合架构 × 分层 KV 四特性叠加后的状态机无人系统验证，**是当前推理引擎最脆弱处，也是回归测试最该补的空白**。
- **投机解码研究重心转向「draft-target 分布对齐」** 📄：5 篇相关论文中 AsymSpec、Draft Calibration 都在改 draft 输入/输出分布而非造更好 drafter；**Draft Calibration 仅 temperature scaling 即得约 10% 接受长度收益、零成本**。工程侧同逻辑：vLLM draft KV cache dtype 对齐（FP8 target → FP8 draft cache）、TRT-LLM 基于接受率自动降级投机。收益不及预期时先查分布失配，别换 drafter。
- **量化进入「格式战争」** 📄：MXFP4 论文指出 rotation 对 MXFP4 有用、对 NVFP4 用处不大——**同一套 PTQ recipe 在 MX 与 NVFP4 间不可照搬**，需按格式专属调优。
- **多轮 agent 负载成为独立服务问题** 📄：PARK 论文优化「轮次间 KV 保留决策」，per-byte-epoch 复用价值指标比传统 LRU **吞吐高 36.7%**；agent 场景下 LRU 已明显是错的选择。
- **MoE 均衡策略按阶段分裂** 📄：RankCast 指出 prefill（token 数）与 decode（active expert 数）不均衡来源不同，统一均衡策略已到顶；与 TRT-LLM phase-aware 调度方向一致。
- **安全面下沉到 KV cache 层** 📄：BlockJack 的 paged KV 地址翻译攻击表明共享缓存层正成为新安全边界，三大引擎均无显式威胁模型文档。

## 3. AI Infra — 训练

**一句话：新硬件适配的收尾周，正确性 bug 多于新功能。**

- **FlashAttention `fa4-v4.0.0.beta41`（11-25 预发布）** 📄：SM100 因果注意力原生 MXFP8 PV 矩阵乘 + BF16 精度带兜底（#3022）；SM100 bwd sdO 按 fp32 dV staging 大小分配（#3065）；**#3208 修复 dKGemmKernel 在释放 accumulator 前未等 tcgen05.ld 完成的异步读写序竞态——这类 bug 不报错、只让 loss 曲线惄悄不对**。
- **Blackwell 全家桶（SM100/SM120/GB200/Vera Rubin）是共同压力点** 📄：FA 一周内连修 4 个 SM100/SM120 相关问题——#3135 varlen 反向 padded Q/dO 清零（NaN 污染梯度，已入 CI DEFAULT_TEST_TARGETS）、#2814 packed varlen GQA/MQA 反向 dK/dV 偏移修正、#2752 learnable_sink 支持。集群含 B200/GB200 或计划上 Vera Rubin 的，本周 patch 都应跟进。
- **NCCL `v2.32.7-1`（11-24）已在为 Vera Rubin 调优** 📄：改进 AllGather/ReduceScatter 峰值性能、修复 merged NIC 场景 NVLSTree 性能下降；新增 `NCCL_SYM_GINBUFF_MAX_SIZE` 限制 symmetric GIN kernel staging buffer（控显存）。
- **Triton 本周无新 Release（最新 3.9.0，10-27），但含 BC-breaking** 📄：#12721 收紧 TMA copy 的 buffer shape verifier（1 以只校元素总数不校形状，形状错时会 mbarrier 挂死）；**升级 Triton 前先重跑现有 Gluon/TMA kernel 编译，不要直接跟 main**。另有 #12935 grouped scan 编译期降 5.3%~11.4%、机器码 byte-identical（GB200 实测）、#12880 gfx1250 TDM 重排几何平均 1.10x。
- **DeepSpeed `v0.20.1`（11-24）** 📄：Fused CPU Adam step（#8841）、Ulysses opt-in 不均匀分片拒绝 + FPDT padding（#9059）、**TP=2 推理 one-shot P2P custom all-reduce（#8997，延迟导向）**、AutoEP 可跳过重算的 DeepEP combine（#8745）。
- **小切口高收益的通信/显存优化路线** 📄：DeepSpeed TP=2 one-shot P2P、NCCL `NCCL_SYM_GINBUFF_MAX_SIZE`、KIWI reverse offload（MoE 延迟 -2.3x）都是针对具体拓扑的精调而非通用重构，落地成本低、值得逐条评估。
- **两个待关注的空白** 📄：① SM120（消费级 Blackwell）软件支持仍是短板——FA #2814 作者明写本机无 SM80/SM120 硬件、端到端未验证；② SentryWard（warp-specialized kernel 形式化验证）值得小规模评估，看能否接进 CI 做 kernel 提交前静态检查。
- **AI 辅助 kernel 开发已成常态** 📄：FA #3205 的 Co-Authored-By 含 Claude Code 与 Perplexity。#3205 同时完成 CuTe DSL 4.7–4.9 废弃命名迁移（`cutlass.utils.*` → `cutlass.tensor_utils`），用 `compat.py` 版本门控保住 `nvidia-cutlass-dsl>=4.6.2` 下限。

## 4. GitHub Trending

**一句话：Agent Skills 连续第 4 周霸榜，本周质变是「垂直化 + 跨 agent 兼容」。**

- **周榜 TOP3 全是大厂 + 能力包** 📄：#1 `last30days-skill` +5,302⭐（跨 Reddit/X/YouTube/HN/Polymarket 的 30 天主题调研技能，总 75.7k）；#2 `kajisho5/ffmpeg-skill` +3,048⭐（42 个 FFmpeg 工具 + 机器可读契约 + MCP server）；#3 Meta `astryx` +2,635⭐（设计系统，「完全可定制 + agent ready」，总 33.3k）。
- **TOP10 中 6 个是「给 agent 的能力包/交互层」** 📄：last30days-skill、ffmpeg-skill、`google-labs-code/stitch-skills`（+2,616⭐，兼容 Antigravity/Gemini CLI/Claude Code/Cursor）、`modern-web-guidance-src`（+2,309⭐）、`plannotator`（+1,764⭐）、`claude-trading-skills`（+1,422⭐）。**新变化是领域垂直化：交易、视频剪辑、SEO、安全审计各自出现专用 skill 包，通用「写代码」类技能热度让位。**
- **技能包分发标准向 Agent Skills 开放标准收敛** 📄：stitch-skills 直接把「兼容 Antigravity / Gemini CLI / Claude Code / Cursor」写进简介；`anthropics/skills` 月增 +17,272⭐ 为事实标准所在地。
- **订阅池化与免费模型套利是最猛的单点增长** 📄：`dsh-our-free-model` 月增 **+47,629⭐**（总 88.1k，2026-09 新仓，免登录用 DeepSeek V4.1 Flash / Kimi K3）；`yetone/magpie` 月增 **+20,593⭐**（把 Claude/ChatGPT/Copilot/GLM/Kimi 订阅池化）。**用户实际瓶颈不是模型能力，是额度与入口。**
- **官方厂商全面接管榜单** 📄：月榜前十 Anthropic（skills）、Cloudflare（security-audit-skill +32,663⭐）、Meta（astryx）、Google（stitch-skills、modern-web-guidance）、阿里（`open-code-review` +2,259⭐/周，总 56.6k）、DeepSeek 各占一席。**开源 agent 生态的「标准」已不由社区定义。**
- **开发者工具重新定义：从「给人用的编辑器」到「给 agent 用的感官」** 📄：devtools-mcp、agent-browser、impeccable（+30,151⭐/月）、astryx、ffmpeg-skill 全是这个逻辑；`plannotator` 类「人审 agent 产出」的工作台连续三周上榜——全自动不是终点。
- **「记忆/上下文」是下一战场** 📄：`claude-mem` 月增 +17,424⭐（记录 agent 全过程 → AI 压缩 → 按需重注入），agent 无状态问题已被承认是产品级缺陷。
- **数据口径说明** 📄：本周 GitHub REST API 对本机出口 IP 限流（403），改以仓库页 `stargazerCount` 内嵌数据核对，13 个重点仓全部通过；仅 `OpenMausBot`（月增占总星 80%）保留口径存疑，仅作相对排名引用。

## 5. 大模型 — 国内

**一句话：本期无新文本旗舰，但基础设施层是近几周最密集的一周；四家工程重心已经彻底分叉。**

- **Kimi K3.1 Pro 权重于 11-25 更新，是本期唯一旗舰级实体动作** 📄：MoE **总参 2.8T / 激活 104B**、93 层（1 层 dense）、**69 层 KDA + 24 层 Gated DSA** 混合线性/稀疏注意力、**1M token 上下文**、原生多模态；Terminal-Bench 4.0 **65.7%**（超 GPT-6 Astra 58.2%，略低于 Claude Opus 5.5 66.4%）。同推 K3.1 Pro Highspeed（2–3×）。注意**发布日（blog 10-24）与权重落地日（11-25）错位近一个月**，只看 blog 或只看 HF 都会误判。
- **DeepSeek：五仓库同日推送，方向全部指向稀疏注意力（DSA）基础设施** 📄：3FS、FlashMLA（13.3k★）、DeepGEMM、DeepGEMM-Ascend、以及**新暴露的 DeepSelect（557★，专为 DSA 与 Sampling 设计的 TopK kernel）**；`deepseek-harness` 已达 **287.6k★**。权重侧零推送（最新仍为 V4.1-Flash-1017，11-10）。
- **DFly2 论文与工程动作严丝合缝** 📄：`arXiv:2611.34776` 证明 draft 可完全复用 target 的稀疏选择（draft 自身零 scoring pass、零私有 cache），在长上下文/agentic 上领先 **10.0–31.5%**，DS-V4.1-Flash 高并发等速下 **4K 集合吞吐 +62% / +81%**。同步开源的 DeepSelect 说明**稀疏选择正从模型内部机制变成可共享的公共服务层**。
- **反向证据：2611.32324 证明 top-k 独立排名存在无界组合误差** 📄：4 位置反例中 ranked pair 的 KL 散度是最优对的 **133.2 倍**，且该乘性 gap **无上界**。意味着所有 top-k 稀疏注意力 + KV 选择路线都存在未记账的组合误差项，DFly2 靠「覆盖九成」的经验值绕过、无理论保证。
- **Qwen：工程侧推 Agent + 实时多模态** 📄：`qwen-code`（31.0k★）+ `qwen-code-action`、**`FlashQLA`（772★，基于 TileLang 的线性注意力 kernel 库）**、`Qwen-Live-Harness`（304★）与 Live-Delivery-Plugin 补齐 Realtime 工程闭环；唯一一手技术输出是 **Qwen-Image-HD**（2611.32736，局部训练 + 分块自回归，每 tile 1K，Qwen-Image-Bench@4K 优于直接微调）。
- **MiniMax-H3 已成视频生成研究的公共 baseline** 📄：H3（11-24 更新，**6.01M downloads**）窗口内被三篇独立论文当实验底座——LiveVAE（VAE 编码 5.2–6.2×、解码 3.0–3.3×，配专用推理栈达 **13.4×**）、NeurCo（需求满足率 66.5%→69.3%）、Agentic LongLive（持久状态准确率 +26.3pt）。工程侧起盘 `MiniMax-Code-MiniApps`（「Agent 正在演化为下一代 OS」）与 `MiniMax-Provider-Verifier`。
- **「Vendor Verifier」成为跨厂商同步出现的新品类** 📄：Kimi `Kimi-Vendor-Verifier`（212★）与 MiniMax `MiniMax-Provider-Verifier`（56★）同周都在做「第三方推理服务是否真跑的是我们家模型/配置」的校验。**推断：推理服务商侧降级、量化偷工、context 截断已成规模性问题，可验证性开始被当作产品交付。**
- **假信号源预警** 📄：Qwen 四仓库 11-20 06:46 同一分钟刷新、MiniMax 四仓库 11-19 11:38 同秒刷新，均为**元数据维护**，不是新权重发布。
- **覆盖缺口** 📄：Qwen 官网 blog 纯 JS 渲染（旧站已废弃）、MiniMax 官网 news 抓取失败，两者的闭源定价/配额变动本期未验证。

## 6. 大模型 — 海外

**一句话：本周技术含量最高的是 GPT-6 的蛋白质设计论文——通用推理模型正侵蚀垂直科学模型的地盘。**

- **GPT-6 展示内生蛋白质设计能力（11/24，本周最重要）** 📄：预印本《GPT-6 as a Universal Foundation Model for Protein Biology》——**不调用任何专用生物模型**，仅靠推理 + 通用代码工具设计全新蛋白三维结构与序列；内部研究模型在多项任务上匹配或超过专用模型。湿实验（与 Onava 合作）中基于 GPT-6.2 设计的蛋白在 **5/5 靶点**均观察到结合证据，重设计抗体保持结合活性。**垂直领域的护城河正从「领域模型+领域数据」转向「通用推理+领域验证闭环」。**
- **BRIAR：reasoning RL 信用分配的几何（arXiv 2611.34746，理论最扎实）** 📄：证明 on-policy verifier 下前缀通过概率构成 [0,1] 有界 Doob 鞅，信用方差上界为 V(1−V)，**在「跑偏」（V→0）与「已吸收」（V→1）两端同时归零**。即难题早期与简单题后期的采样都是纯浪费，算力应集中在「尚未分叉」的决策点上。与 DLaR（token 级自适应随机性调制）互为印证。
- **长上下文瓶颈从「放得下」变成「留什么」** 📄：State Space Attention 用学习式 scorer 对每个 chunk 重打分以决定保留哪些历史表示，固定窗口 Transformer 成为「永远保留最近 token」的特例；配套 Gemini **API Tool Retrieval**（11/19 预览）在工具侧做检索式路由，数百工具中筛选以省 token。
- **Agent-as-a-Verifier（11/25）** 📄：批判标量 reward model「能排序但不能给可审计证据」，提出把验证做成 agentic 过程（工具调用 + claim 级核查），输出证据而非分数——与 test-time scaling、递归自我改进、自动化科研三条线直接相关。
- **反直觉结论：医疗 MLLM 打不过通用 MLLM** 📄：Sage-Med（35B/3B 激活）系统研究显示现有医疗 MLLM 普遍不如前沿通用 MLLM，**单纯扩模型主要提升文本能力而非多模态感知，开启推理也补不上视觉差距**。若可复现，一批垂直团队的技术路线需重估。
- **OpenAI 一周四线并行** 📄：科学（蛋白质）、安全（《Combatting adversarial distillation》防蒸馏）、基建（与 Cisco 推出 Linux 开源运行时 Shirudo）、商业化（11/24 单日 4 篇客户案例，iFood 在 **15,000 个仓库**规模铺开 coding agents）。
- **Google 走产品渗透** 📄：Gemini 进入体育产业运营（与 Golden State / Warriors / Chase Center 合作）、Search 的「Personal Intelligence」（接入 Wallet/Drive，从「查网页」到「查你的数据」）、Gemini API Tool Retrieval。
- **节奏分化** 📄：**Anthropic 处 IPO 静默期特征明显**（10/26 已递 S-1，News 页条目仍停在 11/9）；**Meta Llama 线实际已长期静默**——`llama-models` 最新 release 停在 2025-04-05，本周唯一确证提交是 PurpleLlama 的纯测试修复；Mistral 10 月密集发布后进入休整。
- **数据可靠性** 📄：Meta 官方 blog（ai.meta.com / about.fb.com）返回 400/404，产品级动态未完全验证，仅确认 GitHub 侧无模型相关变更。

## 7. verl / RL 训练框架

**一句话：一次架构级重构（vLLM refit 去 patch 化）+ 一批「静默失效」修复 + 精度语义系统性梳理，无新版本。**

- **#8780 是分水岭：vLLM refit 走官方 reload 生命周期** 📄：删掉 verl 侧自维护的 weight-update patch，改走 vLLM 官方 reload/update lifecycle，同时把 vLLM 抬到 **0.34.0**。长期减负，短期需重点回归 **PD 分离与 hybrid engine** 两种拓扑（配套 #8858 仍在补接线，含 VeOmni CI pin、M2N guards）。主分支 27 commits，最新稳定版仍为 **v0.9.1（09-20）**，两个月未发版。
- **两个 SGLang 参数透传 bug 建议立刻 cherry-pick** 📄：**#8868** 从不把 `rollout.max_model_len` 传给 SGLang 的 `context_length`（256K 限到 24K 的配置完全无效）；**#8875** 不注入默认 EOS stop tokens 也不转发 `ignore_eos`——`skip_tokenizer_init=True` 下 VLM checkpoint 会漏 stop token、**一直解码到 max_new_tokens**，属「训练数据被静默污染」。
- **量化/精度成为主线** 📄：**#8861** 在 FSDP engine 接通 trainer-side rollout weight quantizer（此前只有 VeOmni 路径完整）；**#8852** 新增 Qwen3.5-35B-A3B NVFP4 示例（native + QAT 双模式）；**RFC #8845** 提出显式 weight-source/precision policy，允许 `source=optimizer` 让 FP32 直接量化到 FP8/FP4，**跳过 `FP32→BF16→FP8` 的中间舍入（避免 `Q(R(W)) ≠ Q(W)`）**。
- **LoRA 路径补齐** 📄：**#7484** 把 LoRA+ 与 shared-outer MoE LoRA 的导出接到 optimizer/rollout 路径（补上 MoE 做 LoRA RL 的空白）；**#8032** 新增 `lora.resync_base`，sleep 时释放 LoRA base 权重（多 adapter 场景省显存）。
- **最明显的性能洼地：32B / FSDP 权重同步** 📄：**Issue #8790** —— V1 FSDP 下 32B 每步全量广播权重、约 **9s/step**，无 delta/bucketed sync 可选；对比 delta_sharded 在 TorchTitan 上的 **10.3x**，说明优化成果集中在了新引擎，主流路径没吃到。
- **高危正确性 bug** 📄：**Issue #8839（已 closed）** —— TiledMLP 在 `torch.chunk` 返回 chunk 数 < num_shards 时**静默丢弃累积梯度**，需确认修复版本。另 **#8797** 是「isolated 150x 但全局 -62%」的典型反面教材；**#8794** EngineCore 因 KV-cache 校验失败退出后 driver 不报错而是**无界挂起**。
- **本周最重量级新特性：rollout 容错** 📄：**#8856** opt-in rollout-restart fault tolerance + **fenced weight sync**（防新旧版本混用），是数十小时 GRPO 长跑的可用性关键；**#8833** 在 rollout 同步期间流式传输 offloaded 权重；**#8837/#8838** 把 **DPO** 正式拉进第一方（分片提交中）。
- **CTRL 论文直接对标并超越 verl async 基线** 📄：`arXiv:2611.27119` 提出第三种执行布局——每张 GPU 同时驻留 learner rank + 常驻 rollout engine（CUDA MPS 共享），优化器状态放 host、权重逐层通过有界 GPU 窗口流式传入，stateness 上限 2；24 个 workload 下达 verl 较强异步基线的 **1.11–2.24x**，8×H100 上是 `colocate_async` 的 **1.23x**。

## 8. Agentic RL

**一句话：agentic RL 正从「找到一个能跑的配方（GRPO + 可验证奖励）」进入「拆解这个配方每一条简化假设」的阶段。**

- **全败组（all-fail group）成最集中失效模式，两条解法路线已分明** 📄：**SPLICE**（`2611.34777`）只在当前策略轨迹上选一个 **splice point** 生成若干**有界 option**（不补全轨迹），用重复续写估值转成 return-weighted 局部目标——SWE-bench Verified 与 BrowseComp-Plus 上比 GRPO 高 **2.8–9.8 个百分点**，把初始失败 SWE 任务的「毕业率」拉高 **10.8 个百分点**，且**减少了 proposal model 的计算量**。对照路线是 hint-augmented GRPO（2611.23124）在**激活空间** steering，避免 hint 污染 prompt。
- **信用分配一周五篇，从 token 级下沉到模块/组件/节点级** 📄：MSPO（2611.32687，视觉编码器模块级 + CaPR 奖励，3B/7B 七个 benchmark 均值超现有 RL 调优模型）、AnchorCredit（2611.30881，多可验证组件）、CreditFilter（2611.27227，token 级 **forking value**）、SAEPO（2611.29936，SAE 特征）、BRIAR（2611.34746，推理树节点）。**共同诊断：GRPO 的「一个标量 advantage 广播到全部 token」在 agentic 场景已彻底不成立。**
- **BRIAR 提供理论骨架** 📄：证明 on-policy verifier 下前缀通过概率构成 [0,1] 有界 **Doob 鞅**，信用方差上界 V(1−V)，在 V→0（脱轨）与 V→1（吸收）两端同时归零；用边界缩放异方差边方差 + 两遍 **RTS 树平滑**在线性 O(|V|) 内算精确全局后验（消掉 O(m³) 矩阵求逆）。
- **rollout 预算不只是成本旋钮，它是学习目标的一部分** 📄：**Budget Internalization**（`2611.26172`，39 页）在 Qwen3.5-4B / Gemma4-E2B / Nemotron-3-Nano-4B 三个模型族、数学+程序化生成两类任务上证实：RLVR 用固定 rollout 长度上限训练后，模型在**更大预算下准确率停止增长、甚至低于 base model**，且效应**迁移到科学与编码**。消融：更强 KL 能保留更多 scaling 但降低 in-budget 准确率（明确 trade-off）；对截断轨迹强制给答案基本消除该效应、但也基本消除 in-budget 收益。**若训练 cap 8K 而评测允许 32K，评测分数很可能系统性低估模型。**
- **工程侧重心从「加功能」转向「修静默错误」** 📄：agent-lightning **#682（11-26 合并）** 修「被截断轨迹丢掉 outcome reward」——等于让最长最难那批样本变成无监督；AREAL **#2010** 确认的模型执行超时保留为零奖励而非丢弃样本；verl #8875/#8868 同理。**共同特征：不报错但训练数据错，伪装成「模型不够好」。**
- **TRL v1.19.0（11-25）是本周唯一大版本** 📄：DistillationTrainer 支持多教师（teacher dict + `teacher_id` 选教师）与 **`environment_factory`**（agent 可在有状态环境中被蒸馏，不再只能走 GRPO）；AsyncGRPO packing 重写使 planning+packing **18s → 1s/pass**、训练 tokens/s **+28%** 且 batch bit-identical；packed SFT SDPA 路径 **2.06 → 1.02 s/step**；修复「微调后模型不在回合结束处停」（核对 3000 个最常下载 Hub repo 中的 348 个匹配 checkpoint）。
- **安全侧出现「训练管线即攻击面」完整证据链 → 建议升级为 active** 📄：**Bait**（2611.16369）$20 的有害 agentic RL 就能洗掉安全对齐（RL-as-a-Service 商业模式自带问题）；**Best-of-N in VLA**（2611.33398）验证器不准时增大 N 就是增大 reward hacking 机会（更多计算 = 更不安全）；MSR 的 dormant neuron backdoor 从权重层植入。一周内三条独立线索都指向训练/部署管线而非模型本体。
- **LoRA 在 RLVR 下不是「廉价全参数微调」** 📄：`2611.27148` 的 rank collapse（低 rank 稳、过阈值突崩）意味着 **rank 存在失稳边界、不是越大越好的单调旋钮**——对所有用 LoRA 省显存的 agentic RL 实践是直接告警。
- **Agent-Lightning 本周无新版本（仍 v1.0.3）** 📄：PR 集中在 **rollout 生命周期与失败语义**（#706/#707/#709/#649），说明 v1.0.3 之后在做硬化而非扩张。参考基线：Qwen3.5-9B 端到端编码 agent SWE-bench Verified **41.8% → 56.4%**（+14.6pp）；Qwen3.5-35B-A3B **仅 1.8K 训练样本**从 **47.8% → 61.6%**（+13.8pp）。

---

## 本周最重要的 5-8 条

1. **GTP 论文与代码同期落地，Megatron 并行抽象层被重写**（arXiv 2611.32057 + #9622/#9408/#9737）。把 DP/TP/SP/CP/FSDP 统一成「按 GEMM 做 all-gather」，**2T MoE 在 12,288 张 GB300 上跑到 13.0 EFLOP/s、98% 弱扩展效率**，512 卡可跑 1M token。功能转正信号明确，是 Megatron-FSDP 的定向继任者。做超大 MoE 或百万级长序列的团队应开始评估迁移路径。

2. **GPT-6 展示内生蛋白质设计能力，通用推理侵蚀垂直科学模型**（11/24 预印本）。不调用任何专用生物模型，仅靠推理 + 通用代码工具设计全新蛋白，湿实验 **5/5 靶点**均观察到结合证据。**垂直领域护城河从「领域模型+领域数据」转向「通用推理+领域验证闭环」**——对做行业模型的团队是个坏消息。

3. **Budget Internalization：rollout 长度上限被模型「内化」成约束**（2611.26172）。在三个模型族、两类任务上证实：固定 cap 训练后，模型在更大预算下准确率停止增长甚至低于 base。**若训练 cap 8K 而评测允许 32K，你的评测分数很可能系统性低估模型，而「RL 提升」有一部分只是在预算内变聪明。** 本周最该立刻自查的一件事。

4. **稀疏注意力路线迎来强工程 + 强反证同时到位**。DFly2（2611.34776）证明 draft 可完全复用 target 的稀疏选择，长上下文/agentic 领先 **10.0–31.5%**、DS-V4.1-Flash 高并发吞吐 **+62%/+81%**，配套 DeepSelect TopK kernel 同周开源；但 2611.32324 严格证明 top-k 独立排名存在**无界组合误差**（反例 KL 差 **133.2 倍**）。**这条路线目前靠经验覆盖率而非理论保证在跑。**

5. **KV cache 状态一致性成三大推理引擎共同瓶颈，vLLM 升级建议延后**。vLLM（Mamba checkpoint/state 回滚）、SGLang（PP 下 sparse state 配对）、TRT-LLM（NIXL agent 恢复）同步在修同一类问题——prefix cache × PD 分离 × 混合架构 × 分层 KV 四特性叠加后的状态机无人系统验证。**生产环境建议等 v0.35**；TRT-LLM v1.3.0 反而是本周期唯一值得立即评估的发布（Rubin 预览 + KV Cache Manager V2 默认开 + 四类 drafter）。

6. **verl #8780：refit 改走 vLLM 官方 reload 生命周期，删自维护 patch**。架构级重构，长期减负、短期需重点回归 PD 分离与 hybrid 拓扑；同周两个 SGLang 参数透传 bug（#8868 `max_model_len` 不生效、#8875 VLM 漏 EOS 一直解码到上限）建议立刻 cherry-pick——后者是「训练数据被静默污染」类 bug。另 Issue #8790：32B/FSDP 每步 **9s** 全量广播，是当前最明显的性能洼地。

7. **Agentic RL 一周五篇信用分配论文，系统性清算 GRPO 的简化假设**。MSPO/AnchorCredit/CreditFilter/SAEPO/BRIAR 分别打模块/组件/token/SAE 特征/树节点；BRIAR 用 Doob 鞅证明信用方差上界 V(1−V)、在两端归零，给出理论骨架。同期 SPLICE 解「全败组无梯度」（SWE-bench Verified +2.8–9.8pt，且**减少** proposal 计算），工程侧 agent-lightning #682、AREAL #2010 在修「截断/超时轨迹丢奖励」。**共同特征：不报错但训练数据错。**

8. **Agent Skills 连续第 4 周霸榜，官方厂商已接管标准**。周榜 TOP10 中 6 个是 agent 能力包，且从通用编程转向交易、视频、SEO、安全审计等垂直领域；stitch-skills 把「兼容 Antigravity/Gemini CLI/Claude Code/Cursor」写进简介。月榜前十 Anthropic、Cloudflare、Meta、Google、阿里、DeepSeek 各占一席——**开源 agent 生态的「标准」已不由社区定义**。另：`dsh-our-free-model` 月增 **+47,629⭐**、`magpie` **+20,593⭐**，说明用户真正的瓶颈是额度与入口，不是模型能力。

---

## 附：本期数据完整性

| 方向 | 当日文件 | 状态 |
|---|---|---|
| Megatron | megatron_2026-11-27.md (17.9 KB) | ✅ 4/4 数据源 |
| AI Infra 推理 | ai_infra_inference_2026-11-27.md (19.3 KB) | ✅ 4/4（GitHub 限流已绕过） |
| AI Infra 训练 | ai_infra_training_2026-11-27.md (12.3 KB) | ✅ 5/5 |
| GitHub Trending | github_trending_2026-11-27.md (16.7 KB) | ✅ 4/4（REST 限流，改用页面数据） |
| 大模型 国内 | llm_cn_2026-11-27.md (15.9 KB) | ⚠️ Qwen/MiniMax 官网 blog 抓取失败 |
| 大模型 海外 | llm_intl_2026-11-27.md (12.5 KB) | ⚠️ Meta 官方 blog 400/404 |
| verl | verl_2026-11-27.md (18.1 KB) | ✅ 全源正常 |
| Agentic RL | agentic_rl_2026-11-27.md (38.3 KB) | ✅ 全源正常（含上周 403 补齐） |

**8/8 方向文件均存在且为当日产出（06:10–07:21），本期周报可用于技术判断。** 两处降级说明均为「官方站反爬」而非信号缺失，不影响结论。

---

*本期周报由 OpenClaw 自动生成 | 2026-11-27 08:00 CST | 仅基于当日 8 份日报的「新发现」与「总结」章节，未重新抓取网络数据*
