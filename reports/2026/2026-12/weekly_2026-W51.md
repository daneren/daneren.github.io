# AI 技术每周进展汇总 · 2026-W51

- **周期**：2026-12-14 ~ 2026-12-18
- **生成时间**：2026-12-18 08:00 (Asia/Shanghai)
- **数据来源**：daily_reports/*_2026-12-18.md（8 个方向当周文件全部齐全）

---

## 1. Megatron / 训练框架

📄 来自 `megatron_2026-12-18.md`

- **Megatron Core 0.21.0 于 12-17 发布**，本月最大节点；changelog 覆盖 Inference / FSDP / MoE / DSA / 量化 / CUDA Graph / CI 七大块，主线从 0.20.1 跨到 0.21。26.x 容器系列本周无新标签。
- **MFSDP v2 重构方向明确**：按 mesh 轴给独立对称内存 barrier 通道，分片梯度保持优化器布局、`partial_grad` 尊重 `grad_comm_dtype`、dense 与 expert 分片策略解耦——为 MoE+dense 混合模型的通信/计算彻底分离铺路。
- **shared-prefix packed batch 是本周最横切的特性**：RL packer 每 bin 只存一份 prompt，transformer 用三个 `PackedSeqParams` 字段表达，SSM(GDN)/Mamba stock kernel 同步支持；一个抽象打通 RL packer / 注意力 / SSM 三条路径，多轮对话与 agentic RL 受益最大。
- **batch-invariant 推理成为独立工作线**：RMSNorm 前向/输入梯度修复 (#6859)、full-reduction mean 误返回 sum (#8242)、MoE combine 改 fp64 累加 (#8195) 三项同周出现，指向 rollout 与训练侧 logprob 可对齐的可调试性。
- **DSA 稀疏注意力继续推进**：min-memory kernel、KPool indexer、NoPE MLA、FP8 indexer 控制、DSA+GQA 的 TP/SP。
- **原生 PEFT (LoRA) 进入主线 ([PEFT 1] #9765)**，同时有 HF PEFT adapter 导出 PR；MoE upcycling 修复 `fix GLU splitting, Squared-ReGLU scaling, and biases (#10486)`；CI flaky 批量 quarantine + 挂死 rank 主动退出修复。
- 📄 论文侧仅 2 篇命中（NexTron RAM-centric 训练引擎、RedRSI-RL agent 自改进后训练栈），检索 arXiv 需过滤同名天体物理 MEGATRON 论文。

## 2. AI Infra · 推理

📄 来自 `ai_infra_inference_2026-12-18.md`

- **版本节奏**：窗口内唯一 release 是 TensorRT-LLM `v1.4.0rc7`（12-15）；vLLM `v0.35.0`（12-08）与 SGLang `v1.0.0`（12-04）均在窗口外，两项目本周以 fix/refactor/CI 为主，处大版本后收敛期。窗口内 merged：vLLM 571 / SGLang 618 / TRT-LLM 293。
- **KV cache 分层与卸载是三家引擎共同的技术债集中区**：vLLM 一周 5 个连环 KV Offload bugfix；TRT-LLM rc7 已知问题清单暴露 KV cache manager V2 未稳定——chunked prefill + 超容量请求直接 crash 整个 server，是生产部署硬阻断项。
- **安全议题（投机解码语料，不是 KV cache）**：Beyond KV Isolation 实现 30/30、38.9% 精确重建，已在 SGLang 与 vLLM 双引擎复现；RouteLeak 显示路由层排队争用泄漏可绕过 cache salting，缓解手段是 namespace-aware routing key（泄漏 100% → 12%）。
- **低精度可复现性是规范缺口**：OCP MX 里 MMA 累加语义是实现定义，同模型同量化在不同 GPU 上 log-prob 不一致；Roofline 忽略通信会系统性高估优化空间（5.1–10.4x 天花板偏差）。
- **SGLang 1.0 的“严格化”会打到自动化部署脚本**：0.5 时代静默容忍的配置现在启动即失败，admin 路由需独立 key，升级前需扫 launch command 与网关鉴权。
- **AMD 侧进展务实**：vLLM Ergo MI355X recipe 按并发点分别调参并附 1 小时实测，c64 从 39.3k → 44.2k tokens/s/GPU，代价是 c4 从 4.95k 回退到 4.61k。
- 📄 论文风向：投机解码的“语料 / 树构建 / draft 训练”三层同时被优化（ReTree、WETAP、DraftBridge、SpeCo 四篇，窗口内投机解码共 6 篇）。

## 3. AI Infra · 训练

📄 来自 `ai_infra_training_2026-12-18.md`

- **FlashAttention 4 `fa4-v4.0.0.beta44`**：SM100/103/107 `head_dim=512` forward 与 `128+512` GQA MLA decode 落地；SM100 backward 跳过对角外 causal mask、2CTA 改用 constant cluster destination；SM90 按 16MB K/V 预算切 L2。同时修掉 block-sparse backward 的 mask_mod 契约不匹配这类“静默算错”bug。
- **Triton 无 release，但 GSan 扩到 AMD gfx1250**（处理 AMD workgroup 可抢占迁移、用 wave 级 try-lock）；FPSan 主动回退自己拖慢 GB300 NVFP4 matmul 的 i16 dot 优化（`#13306`，MMA 内循环 local load 从 0 变成 190 次）。
- **DeepSpeed 0.20.3 + `#8784`**：TorchAO 作为 quantizer 适配器接入（DeepSpeed 只保留模块选择、AutoEP routing/padding、通信与生命周期）；**HiFloat8 首发目标是 Ascend 950DT NPU**，国产 NPU 低精度训练首次进入主体配置示例，同时开放实验性 CUDA FP8 dense（单节点 +1.8~2.4%，双节点 MB2/GAS4 −6.98%）。
- **长尾静默错误修复**：`#9303` Triton layer_norm int32 row-offset 溢出、`#9265` AutoEP 冻结专家恢复。
- **NCCL 连续第二周零活动**（commit + release 双源停在 11-24）；下期应把“2.33 系列首个 RC 是否出现”作为明确验证项。
- **形式化验证从单篇论文长成体系**：VeriTile（Lean 验证 Triton，176/177 实数目标通过）、KCert（Rocq 验证 pass 库，LLM 成本降 30–41%）共同选择“验证可复用 pass/语义而非单个 kernel”；KernelFuser 指出“输出正确但改坏参数更新”的真实风险。
- **Rubin 代码级信号**：Gluon `#13291` 出现 `tcgen05_fence`（标题写明 for Blackwell and Rubin）。

## 4. GitHub Trending

📄 来自 `github_trending_2026-12-18.md`

- **「Skydive 替代战」72 小时成型**：新建库里 4 个出现 3 个 OpenAI Skydive「语音+看屏幕操作桌面」替代——`walidboulanouar/freefall`（12-15 建库，25,561 星 / 4,520 fork，Python，macOS）、`saadkamal/opensky`（4,734 星，跨平台）、`lymvista/DeskDive`（2,213 星，Rust，~17MB，<6ms 截屏）。本周真实新赛道，下周需复核是否留存。
- **「上下文工程」取代「模型能力」成为主线**：context-mode（+6,499）、last30days-skill（月 +17,534）、claude-code-best-practice、khazix-skills——前十中 4 个在解决“别把上下文撑爆”；推理引擎（magnitude / basalt）是另一条独立主线。
- **大厂开始圈地技能生态**：同周 Anthropic（skills 20.9 万）、Google（stitch-skills）、Salesforce（sf-skills）、OpenAI（plugins）、Cursor（plugins）全部在月/周榜，技能从社区合集变成厂商 SDK；中文个人合集（khazix 2.4 万星）时间窗不会太长。
- **榜单口径问题**：榜首 `twobirdsfly/Hentai-Park` 一周 12,710 星（占总星 66%），为成人内容客户端，建议做分类剔除；`anomalyco/blood` fork/star 仅 1.3%（31/2,383）标“口径存疑”、疑刷星。
- **核对缺口**：本期 API 配额两次打满（/repos 与 search 各一次），`repo:` 核对从全量退化为抽样 18 个，另有 8 个项目仅 Trending 单源、未交叉验证（khazix-skills、sf-skills、stitch-skills、superpowers、CLI-Anything 等）。
- 其他新面孔：`anomalyco/blood`（零 unsafe 安全系统语言，2,383 星）、`azakhary/humanoit`（开源 3D 角色编辑器 1,568 星）、`Exploit-Garbage/Plumb`（多 agent 自主 0-day 研究，814 星）。

## 5. LLM · 国内

📄 来自 `llm_cn_2026-12-18.md`

- **DeepSeek-V4.1-Flash-1214（12-14 发布，权重同日开源，MIT，fp8）**：本周国内唯一真正的版本发布，主攻长程 agent / Computer Use，API 仍走 `deepseek-flash` 别名、定价不变；HF 仓库 3,574 likes / 66,827 downloads，`image-text-to-text`（Flash 已多模态）。
- **训练硬件是最值得抄的一条**：官方明确“jointly trained on NVIDIA **and Ascend 950DT** GPUs”，国产加速卡首次进入主力旗舰 Flash 的训练路径；并公开 `Internal-Ascend-Kernel-Bench`（考模型写 Ascend kernel）与 `Internal-RSI-Infra-Bench`（分布式并行/RL infra/集群故障诊断）。
- **基准口径必须带脚注**：Terminal Bench 4.1 = 61.1、Terminal Bench Science 0.1 = 46.5、SWE-sweep = 13.1、OSWorld V2.1 = 83.3（82 题离线子集）、THU-ResearchMath = 65.7（65 题私有集）；coding agent 分数用 Claude Code harness 跑出。
- **增益在“时间维度”而非分数维度**：输出总长与上版相当，靠并行工具调用压缩等待、缩短端到端耗时，宣称在 DeepSWE v1.1 / Terminal-Bench 4.1 的 performance–wall-clock Pareto 前沿上外推；infra 三件套同周对齐（`deepseek-harness` 12-17、`DeepInfer` 12-16、`DeepEP` 12-14）。
- **Qwen 权重侧连续两周静默、代码侧极热**：HF 零新权重（主线 `Qwen4-35B-A3B` 停在 12-08），但 `Qwen-Image-2.1` / `Qwen-Image-Layered` 两仓库 12-14 推送（属文档/示例更新）、`qwen-code` 12-17（31k star）、`open-computer-use` 12-17（375 star，MCP 版 Computer Use）。
- **Kimi 无新权重但有一处服务端正确性修复**：`Kimi-K3.1-Pro` 12-17 提交 `Merge consecutive text content parts in encoding_k3.py (#25)`——多段 prompt 的 tokenization 对齐，自建 vLLM/SGLang 栈复现旧结果需锁版本 `c51ef076`。
- **MiniMax 纯研究周**：自家论文 `2612.26994` 公开 H3 的 diffusion RL 配方（`Flow-GRPO-Fast`、`DiffusionART-Flash`，“大幅减少 timestep 即可效率获益而不损质量”）；第三方 EtherWM（`2612.26939`）拿冻结 33B MiniMax-H3 当机器人 world model 底座，PSNR 20.2 vs 17.6，WorldArena 7 项赢 5 项。
- **口径教训**：必须用 `createdAt` + release commit 标题判定“真发布”，而非 lastModified（否则会把 Kimi 的 tokenizer 修复误判为新版本）；`qwen.ai/blog` 与 `kimi.com/blog` JS 正文抓不到，本期未验证。

## 6. LLM · 国际

📄 来自 `llm_intl_2026-12-18.md`

- **一句话：“没有更大的模型，只有更便宜的前沿和更专门的 agent”**。竞争叙事从“谁更强”转向“单位任务成本”：OpenAI 用“同分 1/10 成本”（$4.40 vs $49.98）、Mistral 5 用 7B/24B 激活打“1/10 体积”；Datadog 反馈“一半 token 拿到同等结果”。
- **OpenAI GPT‑6.3 Astra**：把竞争钉在单位任务成本，同时把音频当 token 处理、视频帧联合编码，多模态从“接工具”转向“原生输入”；另一条线是安全专用模型 GPT‑6 Cyber（NGINX HTTP/2 漏洞挖掘、Firefox 146 bug）。
- **Google**：Gemini Titanium 主打网络安全专用模型，EmbeddingGemma 吃生物医学；**Mistral 5 Nano/Flash** 开放权重、单卡 Hopper 部署，若第三方复现成立则企业私有化部署门槛再下移。
- **Anthropic**：本周期不卷模型，改卷科研产出机制——Claude Conjectures + **1 亿美元下游验证预算**，开放目录 + 可核查证据链 + 实验资助，是目前最完整的 agentic science 落地样本。
- **Meta 本周确认无新增**（releases API 仍停在 v0.2.0 / 2025-04），Llama 在开放权重赛道上被 Mistral 节奏压过；Meta blog 400 不可达，非模型类研究动向未验证。
- **公开 benchmark 正在失效**：Mistral 用自家 monorepo 的 200 个 PR 建私有评测，指公开 agentic 基准“饱和且被污染”；OpenAI 也开始大量引用内部基准（Data Science internal）。
- **论文侧反直觉结论**：循环深度 ≠ 推理深度，等算力下长 CoT 更划算，循环的价值在延迟/显存/长度受限场景；VLM 在真实开放世界仍落后闭源 14–38 个百分点。

## 7. veRL / RL 训练框架

📄 来自 `verl_2026-12-18.md`

- **依赖大版本换血是本周边界条件**：vLLM 0.35.0 + Transformers 5.24.1 + VeOmni 0.1.15 一次性落地（#9229），伴随 torch 2.14 与 aarch64 wheel 兼容处理；引出的多模态占位符断裂被 #9326 当天修掉，暴露多模态路径缺端到端 CI 保护。
- **算法侧实质进展是 TRIAGE**：把“rollout 与 learner 的 mismatch”从被动指标（`rollout_corr/k3_kl`）变成损失函数里的主动项，NVFP4 训练 KL 减半、深尾 token 减少 94%，但依赖阈值标定（token-mean vs seq-mean）、尚未默认开启。
- **稳定性修复集中在权重同步 / checkpoint**：#9195 #9196 #9197 #9209 #9210 一串修复围绕 pipelined send、partial rollout 步数单调性、多维多打散 shard、grouped-export MoE；加上 #9260 的无界等待，disaggregated 权重同步仍是故障密度最高的子系统。
- **生态扩张两线并行**：#9105 把 Qwen3.5-35B-A3B 4K GSM8K GRPO 落到 TorchTitan，是继 Ascend 之后第二个“非 NVIDIA 后端 + MoE”完整 recipe；昇腾侧 #9157 拆 2/4/8 NPU runner、#9175 新增 A5/CANN 9.1.0 SGLang 镜像。
- **控制面 bug 已成主要风险面**（不报错但行为错误）：#9260 无界等待、#9246 强制 expandable_segments、#9252 配置被静默忽略、#9251 dummy 权重随机 draft head；量化一致性出现“文档 vs 实现”裂缝（#9309 / #9312 / #9313，同一外部用户两天内连续提交）。
- **新仓库 `verl-project/verl-SpeCo`**；本周合入 36 PR / 新建 21 issue；外部研究把 verl 当基线：NexTron 拿 veRL 做 GRPO 吞吐对照（领先 1.3–3.3x）、StackEvolve 在 verl 上做 agent 自动调优（整步 2.32x）。

## 8. Agentic RL

📄 来自 `agentic_rl_2026-12-18.md`

- **竞争焦点从算法转到“每 GPU-hour 有效轨迹数”**：本周 6 篇论文（QwenKeep、ST-DAG、PACE、TraceGym、TRIAL、ArtRL）+ verl/AReaL 批量修复全部指向 rollout 侧调度、复用、失败重放与难度匹配——多轮 + 工具调用使同步 rollout 的 decode 效率天然衰减，系统收益开始大于损失函数收益。
- **多模态 agent-loop 是当前最集中的正确性雷区**：verl `#9326`/`#9229`、AReaL `#2171`/`#2167` 同周修同一类问题——Qwen 系列把 image/video placeholder 注册为 special token，折叠/解码/回传环节任一 `skip_special_tokens` 或时间戳展开不一致就崩；做 VLM agent RL 应先查这条链路。
- **奖励攻击开始有可计算的前兆**：`2612.24033` “只看奖励值不够，要看梯度几何”、`2612.20932` 给 verifier–truth gap 指标、`2612.22800` 质疑某类过滤方法的宣称收益——实操含义是训练中同时监控梯度几何量与 verifier 一致性。
- **最值得读两篇**：MolmoWeb2（`2612.27067`，全开源 web agent 的完整 RL 配方，live-site RL 贡献最大增益，2B 版 8GB 显存可跑，含“RL 修好 SFT 的 repetition loop”细节）；ST-DAG（`2612.21412`，把工具状态复用做成经验证的 DAG，直接对应训练成本）。
- **框架侧**：verl 最活跃；OpenRLHF 合并 REINFORCE-K（精确不裁剪重要性权重 + reverse-KL）；AReaL 一天 8 提交（rollout 预算/信用分配/RDMA）；TRL v1.20.0 用 Triton kernel 把 Qwen4 indexed attention 在 64k 下加速 6.4×；slime 停 12-04、ROLL 停 12-09、LLaMA-Factory 停 5 月（本周无活动）；Agent-Lightning 窗口内零提交（最新 v1.0.4，12-09）。
- **两个框架侧信号**：昇腾已成为 verl/AReaL/ROLL 的常规 CI 目标（多模态 GRPO on Ascend、FSDP2 示例）；异步/off-policy 正确性被三家同周严肃处理（REINFORCE-K、stale-rollout token loss masking、截断轨迹奖励保留）。
- **环境本身成瓶颈**：RSI-Audit 直接考“agent 能否找出别人 RL 环境/判分器的错误”——LLM 造 benchmark 的速度已超人类校验速度，建议把“环境单测 + 判分器回归”纳入 CI。

---

## 本周最重要的 5-8 条

1. **DeepSeek-V4.1-Flash-1214（12-14，MIT，权重同日开源）并公开「NVIDIA + Ascend 950DT 联合训练」**：国产加速卡首次进入主力旗舰 Flash 训练路径；同时公开 `Internal-RSI-Infra-Bench` 与 `Internal-Ascend-Kernel-Bench` 两个“自造能力”基准，是本周信息量最大的一条。
2. **Megatron Core 0.21.0 发布（12-17）**，七大块变更；MFSDP v2 按 mesh 轴独立 barrier 通道、dense/expert 分片策略解耦，shared-prefix packed batch 一次打通 RL packer / 注意力 / SSM 三条路径。
3. **FlashAttention 4 beta44 把 `head_dim=512` 铺到 Blackwell 全系（SM100/103/107）**，并落地 `128+512` GQA MLA decode；用 MLA/长头维度的团队值得升。
4. **形式化验证长成体系**：VeriTile（Lean 验 Triton，176/177 通过）、KCert（Rocq 验 pass 库，LLM 成本降 30–41%）、TensorRace / SentryWard、“kernel 正确性必须被证明”从论文变工程线。
5. **DeepSpeed 0.20.3 用 TorchAO 适配器接 HiFloat8，首发目标是 Ascend 950DT**；实验性 CUDA FP8 dense 同步开放（单节点 +1.8~2.4%）。
6. **KV cache 成为三家推理引擎共同技术债**：TRT-LLM rc7 的 KV manager V2 存在 chunked prefill 超容量即 crash 的阻断级问题，vLLM 一周 5 个连环 KV Offload bugfix；同期投机解码语料泄漏已在 SGLang/vLLM 双引擎复现。
7. **Agentic RL 焦点转向 rollout 效率与奖励攻击预警**：多模态 agent-loop 的 special-token 占位符是本周最集中雷区（verl/AReaL 同周修），MolmoWeb2 公开全链路 RL 配方（2B/8GB 可跑）。
8. **GitHub 上「Skydive 替代战」72 小时成型**：freefall（3 天 2.5 万星）、opensky、DeskDive 三条语音+看屏桌面 agent；同期大厂集体圈地技能生态（Anthropic / Google / Salesforce / OpenAI / Cursor）。

---
