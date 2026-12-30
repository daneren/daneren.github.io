# AI 技术每周进展汇总 · 2026-W50

**周次：** 2026-W50（2026-12-07 ~ 2026-12-11）
**生成时间：** 2026-12-11 08:00 (Asia/Shanghai)
**数据来源：** daily_reports/*_2026-12-11.md（8/8 方向齐全）

---

## 1. Megatron / 训练框架

📄 来自 `megatron_2026-12-11.md`

- **本周无新 Release**，最新仍为 `core_v0.20.1`（2026-11-19，`f7aa73b`）；但 PR #10448 已明确指向 `core_r0.21.0`，0.21 准备工作启动。
- **MFSDP v2 是本周最大热点**：约 1/3 的 commit 与之相关，方向是砍显存与同步开销——TE fused wgrad 直写 reduce-scatter buffer（#10156）、去掉对称内存池全尺寸权重分配（#10140）、`SKIP_OUTER → REDUCE_INNER_ONLY` 重构（#10181）、专属 CI 强制类型检查（#9399）。
- **MTP / 推测解码正确性连续收口**：3 个 fix（#10241 混合步 slot 匹配、#10233 复用缓存块时遵循 draft-slot 规则）+ #9690 将 MTP commit pass 做 CUDA-graph 图捕获，另有 #9893 用单次 all-gather 交换 CP 边界规避跨节点 P2P hang（已进 Final Review）。
- **推理栈系统性补完 P/D 分离**：#9693 FlashInfer 后端接入 DSA-over-GQA 动态推理（已合并）、#9696 在 disaggregated prefill/decode 中支持稀疏注意力（Approved + 进 merge queue）、#9742 为 NVLS 集合通信与 MoE kernel 启用 PDL。
- **Bridge → MLM 回流已成流水线**：一周内 3 个 port（DiffusionGemma #10173 / K-EXAONE #10008 / Qwen4-Exp #10149），加 #10301 MLM-owned Framework final assembly、#10252 按 family 重组模型与 recipe；另有 #10327 从 MFSDP v2 参数组导出 HF 权重，打通生态闭环。
- **运维健壮性被当特性做**：#10442 推理 server 某 rank 抛异常时快速失败而非挂死、#10211 驱逐无法恢复的 paused 请求、#9893 修跨节点 P2P hang——对集群利用率的影响往往大于单个 kernel 优化。
- **社区活跃度**：Open PR 1,830 / Issue 567，`community-request` 标签明显增多，外部贡献比例上升、review 压力同步上升。

## 2. AI Infra · 推理

📄 来自 `ai_infra_inference_2026-12-11.md`

- **三家引擎同周发布（“版本撞车周”）**：vLLM **v0.35.0**（12-08，1709 commits / 571 contributors，史上最大单版）、SGLang **v1.0.0**（12-04，1835 PRs / 418 contributors）、TensorRT-LLM **v1.4.0rc6**（12-09，预发布）。
- **模型适配被 Kimi K3.1 Pro 与 DeepSeek-V4.1-Flash 主导**：vLLM 在 Blackwell + MI355X 双平台打通（specialized decode / DCP / P-D 分离）；SGLang 在 GB300 上做 PD 分离单 GPU 吞吐 **+59%**、长共享前缀首 token **+49%**；TRT-LLM 给出 NVFP4 双角色 disaggregated target。
- **P/D 分离从“可选优化”变成默认假设**：vLLM `copy-engine PP transport` 在 NVLink 默认开启、`flashinfer_nvlink_one_sided` all2all 在 Blackwell/Rubin 默认开启（Qwen3.5 397B NVFP4 **+10.5%**）；SGLang sgl-router 0.1.0 把 PD-disaggregated 路由做成一级能力。
- **KV cache 正在变成“存储分层系统”**：vLLM GDS offload + async CPU tier + Mooncake host-pool + HiSparse（GLM-5.3-Flash 并发长请求 **3.4-4.8x**）；SGLang `--enable-unified-memory` 统一内存池（experimental）；TRT-LLM TurboQuant 冷页压缩 + KV manager V2 原生 sleep/wake。
- **ROCm 侧是本期最大单点收益**：DeepSeek-V4.1-Flash TP8 `--monokernel` 在 8×MI300X 上 c=1 快 **2.16x**；`mxfp4_mla` KV cache 每 GiB token 数是 BF16 的 **3.76x**；Kimi-K3 MonoKernel decode 在 MI355X c=1 **+46.2%**。
- **升级风险（需注意）**：vLLM 镜像 Python 3.12→**3.14** + CUDA **13.2.1**，且移除 Mamba1 / lm-format-enforcer / DBRX 等；SGLang 1.0 对 0.5 容忍的非法配置直接启动失败、admin 路由需单独 `--admin-api-key`；TRT-LLM 存在 **KV cache V2 + chunked prefill 超容量崩溃 → 停止服务所有请求** 的可用性级 known issue，且已无 V1 回退路径。
- **两个基础设施信号**：Rust 前端成为共识（vLLM 新增 `/v1/decisions`、gRPC；SGLang Rust server 覆盖近全部 HTTP API）；量化开始自动化（QScientist 用 agent 4 小时搜出比 MACaQ 1.26x / NVFP4 1.23x 更优方案），手工 recipe 时代接近尾声。

## 3. AI Infra · 训练

📄 来自 `ai_infra_training_2026-12-11.md`

- **主线是 Blackwell 低精度路径工程化收尾 + 并行/checkpoint 正确性修补，无架构级新闻。** FlashAttention 4 `fa4-v4.0.0.beta43`（12-09）把 MXFP8 路径补完：原生 MXFP8 PV 加 **FP32 normalizer**（#3023）、用 ones-MMA 算 rounded-P PV normalizer（#3024）、**首次为 sm_107 单独配置 MXFP8 PV schedule**（#3032）。
- **FA4 修掉三个真会在生产触发的 bug**：#3282 在 kernel launch 前拦截 `seqlen_q/seqlen_k == 0`、#3333 修 block-sparse CuTe-DSL JIT crash、#3338 为全 -inf block 的在线 LSE 加保护（长尾 padding 的 NaN 来源）。beta43 的 8 位新贡献者中有 5 位首次提交。
- **Triton 无 release（最新 v3.9.0），但 FPSan 提交一周十余条**：MMA 模拟辅助函数、TCGen5 私有 loop accumulator 留寄存器、按 MMA fragment 重建 signed i16 dot、改用原生 byte dot 与短 K=16 整数 MMA。价值在于把低精度数值偏差检测从“长训跑挂后”前移到编译期/单 kernel 级。
- **DeepSpeed 一周全是长尾正确性**：Universal checkpoint 加载加速、AutoEP 冻结专家恢复时保留 rank-local 状态、Ulysses 不均匀序列并行 all-to-all rank 查找修复、replicated K/V all-reduce 从“每 micro-step”改为“每 accumulation window 一次”；AutoEP + AutoTP folding 在 ZeRO-3 下的 Universal Checkpointing 也已落地。
- **NCCL 本周真的零活动**：master 与 release feed 双源核对均停在 11-24（v2.32.7-1），判断为 2.33 封闭开发期，不是采集失败。
- **论文侧最贴近生产的是 Twinkle**（Training-as-a-Service）：把训练操作而非训练循环作为执行单元，32 张昇腾 NPU 上三租户共享 284B 模型，**设备内存降 65.9%、吞吐仅降 4.9%**，同时支持 NVIDIA GPU 与 Ascend 双后端；另有 `Reducing Memory Traffic in FP4 LLM Training`（把 FP4 显存瓶颈定位到数值边界与 kernel 边界）与 `WattDelta`（功耗墙下 kernel 微基准三条假设全部失效）。
- **一个新子领域浮现：“给 agent 用的训练基础设施”**：本期同时出现 SKS（kernel 搜索预算分配）、WeaveProfiler、OAK-Forge（agent 判定错误度量与缓解）、TensorLean（kernel 形式化验证）四篇，共同前提是“agent 已在改 GPU kernel”，需要配套度量/验证/可观测性。

## 4. GitHub Trending

📄 来自 `github_trending_2026-12-11.md`（数据源 3/4 成功；`web_search` 连续第三周故障，单库 API 核对因 403 配额耗尽未做）

- **本周主线是“把大模型塞进你自己的机器”**：TOP10 中 4 个是本地推理引擎——`Niko1221/Strata`（59,757★，本周 +8,593，Win/Linux/Mac 全平台）、`magnitudedev/magnitude`（16,365★，+4,609，Rust，把模型摊到 GPU/内存/SSD）、`jesdga95/basalt`（5,645★，+2,308，面向 Blackwell）、`omlx`；加上 `unslothai/unsloth`（+2,189）共 5 个，各家在切不同硬件细分。
- **榜首 `stablyai/orca`**：172,585★，本周 **+17,969**，用一份订阅（Claude Code / Grok / Codex）跑一整个 bot 舰队——直接用订阅额度而非 API 计费。
- **Agent 从“单兵”走向“农场”与“分工”**：`andrewyng/openworker`（22,888★，+2,660，吴恩达系数字员工）、`BitterSecurity/Decepticon`（10,613★，+2,642，自主红队渗透）、`context-mode`（上下文专门管一层）、`Infisical/infisical`（33,644★，+2,562，Agent 凭证管理，说明“给 agent 发钥匙”已成刚需）。
- **Agent Skills 已完全基础设施化**：月度榜 18 条中 11 条是 skills 相关，官方全部下场——`anthropics/skills`（206,741★，月 +16,651）、`cursor/plugins`（+1,758）、figma、Salesforce、Obsidian。竞争点从“协议”变成“库里有多少工具”（ffmpeg-skill 41 个工具、Claude-BugHunter 85 个技能）。
- **本周新库亮点**：`tiann/iDroid`（4,681★，12-09，KernelSU 作者新作，iOS 上跑 Android VM）、`MiniMax-AI/MFlashKV`（2,854★，KV cache 方向）、`QwenLM/Qwen-SVG`（1,325★，12-08）、`facebookresearch/universal-brain`（1,089★，跨模态脑信号基础模型）；另有 `sai2fast/zword`（2,142★，Rust，AI 反编译引擎）。
- **⚠️ 数据可信度提醒**：`larpcity/larp` 6 天 1.5 万星、月榜 `BaaRai/ARTEX` 总星≈月增，均标为「口径存疑」；本周新库出现成批模板化刷星账号（随机字符串账号名 + 原样 HTML banner 描述），星数 600–1,400 未进榜。绝对数字请留 5–10% 容差。

## 5. LLM · 国内

📄 来自 `llm_cn_2026-12-11.md`

- **Qwen4-35B-A3B 是本周唯一真正发开源的权重**（created 12-03，lastModified 12-08）：**35B total / 3B activated** + 20B n-gram embedding + 2B MTP，40 层布局为 10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))，256 experts（8 routed + 1 shared），**原生 1,048,576 token 上下文**，Apache-2.0；HF 7,954 likes / 214,555 downloads，FP8 版 156,790 downloads。
- **Qwen 12-07 单独更新 MTP 模块而不动主权重**（README 明写“生成速度提升、输出质量不受影响”）——多 token 预测已从“训练技巧”变成可独立迭代的推理组件；闭源旗舰 Qwen4-Max 已上线（“新同事，已就位”），形成“旗舰闭源 + 同代架构开源”双轨。
- **MiniMax M4 是本周技术含量最高的发布**：**2.74T total / 66B active**、100 万 token 上下文、原生多模态；68 层全部改为自研稀疏注意力 **MSA2**（KV-sharing MQA + 细粒度 block-sparse + 压缩多头索引 + 两层 lookahead 预测），单 token KV cache 降 **4×**、prefill/decode 吞吐提升 **4.48× / 8×**；配套 **MFlashKV** 把 KV 卸到 SSD（即本周 GitHub 新库 `MiniMax-AI/MFlashKV` 2,854★）。
- **国产芯片首次被当作旗舰吞吐论据而非合规姿态**：M4 点名华为 950DT 与平头哥真武 M890 SuperNode，给出“100 TPS 下 950DT 上 M4 是 GB300 上 Kimi K3.1 的 **3×**，而 950DT HBM 只有 GB300 的 **50%**、算力只有 **13%**”——把“架构换算力”从口号变成可核对口径。定价 $0.80/$3.10（旗舰档最低），但 **M4 无开放权重**，社区蒸馏已抢先上线。
- **DeepSeek 与 Kimi 本周双侧静默**：DeepSeek 最新仍是 10-17 的 V4.1-Flash-1017（API 日志停在 11-13），Kimi 最新仍是 10-24 的 K3.1 Pro（已七周无新模型）。但两者是本周 ArXiv 的核心实验床；Kimi 的 KDA 走出 GPU——Intel AMX CPU 上 Kimi Linear 48B-A3B / 64 核 Xeon 拿到 prefill **2.66–3.21×**、decode 1.17–1.59×。
- **竞争焦点从“参数规模”转向“每 token 的 HBM 字节数”**：Qwen4 用线性+稀疏注意力+n-gram embedding 把 1M 上下文做成默认；MiniMax 用 MSA2 + SSD 卸载把 HBM 需求压到国产芯片可跑。国内四家中已有两家（Qwen 的 Max、MiniMax 的 M4）把最强模型留在 API 后面。
- **成本计量本身成了研究课题**：同一模型同一任务的成本结论会随 cache 记账方式翻转符号——评估国内模型性价比时，厂商公布的单价几乎不可直接比较。

## 6. LLM · 国际

📄 来自 `llm_intl_2026-12-11.md`（数据源 5/6，Meta blog 抓取失败、releases API 已核验）

- **本周主线不是新模型，而是三层基础设施补课**：agent 编排层、内容真实性层、能耗与安全透明度层。OpenAI / Anthropic 本周均无新模型，Anthropic 已进入 Fable/Mythos 5.2 发布后第 5 周的能力补齐期。
- **Google 动作最多，放出了最明确的战略信号**：**12-09 Gemini 4 订阅额度直接开放给 Amp、Vercel fx、Hermes Agent、omp、OpenClaw、OpenCode、Pi 等 7 个第三方 agent 框架**——从“抢用户”转向“抢 agent 默认后端”；12-03 Gemini API 支持对话中途换指令/工具且**保留 prompt cache**。
- **内容真实性三线合流**：12-10 Google SynthID Detector 新增 **C2PA Content Credentials** 校验并上线 **Verify AI API**（像素水印 + 元数据溯源首次合并）；Mistral 12-02 发 **Keyrings + TextOrca** 无失真水印，且**在投机解码下仍可服务**——这是文本水印落地最大的工程障碍被清掉。
- **Anthropic 公开了预训练 loss 曲线**（12-04，Kaplan 亲自执笔）：价值不在结论而在数据；同时点明 loss 与下游能力（尤其 agentic / 长程）相关性在变差，等于给“用 loss 做监管闸门”泼冷水。
- **OpenAI 走垂直科学 + 安全治理**：12-10 与 Ligo 发 **CryoAnalysisBench**（100 个 cryo-EM 任务），**GPT-6.2 Astra 在部分分子结构上达专家水平**；12-09 首次量化披露单次查询能耗/水耗；12-08 用 Codex 协调漏洞响应；12-05 **与 Anthropic 联合声明**未发布模型发现在用密码学弱点，呼吁加速 NIST PQC。
- **Mistral 技术密度最高**：12-03 **Crash Dynamics** 开启物理基础模型族（Forged）；11-30 **Clipstral（Mistral Multimodal Embed）1.2B 开源权重**；12-02 GLM-5.4 上线 Mistral Cloud（day-zero，1M 上下文）——平台定位转向欧洲主权推理平台/第三方模型托管。
- **两个趋势判断**：① 长 CoT 边际收益在衰减且**不随模型变大而改善**，编排（多 agent 分工 + 显式探索调度）才是下一个差异化来源；② 小模型性价比被系统性重估（Alfa 1 单卡消费级 GPU + 80B token 训出可用双语模型、能跑树莓派；Timestral 209M 在 CPU 上打赢更大模型）。
- ⚠️ **Meta/Llama 部分缺数**：releases API 确认最新仍是 v0.2.0（2025-04-05），已停滞约 20 个月；但 blog 抓取失败（重试 1 次仍失败），非代码类公告可能遗漏。

## 7. verl / RL 框架

📄 来自 `verl_2026-12-11.md`

- **无新 Release**，最新仍为 **v0.10.0**（12-03），本周以 `release/v0.10.0` 的文档与 Ascend 修复回移为主（#9117、#9119、#9135），属“补丁 + 回移”窗口而非新特性窗口。
- **Ascend 是本周期投入最密集的方向**：25 条合入 PR 中至少 12 条带 Ascend/硬件标签——CI 拆到 2-NPU / 16-NPU runner（#9156、#9003）、Mooncake 在昇腾大页上注册 buffer（#9122）、compressed-tensors MXFP8（#9109）、TileLang FP4/FP8 QAT NPU 后端（#9110）、**SGLang v1.0.0 同步到 A2/A3**（#9134）、Triton CE UB overflow（#9146）。意味着“CI 可测 + 低精度可跑 + 推理栈可升级”三件事同时收口。
- **本周最重要结构性变更：rollout 控制面重构 #8855**——把 standalone / hybrid 两套 manager actor 合并为**每训练作业一个 `LLMServerManager` actor + 统一 LB**，trainer 不再持有副本拷贝、权重同步改走 `RolloutPoolHandle`，并移除 node pin。这是为 #8380「rollout 重启容错」铺路；但 `get_replicas` 已从 actor 移除，属**潜在破坏性改动**。
- **Score Centering 从算法走向 recipe 闭环**：#8983（bypass PPO-clip loss，BREAKING）、#8644（Qwen3-30B-A3B 32K recipe + 数据指南）、#8899（SGLang rollout 支持）、#9166（补 Step 0 基线：`FP8_BLOCK W8A8` Mean@32 9.27% / Pass@32 37.78% / Maj@32 18.33%，`MXFP4A16 W4A16` 7.81% / 37.78% / 12.59%）。
- **⚠️ 升级风险集中在 v0.10.0 新默认值**：`use_fused_kernels` / `use_remove_padding` / `use_dynamic_bsz` 全默认开启后，数值一致性问题集中暴露（#9086 bf16 温度舍入、#9165 BF16 fused-head backward residual、#9002 frozen LM-head 梯度），升级时须盯 `rollout_logprobs_mismatch_*` 指标。
- **外部论文已把 verl 当事实基准**：一周内 4 篇新论文中 3 篇以 verl 为对照或依赖（Pacemaker 1.30–1.84x、CTRL 1.11–2.24x、Streaming OPD 直接跑在 VERL 上）——性能叙事正从“比 FSDP+TRL 快”转为“被更细粒度的编排层超越”。
- **一条零成本落地线索**：论文 2612.06664 指出 verl Ray controller 按主机 IP 字符串排序给 worker 编号，128-die 双机箱场景改为机箱连续排序可让**稳态步时降 12.3%**，纯放置策略调整、建议先做 A/B。另有开放 PR **#9174**（AutoModel RL + LoRA + DeepSeek V4/V4.1 refit，111 条讨论）为本周讨论最热。

## 8. Agentic RL

📄 来自 `agentic_rl_2026-12-11.md`

- **本周主题是“纠偏”而非“突破”**。最有价值的结论来自 `arXiv:2612.11854`（12-07）：固定同一 anchor / reward / 预算对比 **7 种 RLVR 目标**，**没有任何一种能超过 SFT 初始化**——因为单轮 rollout 里根本不会出现多轮病理，reward 天生看不见真正的失败模式。修法不是换 loss，而是**把工具循环放进 rollout**：2B 模型 **4.3% → 58.7%**（3 seeds），grounded finals 3.7% → 56.0%，且 52 个 checkpoint 中 48 个在前 25 步就拿到。
- **GRPO 的两个隐含目标被算清楚了**：`2612.09851` 用 Almgren-Chriss 执行模型证明组内标准化等价于“每笔订单一票”，与按美元加权的业务目标偏差 **12.7%**（95% CI 4.6–19.6%），且损失全部落在最紧急的 3 笔订单上——**跨整个 book 归一化即可消除**；`2612.14065` 则证明 DAPO dynamic refill 保持原估计器的相对 prompt 权重不变，并提出 **stopped-sum**（rollout 预算成为可解释的目标调节旋钮）。
- **环境与 reward 设计成为主战场**：百度 **OfficeRL**（首个 Office 编辑开放 RL 环境，**675 条可执行规则**编码 OOXML 副作用，DPPO-TV 训 Qwen3.5-9B → 四项 benchmark 全部超 base 且超 Qwen3.5-35B-A3B，PPT-Eval **+20.0pp**、SpreadsheetBench Verified **+18.8pp**，全资产开源）；OPHD（单次 GRPO 内拿 dense token 信号，MOPHD 平均 **+3.2 分/9%** 而训练时间仅 1.15x GRPO）；EGPO（action 级参考匹配乘性重加权，AppWorld **+2.53~6.60pp**）。
- **Agent-Lightning v1.0.4（12-09，距上版 5 周）是纯 bugfix 版但含一条安全修复**：**#725 K8s Job 模板 Jinja 沙箱缺失**——模板渲染可触达 Python 属性，构成从任务配置到集群代码执行的路径，**任何允许外部方提供 job template 的部署都该立即升级**；#682 修“被 mask 的 tool observation 之后截断 → reward 丢弃”（长程训练的系统性偏差）；#676 起**拒绝非 null 的 `val_batch_size`**，升级后需改配置。
- **Agent-Lightning 的瓶颈在 review 而非贡献**：**80 个 open PR、周新增 5 个、合入 3 个**，积压集中在 verl 集成层，而 verl 本周还有两条 BREAKING 重构——意味着这些集成 PR 会持续被上游打散，自建部署建议**锁定 verl 版本**。
- **框架第一梯队收窄（以周活跃度看）**：verl 40 commits、TRL 30、AREAL 20 在推进；SLIME 单日 6 条后静默；ROLL 1 条、LLaMA-Factory 1 条（仅文档）；**OpenRLHF 与 DeepSpeedExamples 零提交**。选型应把“周活跃度”作为硬指标。
- **“训练-推理数值一致”成为四框架共同战场**：TRL 支持 vLLM 0.35 全量 weight sync（Qwen4-35B-A3B 上 **22.6s → 1.75s**）；verl 把 score centering 扩到 bypass PPO-clip 并删掉 BSHD 分支（BREAKING）；AREAL 补 masked logp 差异报告；agent-lightning 修 integer logprobs。
- **业界两个系统性答案**：MiniMax **Forge V2.0**（12-04，3T 参数 / 1M 上下文 / **10,000 加速器**，把 RL rollout 当封闭可控系统做前馈调度——Global Session Table + 5 秒粒度工具时长预测 + P/D 5–10 秒热切换，有效 rollout 吞吐 **+51%**）；HF **Harness Adapters**（12-07，用**一次 LoRA 训练**把 harness 适配固化进权重，Terminal-Bench 2.1 上 **70.8% vs 56.2%**，25 分钟达 base 一小时水平）。

---

## 本周最重要的 5-8 条

1. **MiniMax M4 是本周技术含量最高的发布，也是国产芯片第一次被当作吞吐论据。** 2.74T/66B 激活、100 万上下文，68 层全改自研稀疏注意力 MSA2（单 token KV 降 4×、prefill/decode +4.48×/8×），配 MFlashKV 把 KV 卸到 SSD；给出「100 TPS 下华为 950DT 上 M4 = GB300 上 Kimi K3.1 的 3×，而 HBM 只有 50%、算力只有 13%」——把「架构换算力」做成可核对口径。代价是没有开放权重，社区蒸馏已抢先上线。

2. **三大推理引擎同周发版，但只有两家能上生产。** vLLM v0.35.0（1709 commits / 571 contributors，史上最大单版）、SGLang v1.0.0（1835 PR / 418 contributors）可用；TensorRT-LLM v1.4.0rc6 存在「KV cache V2 + chunked prefill 超容量 → 崩溃并停止服务所有请求」的可用性级 known issue，且已无 V1 回退路径，**建议等 rc7/GA**。vLLM 升级需先过 Python 3.12→3.14 + CUDA 13.2.1 与移除项（Mamba1 / lm-format-enforcer / DBRX）两道门。

3. **P/D 分离从「可选优化」变成默认架构假设，KV cache 同时变成一套分层存储系统。** vLLM 的 copy-engine PP transport 与 flashinfer_nvlink_one_sided all2all 已在 Blackwell/Rubin 默认开启，SGLang sgl-router 0.1.0 把 PD 路由做成一级能力；KV 侧三家同周都在做 GDS offload / CPU tier / host pool 导入 / 跨引擎池共享 / TurboQuant 冷页压缩。**运维复杂度随之上升，这块最可能先出配置事故。**

4. **Qwen4-35B-A3B 是本周唯一真正发的开放权重（Apache-2.0，3B 激活 / 原生 1M 上下文），并在 12-07 单独更新 MTP 而不动主权重。** 同期 MiniMax M4 完全闭源、Qwen4-Max 闭源旗舰就位——国内四家里已有两家把最强模型留在 API 后面，开源线改为「同代架构降规格发布」。

5. **Google 把 Gemini 4 的订阅额度开放给 7 个第三方 agent 框架（Amp / Vercel fx / Hermes / omp / OpenClaw / OpenCode / Pi）——从抢用户转向抢 agent 的默认后端。** 同周 SynthID 合并 C2PA 并上线 Verify AI API，Mistral 的 TextOrca 解决了「水印与投机解码不兼容」这个落地最大障碍。**内容溯源正在从加分项变成采购准入项。**

6. **Agentic RL 本周的价值在「纠偏」：三个结论直接可用来省一次实验。** ①`2612.11854` 受控实验证明 7 种 RLVR 目标在单轮 rollout 下全都赢不了 SFT，因为多轮病理在单轮里不可见——修法是把工具循环放进 rollout，2B 模型 **4.3%→58.7%**；②GRPO 组内归一化等价于「每笔订单一票」，与按价值加权的业务目标偏差 **12.7%**，跨 book 归一化即可消除；③「基础设施假象」可让分数虚高 **10–14 分**，任何 agent RL 涨点结论应先做 trace 取证。

7. **verl 的重心在 Ascend 与 rollout 控制面，不在新特性。** 25 条合入 PR 中至少 12 条带 Ascend 标签（CI 拆 2/16-NPU、Mooncake 大页注册、MXFP8、TileLang FP4/FP8 QAT、SGLang v1.0.0 同步）；#8855 把两套 manager actor 合并为每作业一个 actor + 统一 LB，为重启容错铺路但移除了 `get_replicas`（破坏性）。**v0.10.0 用户须盯 `rollout_logprobs_mismatch_*`：新默认值（fused kernels / remove padding / dynamic bsz 全开）正集中暴露数值不一致（#9086 / #9165 / #9002）。**

8. **两个结构性信号：本地推理成了 GitHub 的主线，训练/评测侧则浮出「给 agent 用的基础设施」新子领域。** 周榜 TOP10 里 5 个是本地推理引擎（Strata +8,593★、magnitude +4,609★、basalt +2,308★ 等），榜首 orca 用一份订阅跑 bot 舰队（+17,969★）；同时 SKS / WeaveProfiler / OAK-Forge / TensorLean 四篇同周出现，共同前提是「agent 已经在改 GPU kernel」，需要配套度量、验证与可观测性——**这个子领域半年前几乎不存在**。

---

## 数据完整性

| 方向 | 状态 |
|---|---|
| megatron | ✅ 4/4 源（GitHub API 限流，改网页抓取 + ArXiv API 绕过）|
| ai_infra_inference | ✅ 4/4 源 |
| ai_infra_training | ✅（Triton / NCCL / DeepSpeed / FA 均核对；NCCL 零活动为双源确认真实）|
| github_trending | ⚠️ 3/4（web_search provider 连续第三周故障；单库 API 核对 403 配额耗尽）|
| llm_cn | ⚠️ GitHub REST 403，改 HF 元数据 + 官方 blog + ArXiv 交叉验证 |
| llm_intl | ⚠️ 5/6（Meta blog 抓取失败，releases API 已核验；Microsoft Research Blog 失败）|
| verl | ✅ 全源成功（commits atom feed 仅暴露最近 20 条）|
| agentic_rl | ✅（Microsoft Research Blog 失败已跳过）|

**结论：8/8 方向均有当日产出，周报可用于技术判断。** 全部缺口为官方站反爬 / provider 故障 / API 配额，非采集链路故障。
