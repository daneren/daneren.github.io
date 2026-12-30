# AI 技术每月进展汇总 — 2026 年 11 月

**周期**：2026-11-01 ~ 2026-11-30
**生成时间**：2026-12-01 07:50 (Asia/Shanghai)
**数据来源**：daily_reports/weekly_2026-W45 ~ W48（2026-11 各周周报）

---

## 1. Megatron / 训练框架

**一句话：本月从「0.20 路线声明」走到「GTP 落地」，并行抽象层被重写，MFSDP v2 与 MTP 成为两条工程主线。**

- **0.20.0（10/29）→ 0.20.1（11/19）两个版本一个路线**：0.20.0 一次性声明完整支持 DeepSeek V4、mHC、GDP、Wide Residual、MTP-only 训练 + FSDP v2（含 hybrid ZeRO）+ GTP；0.20.1 以 MoE 后端与 15 条 backport 收尾，新增 **Mixture-of-Kittens（MoK）第三套 MoE 后端 #8210**（与 GroupedGEMM / triton 并列）。
- **GTP 论文+代码同期落地，是本月最大结构性事件**：arXiv 2611.32057（11/24）把 DP/TP/SP/CP/FSDP 统一为「按 GEMM 做 all-gather」，**2T MoE 在 12,288 张 GB300 上跑到 13.0 EFLOP/s、98% 弱扩展效率**，512 卡可跑 1M token；同周 #9622 / #9408 / #9737 三条工程提交跟上，**定位是 Megatron-FSDP 的定向继任者**。
- **MFSDP v2 是本月提交量最大的子系统**：独立专家 optimizer #7341、DP-Outer 梯度归约与反向重叠 #9652、重计算预取按记录顺序 #9549、Newton-Schulz 与通信跨 FSDP group 重叠 #9681、Muon 支持 HSDP/HFSDP #9005，并配套 #9817 Muon/LayerWiseDistributedOptimizer **用户指南**（「准备对外推荐」信号）；但 #9573 把 hybrid placements 测试 quarantine，生产仍应暂缓。
- **MTP / 投机解码从「功能」变成「正确性 + 性能双线」**：#8936 阻止 draft-KV 前缀复用跨轮次级联（正确性）、#9489 把 MTP 层纳入 Hybrid block 单 TE graph 捕获、#9688 用单 Triton kernel 写 draft-step attention metadata；论文侧 2611.34092（HSM/HSGD）给零推理开销训练法，**平均接受长度最高 +52.2%、EAGLE-3 场景训练峰值显存低 48%**。
- **batch invariance 升格为系统级不变量**：#8602（sigmoid 路由 Triton top-k）、#8645（squared ReLU + MXFP8 融合）、#7798（MXFP8/NVFP4 train-gen parity）三条并行，**#8923 直接把 DeepGEMM 移出 batch-invariant 模式**；驱动力统一是「RL 的 rollout 与 learner 必须数值对齐」。
- **checkpoint 一致性成最大痛点**：队列里 #9488（torch DCP safe metadata load，已 Approved）、#9816/#9803（混合优化器拓扑加载前校验）、#9819、#9434 五条独立工作都指向「改并行度 / 换优化器 / 重启续训能否正确恢复」，另 #9426 支持 adapter-only ckpt（LoRA 省空间）。
- **配置系统「去全局化」是本月影响下游 fork 最大的破坏性重构**：#8234 / #8205 / #8851 / #8558 / #8401 / #9031 把巨型 config 拆为 Model / DDP-FSDP / FaultTolerance / Checkpoint / Tokenizer 独立容器；同期 MoE 接口做减法，#9071 废弃 non-grouped GEMM，自定义 MoE 实现需排期迁移。
- **「32 位不够」与「静默数值错」是贯穿月内的技术债**：int64 pool offset 拓宽 #9087、DSv4 反向确定性 #7708、index-share 隔离 #6793；月初 4 条多 stream 内存生命周期 bug（#8666/#8823/#8850/#8637）同一根因——对象在一个 stream 释放、另一个仍在读。
- **生态位信号**：Bridge 转换脚本（Llama / GPT-OSS / DeepSeek-V3 / Nemotron / Qwen）全部并入主仓 #9608/#9517/#9428；PR 队列出现 `[kimi-k3]` 标签与 DeepSeek-V4 Pro + Muon 支持；学术面清华 SS-HSDP 以 **21.7% MFU** 优势点名超越 Megatron-FSDP。

## 2. AI Infra — 推理

**一句话：本月三家引擎各发一个大版本，但真正的共同瓶颈是「KV cache 状态机」——四个特性叠加后的组合无人系统验证。**

- **vLLM 两个大版本，升级风险月内最高**：v0.33.0（927 commits / 389 人）硬性弃用 CUDA 12.9、全面转 PyTorch 2.14 + CUDA 13.0；v0.34.0（11/16，**1061 commits / 412 contributors**）把实验特性转默认并删旧路径——extensible KV cache 默认开、**Model Runner V1 彻底移除**（`VLLM_USE_V2_MODEL_RUNNER=0` 启动即失败）、block size 16→64、ROCm 7.2 下线、QuTLASS/`fp_quant` 不可加载、Marlin W4A8 移除。收益：Blackwell decode 最高 **1.95x**，但部分模型 concurrency 128 时 TPOT +6~18%。**建议等 v0.35，或专门回归「Mamba/混合模型 + prefix cache + PD 分离」三件套。**
- **SGLang v0.5.23 走 opt-in 激进优化，并跨出 NVIDIA**：low-latency megakernel 把整个 decode step 编成单个 persistent kernel，单用户 decode **GB300 +44% / MI350X +75%**，MoE 首 token 提前 30–58%；Paged Experts 让超显存 MoE 比 CPU offload 快 **30×**；通过 SGLang-TorchTPU 支持 **Google TPU7x**（首个非 GPU 官方后端）。
- **TRT-LLM 1.4.0 连发 rc0~rc4（rc3/rc4 在月中），v1.3.0 是本月唯一建议立即评估的正式发布**：Rubin 目标成批落地、KV Cache Manager V2 转默认、四类 drafter、Anthropic Messages API；量化路径最全（MXFP8 / W4A16 NVFP4 / 可调 NVFP4）。**但 rc 系不宜上生产**：DeepSeek-R1 FP4 在 B300+CUDA graphs 可能输出错误、Kimi K3 DSpark+MegaMoE 在 GB300 warmup hang、V4-Pro OOM、TP+RPC 初始化 hang。
- **KV cache 状态一致性是三家共同瓶颈（本月最重要的运维结论）**：vLLM（Mamba checkpoint 切断、state 回滚错误）、SGLang（PP 下 sparse state 配对）、TRT-LLM（NIXL agent 恢复）同步在修同一类问题——**prefix cache × PD 分离 × 混合架构 × 分层 KV 四特性叠加后的状态机，没有任何一方做系统级验证**，是当前推理引擎最脆弱处。
- **KV cache 架构收敛到同一抽象，只剩调度策略之争**：vLLM（KV offload + partial-tail 状态机、实测显存定容）、SGLang（HiCache 文件型 L3、opt-in persistent kernel）、TRT-LLM（host-backed pool + 分级 sizing + sparse KV offload）三家都走向「GPU 显存 → host → 文件/远端」三级 + 统一 manager，差异只剩调度与传输后端（Mooncake/NIXL/EFA）。**后果：跨引擎迁移运维成本持续上升，「默认值」变成需要版本化管理的配置。**
- **PD 分离被认真质疑，结论是「否定静态分离」而非否定分离**：Evolving Infra 证明动态解耦计算分配与 KV 管理比固定 PD 切分优 **4.1x/14x**（对 Dynamo）；SiliconForge 直接得出「AFD（attention/FFN 分离）目前没有稳健收益」。下一代 serving 的重点不是切得更细，而是**切得更灵活**；网络（大象流路由 ARK、二值路由 DolphinRouting、OCS 光电路、KV 容量调度 cμ）已取代算力成为主约束。
- **投机解码重心从「造更好 drafter」转向「分布对齐 + 训练目标」**：AsymSpec、Draft Calibration（**仅 temperature scaling 即得约 10% 接受长度收益、零成本**）、REAL Loss（揭示 block-level 目标可能让梯度方向反转）；工程侧 vLLM 落地 XPress/FLy/quantized draft head 与 draft KV cache dtype 对齐，TRT-LLM 按接受率自动降级投机。
- **量化进入「格式战争」，且不能 dequant 回 FP16**：MXFP4 论文指出 rotation 对 MXFP4 有用、对 NVFP4 用处不大——**同一套 PTQ recipe 在 MX 与 NVFP4 间不可照搬**；vLLM LUT-B + MXFP8、Jet-QSparse NVFP4 + FP4 QK、MXCode VQ↔MX 桥接、TRT-LLM NVFP4 KV exemption 四条路线同指原生低精度。
- **agent 负载成为独立服务问题**：PARK 的 per-byte-epoch 复用价值指标比传统 LRU **吞吐高 36.7%**；MoE 均衡按阶段分裂（RankCast：prefill 看 token 数、decode 看 active expert 数，统一策略已到顶）；安全面下沉到 KV cache 层（BlockJack paged KV 地址翻译攻击，三大引擎均无显式威胁模型文档）。
- **可量化新信号**：Cap-and-Track 用拒绝信号做容量跟踪，同流量**省 43% H100**；ForeSight 让 vLLM 端到端预测 MAPE **2.0%**（可直接用于容量规划）；SpecSearch 指出投机解码在高并发短输出会跌到 **0.76x**、低并发长输出 **3.50x**。

## 3. AI Infra — 训练

**一句话：本月是 Blackwell 的「深水区」月——FA4 从功能补齐走到可发布，Triton 把内存序从人工负担变成编译期问题，NCCL 把 collective 变成可编程。**

- **FlashAttention fa4 走完 beta36 → beta41 的整月**：主题从功能补齐转为寄存器/SMEM/调度器细粒度调优 + typed configs（按 H100/B200/GB300/SM120 下发不同调度）；beta41（11-25）SM100 因果注意力原生 **MXFP8 PV 矩阵乘** + BF16 精度带兜底 #3022，hd256 backward 统一化已到 6/7。**已接近可发布，建议准备 FA4 vs FA3 实机对比（重点 hd256 + varlen）。**
- **Blackwell 全家桶（SM100/SM120/GB200/Vera Rubin）是共同压力点**：一个月内连修 #3135（varlen 反向 padded Q/dO 清零，NaN 污染梯度，已入 CI DEFAULT_TEST_TARGETS）、#2814（packed varlen GQA/MQA 反向 dK/dV 偏移）、#2752（learnable_sink 支持）、#3022/#3065（MXFP8 PV、sdO staging 分配）。**集群含 B200/GB200 或计划上 Vera Rubin 的，这些 patch 都应跟进。**
- **「32 位不够」是整月最统一的跨项目主题**：1M 上下文 + 万亿参数 + 连续 batching 已把 int32 边界全部撞到——FA4 四组 PR（#3169/#3152/#3101/#3173）把偏移/尺寸/累加器提到 64 位或加 clamp、paged KV 的 2^31 key 数加拒绝；FA2 `v2.8.3.post2` 同修复回灌（生产在 FA2 上的建议跟进）；Triton #12848 归纳变量推导 ring 索引。
- **NCCL 两连发，且把 collective 变成可编程**：v2.32.6-1 的 **Flow device API + GENK** 是架构级而非性能级——能像写 Triton kernel 一样在设备端写通信，直接机会是 MoE dispatch/combine 与计算深度融合、自定义并行不再需 fork NCCL；**但 API 仍 unstable、GENK 默认编译剔除，短期不可上生产，应进 Q1 路线评估。** v2.32.7-1（11-24）已在为 Vera Rubin 调优（AllGather/ReduceScatter 峰值、merged NIC 修复），并新增 `NCCL_SYM_GINBUFF_MAX_SIZE` 控 staging buffer 显存。
- **Triton 整月最强技术信号：内存序从人工负担变成编译期优化问题**：barrier/membar 自动求解四连击（graph solver #12840、cut solver #12827、等 cost 偏好更少 rendezvous #12829、分支频率加权 #12823）+ ConSan 修漏报（#12847/#12843），共 94 个新 PR。**这是「编译器自动保证正确性 + 自动最小化代价」替代手写 CUDA 的关键一跳**；但主干两次 revert（#12717 ptxas 寄存器分配、#12720 warp-specialized dispatch），生产应锁 3.9.0，另 #12721 `[BC-Breaking]` 收紧 TMA copy buffer shape verifier——**自研 TMA kernel 升级前必跑**。
- **DeepSpeed v0.20.0（11/12）→ v0.20.1（11/24），方向明确是省「参数副本」**：三条并行 master weight 实验（bf16 master + 16-bit 余量、bf16 Adam moments + fp32 master、ZeRO-3 权重分区复用为 master）、AutoEP 按 microbatch 分阶段专家梯度；0.20.1 加 Fused CPU Adam step #8841、**TP=2 推理 one-shot P2P custom all-reduce #8997**、Ulysses 不均匀分片拒绝 #9059，另 #9065 新增 Ascend Triton 变体 + per-kernel probe。
- **确定性训练从「能用但不敢开」转正**：FA #3157/#3149 两刀砍在 backward 确定性路径、DeepSpeed #8917 opt-in deterministic execution policy——**与 RL 后训练（严格 on-policy 复现）兴起高度相关，有 RL 需求的团队这条线优先级应高于纯性能优化**。
- **「静默正确性」在训练栈已到该独立立项的密度**：DeepSpeed #9071（checkpoint `latest` 竞态致重启全失败）、#9064（accumulation 窗口 all-reduce 重复）、#9068（极端 logits 数值）、#8985（DeepNVMe misaligned buffer 静默 I/O 失败）；NCCL #2631（Inspector dump 写失败要报错）；Plumbline 报 **61 个问题中 32 个静默**，另一篇报 **60% 故障源自编译器/构建/环境**。**建议：① ptxas 与编译器版本锁进 CI 矩阵；② checkpoint 写入加「全 rank 完成」屏障；③ 引入 loss/梯度不变量检查，而非只看 loss 曲线。**
- **硬件后端从「能跑」走向「能调」**：FA4 新增 SM100/SM110 MXFP8/FP8 路径、Triton 密集 AMD 后端 PR（#12714–#12719）、DeepSpeed Ascend Triton 变体；但仍留两个空白——**SM120（消费级 Blackwell）软件支持是短板**（FA #2814 作者明写本机无 SM80/SM120 硬件、端到端未验证）、SentryWard 式 warp-specialized kernel 形式化验证尚未接进 CI。
- **两篇必读**：Olmo-core MoE 训练栈（NVSHMEM rowwise EP + 无同步 EP + MXFP8，**1.2T 参数 / 512 GPU / 858 TFLOP/s per GPU**）；SASS control-code（发现 nvcc 从不生成的调度提示字段，kernel 最高 **+31.9%**、端到端推理 +3.6%）；另**AI 写 kernel 已成常态**（FA #3205 的 Co-Authored-By 含 Claude Code 与 Perplexity）。

## 4. GitHub Trending

**一句话：Agent Skills 连续 4 周霸榜并完成制度化——周榜 TOP10 有 6–7 个是能力包，月榜前十官方厂商各占一席，标准已不由社区定义。**

- **量级**：周榜 16 席中 7 席是 skills 仓库（W45）、TOP10 十个里 7 个（W47）、月榜前十有 9 个是「给 agent 的能力包」（W47）；`anthropics/skills` 月增 **+17,272⭐** 为事实标准所在地。分发单位从 npm package 变成「技能目录 + 机器可读契约」。
- **质变是「垂直化」**：从通用「写代码」类技能转向领域专用包——交易（`claude-trading-skills` +1,422⭐）、视频剪辑（`kajisho5/ffmpeg-skill` +3,048⭐，**42 个 FFmpeg 工具 + 机器可读契约 + MCP server**）、SEO、安全审计（OpenAI `codex-security` 日 +663、Cloudflare `security-audit-skill` 周 +11,507、月 +32,663⭐）。
- **跨 agent 兼容成为卖点**：Google `stitch-skills`（+2,616⭐）直接把「兼容 Antigravity / Gemini CLI / Claude Code / Cursor」写进简介；协议层同步起量（`ag-ui-protocol/ag-ui` 20,622⭐ / +3,221，把 agent 接进前端应用）。
- **官方厂商全面接管榜单**：月榜前十 Anthropic（skills + plugins 双轨）、Cloudflare、Meta（`astryx` 33.3k⭐，agent-ready 设计系统）、Google（`modern-web-guidance-src` 周榜第 1 / +7,257⭐、`chrome-devtools-mcp` 58,351⭐）、阿里（`open-code-review` 56.6k⭐）、DeepSeek 各占一席。**11 席周榜前四名全为官方项目。**
- **开发者工具重新定义：从「给人用的编辑器」到「给 agent 用的感官」**：`agent-browser`、`agent-desktop`、`devtools-mcp`、`impeccable`（月 +30,151⭐）、`astryx`、`ffmpeg-skill` 全是这个逻辑；`plannotator`（13,647⭐ / +3,290）类「人审 agent 产出」工作台连续三周上榜——**全自动不是终点，隔离粒度与可审计性成为新竞争维度**。
- **纯「AI 模型/训练框架」零上榜**，而传统开发者工具只剩骸骨（周榜只剩 zed 与 mujoco；node/nvm/llama.cpp 靠存量惯性、日增降至百级）；**下一波机会可能在「非 AI 但真解决具体问题的工具」回摆**。
- **最猛的单点增长是「额度套利」而非模型能力**：`dsh-our-free-model` 月增 **+47,629⭐**（总 88.1k，免登录用 DeepSeek V4.1 Flash / Kimi K3）、`yetone/magpie` 月增 **+20,593⭐**（把 Claude/ChatGPT/Copilot/GLM/Kimi 订阅池化）——**用户实际瓶颈是额度与入口，不是模型能力。**
- **「记忆/上下文」是下一战场**：`claude-mem` 月增 +17,424⭐ / 半月 +8,822⭐（记录 agent 全过程 → AI 压缩 → 按需重注入），agent 无状态已被承认是产品级缺陷；并行侧 `worktrunk` 用 worktree 隔离跑并行 agent。
- ⚠️ **数据口径**：本月多次撞上 GitHub 未认证 API 限流（60/h 核心 + 60/h 搜索）+ `web_search` provider 不可用，部分周星标数字为 Trending 单源、无法交叉核实；`rea`（月增 366,818，超总星 80%）与 `OpenMausBot` 已标注存疑，只作方向参考。

## 5. LLM — 国内

**一句话：本月真正发生的事不是「发了新模型」，而是四家把重心从权重移到 harness/CLI，并首次把「App 能力层」当独立计费单元。**

- **Kimi K3.1 Pro 是月内唯一旗舰级实体动作（11-25 权重更新）**：MoE **总参 2.8T / 激活 104B**、93 层、**69 层 KDA + 24 层 Gated DSA** 混合线性/稀疏注意力、**1M 上下文**、原生多模态；Terminal-Bench 4.0 **65.7%**（超 GPT-6 Astra 58.2%，略低于 Claude Opus 5.5 66.4%），同推 Highspeed 版（2–3×）。**注意 blog（10-24）与权重落地（11-25）错位近一个月，只看一边会误判。**
- **DeepSeek 把「App 能力层」做成独立计费单元**：11/13 全栈 App API 开放（Web Search 带引用、Deep Thinking Search 推理环内边搜边读、File Input、URL Reading、Safety Checks、独立 OCR/ASR/TTS）；**扩展能力在 token 费之外额外收 tool usage fees**；配套开源前端 `chat-demo`。11/27 五仓库同日推送全部指向 DSA 基础设施（3FS、FlashMLA、DeepGEMM、DeepGEMM-Ascend、新暴露的 **DeepSelect TopK kernel**）。
- **⚠️ 静默退役旧 model 名（本月最隐蔽的兼容风险）**：`deepseek-v4-flash` / `deepseek-v4-flash-vision-exp` 请求被路由到 V4.1-Flash-1017、仍按 Flash 计费、**接口不报错**——集成方需主动核对 model 名。
- **四家同月集体转向 harness/CLI，竞争轴心从模型分数移到脚手架质量**：`deepseek-harness`（**287.6k⭐**）、`qwen-code`（31.0k）、`kimi-code`（8.3k）、`minimax-code`（2.3k）；AHE-Beta 证明 harness 改进可跨模型迁移（DeepSeek-V4.1-Flash **+5.3%**、GLM-5.3 **+15.8%**）。**评估国内模型不能只看 benchmark，得看它的 agent harness。**
- **稀疏注意力：强工程 + 强反证同月到位**：DFly2（2611.34776）证明 draft 可完全复用 target 的稀疏选择（draft 自身零 scoring pass、零私有 cache），长上下文/agentic 领先 **10.0–31.5%**、DS-V4.1-Flash 高并发等速下 **4K 集合吞吐 +62%/+81%**；但 2611.32324 严格证明 top-k 独立排名存在**无界组合误差**（4 位置反例中 ranked pair 的 KL 散度是最优对的 **133.2 倍**）——这条路线目前靠「覆盖九成」的经验值而非理论保证在跑。
- **KV cache 从「推理技巧」升为一等公民**：三篇独立论文分别处理跨版本复用（2611.14051）、跨模型翻译（2611.12062）、跨设备 coloc 放置（2611.13413）、跨层预取（2611.09709）；围绕 Kimi MLA/KDA 与 Qwen hybrid 已形成专门的 cache 互操作子领域。
- **可验证评测取代 LLM judge**：Moonshot TCSExam 用 Lean 证明 + Online/Offline 双协议强制分开汇报；BiVerify（2611.11368）做数学自校正前后向验证闭环——形式化验证正成为评测基础设施默认选项。同期中文 tokenizer 效率税有了具体数字（Qwen3.8 在中文维基 **3.84 bytes/token、64% 单字 token**）。
- **「Vendor Verifier」成为跨厂商同步出现的新品类**：Kimi `Kimi-Vendor-Verifier`（212⭐）与 MiniMax `MiniMax-Provider-Verifier`（56⭐）同周都在做「第三方推理服务是否真跑的是我们家模型/配置」的校验 → **推断：推理服务商侧降级、量化偷工、context 截断已成规模性问题。**
- **硬件多元化成既定事实**：DeepSeek `DeepEP-Ascend` 独立成仓（289⭐）、`DeepGEMM-Ascend`、Kimi TPU 线性注意力 co-design + 开源 **FlashKDA** kernel 库、Qwen **FlashQLA**（TileLang 线性注意力 kernel 库）、Qwen-Image-HD（2611.32736）——「CUDA 单后端」在国内头部已结束，「架构即产品」成为新叙事。
- **国产架构已成学术界事实标准基线**：DeepSeek-V4-Flash、Qwen3.8-27B（Gated DeltaNet + full attention 混合）、Kimi-Linear-48B（KDA）在论文里被直接当实验对象、无需解释架构——这个信号比任何榜单排名都硬。
- ⚠️ **两处必读警示**：①「仓库没动静」≠「没进展」——Qwen3.8、Kimi-K3 权重仓库多周零推送，但它们是 arXiv 高频实验对象，**官方发布节奏已与代码仓库脱钩**；②假信号源：Qwen 四仓库同一分钟刷新、MiniMax 四仓库同秒刷新均为**元数据维护**，不是新权重。

## 6. LLM — 国际

**一句话：本月竞争轴正式从「模型能力」切到「每任务成本」，而技术含量最高的是一条蛋白质设计论文。**

- **GPT-6.2 Astra / Sol 双模型（11-17）是月内唯一一线发布，卖点不是「更强」而是「更省」**：Astra 打前沿硬任务、Sol 做日常主力；定价输入 $8 / 缓存输入 $0.40 / 输出 $40（每百万 token），比 GPT-6 Astra 低 20%、缓存折扣 60%。官方口径：Agents' Last Exam 比 Claude Fable 5.2 **+5.5 分、成本仅 5%**；GDPval v2 +6.2 分且**少用 22% 输出 token**；Terminal-Bench-Science 0.1 高 9 个百分点。
- **定价战已打完，进入 token 效率战**：Anthropic Fable 5.2 与 Astra 定价完全一致（$8/$40，fast mode $16/$80），同价位正面撞车；更早的 GPT-6.1 Sol **$0.10 缓存价**把 Astra 级能力压到 1/5 价格，Gemini 4 Hydrogen 的 **1M 上下文统一价**（$1.50/$7.50，不随窗口长度涨价）拆掉了长上下文的心理门槛。这两个数字会直接改变 agent 产品的成本模型。
- **GPT-6 展示内生蛋白质设计能力（11/24，技术含量最高）**：预印本《GPT-6 as a Universal Foundation Model for Protein Biology》——**不调用任何专用生物模型**，仅靠推理 + 通用代码工具设计全新蛋白三维结构与序列；湿实验（与 Onava 合作）中 **5/5 靶点**均观察到结合证据。**垂直领域护城河从「领域模型+领域数据」转向「通用推理+领域验证闭环」。**
- **多模型编排从技巧变成官方产品功能**：Google Orchestrator（会话内动态切 Carbon/Hydrogen，省 24% 配额、快 19%）、Carbon 的 /swarm（规划 + 轻模型并行执行 + 对抗性验证器）、Anthropic Advisor/Orchestrator（大小模型分工）、OpenAI Codex sandbox——**单一模型跑完全程正在被官方放弃**；agent 瓶颈从「模型推理」变成「能力组织」。
- **安全叙事从「对齐分数」转向「可测失效模式」**：Anthropic 点名做沙箱逃逸评测 + 部署最强反蒸馏防护（《Combatting adversarial distillation》）；Google 给可量化指标：越权降 81%、欠服务降 79%、错位动作降 12 倍、诚实性 96.7%、**20 万轮审计零欺骗性推理改写**。同期 Agent-as-a-Verifier 批批判标量 reward model「能排序但不能给可审计证据」。
- **长上下文瓶颈从「放得下」变成「留什么」**：State Space Attention 用学习式 scorer 对每个 chunk 重打分决定保留哪些历史表示（固定窗口成为「永远保留最近 token」的特例）；Gemini API Tool Retrieval（11/19 预览）在工具侧做检索式路由，数百工具中筛选以省 token。
- **反直觉结论（若可复现会改变一批团队路线）**：Sage-Med（35B/3B 激活）系统研究显示现有医疗 MLLM 普遍**不如前沿通用 MLLM**；单纯扩模型主要提升文本能力而非多模态感知，开启推理也补不上视觉差距。
- **学术三条主线**：推理效率（Late Entry 把循环深度换成 **5–12× 实测加速**）、架构新轴（Latent Lattice 用 **1/4 状态尺寸**打赢基线；TPHC 不加参数不加 FLOP 拿 **0.7–1.0% loss 改善**）、后训练低成本改进（Ambient SFT 温度匹配，平均相对提升 **21%**）；BRIAR 给 reasoning RL 信用分配一个理论骨架。
- **⚠️ 必须记录的负面信号：Meta Llama 线已静默约 19–20 个月**（`llama-models` 最新 release 停在 2025-04-05、最新 commit 停在 2025-10，官方 blog 本周 400/404 不可达）；Mistral 完全换轨到「主权 AI + 开源权重」（€3B D 轮、€21B 估值、Le Chonk 1T 开权重 10/29、Timestral **209M 参数在 CPU 打赢大模型**）；**Anthropic 处 IPO 静默期特征明显**（10/26 已递 S-1，News 页停在 11/9）。

## 7. verl / Agentic RL 框架

**一句话：verl 从「一个 RL 训练库」变成「RL infra 的公共参照系」，而它自己正处在 v0.10 前的去包袱重构窗口——两个月未发版。**

- **版本态：整月无新 Release，最新仍 v0.9.1（2026-09-20），主分支 `0.10.0.dev`**；且 ⚠️ v0.9.1 安装路径目前是坏的（Issue #8769/#8770）。**未来 2–4 周不是跟进主分支的时机，而是规划一次集中 rebase 的时机。**
- **四个 BREAKING 同月落地（30+ commits）**：#8625 删除 V0 trainer（遗留 async trainer 迁 recipes）、#8709 移除 DataProto 自动 padding、#8708 shard 只派发给 model-parallel 源 rank、#8458 校验 distillation estimator 的 update 模式；另 `fully_async_policy` / `one_step_off_policy` 将在下一版本迁出至 verl-recipe。
- **#8780 是分水岭：vLLM refit 去 patch 化**——删掉 verl 侧自维护的 weight-update patch，改走 vLLM 官方 reload/update lifecycle 并把 vLLM 抬到 0.34.0；长期减负，短期需重点回归 **PD 分离与 hybrid engine** 两种拓扑。
- **⭕ 月内最高优先级风险 #8656：`prime_code` 的 `__eq__` 恒真可被刷满分**，属**可被策略主动发现的 reward hacking**；同批 #8653（加粗标签）、#8675（多变量赋值）、#8658 同指「打分器对非预期但合法的输出形式缺乏防御」。**在用 prime_code 跑 APPS/TACO 的团队，历史结论可能不可信。**
- **静默失败是第二母题（≥10 条独立 issue）**：#8604（resume 不带 optimizer 静默重置权重）、#8765（ckpt 恢复静默改权重）、#8766（whitening 作用域错配）、#8719（`full_determinism` 被忽略）、#8741（丢 `norm_adv_by_std_in_grpo`）、#8632（buffer 未恢复）、#8629（`cu_seqlens` 被忽略）、#8580（指标静默缺失）、#8636（被拒 token 又被计入）、**#8875（VLM 漏 EOS stop token、一直解码到 max_new_tokens → 训练数据被静默污染）**、#8868（`rollout.max_model_len` 从不传给 SGLang，256K 限到 24K 完全无效）。**建议 CI 加「同 ckpt 二次加载后参数 hash 必须一致」断言。**
- **设计最优雅一处 #8323：外部 KV cache 从「重置」改为「按权重版本加盐（salt）」**——让旧 cache 因 key 不匹配自然失效，vLLM/SGLang/TRT-LLM 三后端统一实现；**之前「重置」的默认行为可能一直在污染 on-policy 数据，async 训练曲线莫名抖动先查这里。**
- **量化/精度成为主线**：#8861 在 FSDP engine 接通 trainer-side rollout weight quantizer、#8852 新增 Qwen3.5-35B-A3B NVFP4 示例（native + QAT）、**RFC #8845 允许 `source=optimizer` 让 FP32 直接量化到 FP8/FP4（跳过 `FP32→BF16→FP8` 中间舍入，避免 `Q(R(W)) ≠ Q(W)`）**；配合 #8494 per-token 激活量化使 k3_kl 降 18 倍，低精度 RL 从「能跑」到「训推一致性可控」。
- **最明显的性能洼地：32B / FSDP 权重同步**——Issue #8790：V1 FSDP 下 32B 每步全量广播、约 **9s/step**，无 delta/bucketed sync 可选；对比 delta_sharded 在 TorchTitan 上的 **10.3x**，说明优化成果集中在新引擎，主流路径没吃到。
- **新特性：rollout 容错 + DPO 进第一方**：#8856 opt-in rollout-restart fault tolerance + fenced weight sync（防新旧版本混用，数十小时 GRPO 长跑的可用性关键）、#8833 流式传输 offloaded 权重、#8837/#8838 把 DPO 正式拉进第一方。
- **Ascend 从「能跑」进入「有性能、有 CI、有 recipe」**：一月 12+ NPU PR，首现 MTP 投机解码 #8576、ref 权重常驻 #8618、sleep level 2 #8608、NPU delta sync #8718、DeepSeek-V4-Flash NPU 优化 #8698；CI 从 8 卡扩到 16 卡。规模上 Qwen3.5-397B-A17B 全参 GRPO 首次在 TPU v7x 跑通（GSM8K 91.4%，但 MFU 仅 **~3.8%**）。
- **生态位双面性**：一周 5–6 篇论文把 verl 当对照组（RPEG/ASP/ShardFly/MXFP8/InfraDev/ObsSpec/Split-KV），对比维度从「吞吐」扩到 **step latency / iteration time / 权重更新一致性**；代价是被反复超越（本月两篇分别报 2.48× 与 62.5% 领先，CTRL 论文达 1.11–2.24x）。⚠️ **bus factor 风险**：CI/Ascend 集中于 `lxb007981`、低精度集中于 `wuxibin89`/`zhangyimi`、TPU 在 `jialei777`。

## 8. Agentic RL / 应用范式

**一句话：本月 agentic RL 从「找到一个能跑的配方」进入「拆解这个配方每一条简化假设」的阶段——信用分配、全败组、rollout 预算、验证器可靠性四个假设同时被清算。**

- **信用分配一月近十篇，从 token 级下沉到模块/组件/节点级**：MSPO（2611.32687，视觉编码器模块级 + CaPR 奖励）、AnchorCredit（2611.30881，多可验证组件）、CreditFilter（2611.27227，token 级 forking value）、SAEPO（2611.29936，SAE 特征）、BRIAR（2611.34746，推理树节点）、BLPO/TriGRPO（跨任务复用）、GIST/RcRL（拆 RLVR 为「训什么」与「怎么给分」）。**共同诊断：GRPO 的「一个标量 advantage 广播到全部 token」在 agentic 场景已彻底不成立。**
- **BRIAR 给出理论骨架**：证明 on-policy verifier 下前缀通过概率构成 [0,1] 有界 **Doob 鞅**，信用方差上界 V(1−V)，在 V→0（脱轨）与 V→1（吸收）两端同时归零——**即难题早期与简单题后期的采样都是纯浪费，算力应集中在「尚未分叉」的决策点**；两遍 RTS 树平滑在线性 O(|V|) 内算精确全局后验。
- **全败组（all-fail group）成最集中失效模式，两条解法路线已分明**：SPLICE（2611.34777）只在当前轨迹上选一个 splice point 生成有界 option（不补全轨迹），SWE-bench Verified 与 BrowseComp-Plus 比 GRPO 高 **2.8–9.8 个百分点**、初始失败 SWE 任务「毕业率」+**10.8pp**，且**减少** proposal 计算；对照路线 hint-augmented GRPO（2611.23124）在激活空间 steering 避免 hint 污染 prompt。
- **❕本月最该改评估流程的结论：多数 dense reward 在等算力下打不过 GRPO**。《Are Dense Rewards Worth Their Tokens?》用 **1,668 次 matched-compute run** 证明，单次更新对比会**系统性高估 1–2pp（恰好等于增益本身）**；同期 BudgetMix RL 显式处理「训练交互预算分布必须匹配部署分布」（`Pass@(K,T)`）。**建议直接修改团队评估任何「新奖励方法」的流程：先建 matched-compute harness，再看论文数字。**
- **⭕ Budget Internalization：rollout 长度上限被模型「内化」成约束（2611.26172）**：在 Qwen3.5-4B / Gemma4-E2B / Nemotron-3-Nano-4B 三个模型族、数学+程序化生成两类任务上证实——固定 cap 训练后，模型在更大预算下准确率停止增长、甚至低于 base model，且效应**迁移到科学与编码**。**若训练 cap 8K 而评测允许 32K，评测分数很可能系统性低估模型；而「RL 提升」有一部分只是在预算内变聪明。**
- **验证器可靠性成为独立研究方向，且给出可量化失效证据**：2611.21538 用 **124,416 个上下文 + 14 条真实公共策略**（Cedar/OPA/Gatekeeper）建精确 process oracle 测试床，归纳 **4 种表型**；乐观型验证器的充分性代理分 0.940，而真实 faithfulness 从 **0.731 掉到 0.667**（9 种配置里 7 个超两个标准误）。**可操作结论：过程奖励不要用「充分性/覆盖率」这类乐观代理，宁可用保序的相对信号。** NOPO（NeurIPS 2026 Spotlight）从算法侧修正单边可验证：只用可信负例做抑制更新。
- **「Score Centering」在四家同期落地，是本月最强的收敛信号**：agent-lightning v1.0.3（#651/#677）、AReaL #1884（Megatron TP/CP/PP 路径）、slime #2457（top-p）、verl #8644（Qwen3-30B-A3B 32K recipe）——四团队四套代码同一个方法名 → 已从论文技巧变为**低精度 RL 的默认组件**；未对齐 top-K behaviour-prob 捕获口径的团队，跨实现比曲线会系统性误判。
- **两个零成本高回报实验**：① BF16 在 RLVR 下因 weight sticking 系统性落后 FP16，**改 stochastic rounding 同时追平速度并降 KL**（跑两个 seed 即可验证）；② **Agentic-OPD**：跨 checkpoint 的解集并集远大于 best-val 单点，这些 checkpoint 是零成本 teacher pool（**+7.4pp**，4B 超 GPT-5.6/DeepSeek-V4.1 于 deep search）——**把「保存全部 checkpoint」从成本项改为资产项**。
- **基建侧瓶颈已从「算法」转向「权重搬运 + 环境内存」**：verl（sharded_nixl、offload replica 去重）、AReaL（去 per-row host sync）、slime（flattened bucket broadcast）、agent-lightning（逐 rollout 解码 routed experts）四家同期做同一件事；BunshinRL 用容器级 workspace fork 解并发内存。**rollout 吞吐上不去时，先量权重传输与并发 workspace RSS，而不是调 batch size。**
- **安全侧出现「训练管线即攻击面」完整证据链**：Bait（2611.16369）**$20 的有害 agentic RL 就能洗掉安全对齐**（RL-as-a-Service 商业模式自带问题）；Best-of-N in VLA（2611.33398）验证器不准时增大 N 就是增大 reward hacking 机会；MSR Lazarus dormant-neuron 后门（工具/终端权限 agent 尤危）与 HF safeagents 训练期拦截。**安全基线必须在 post-training 与 RL 训练阶段建立，而不是只在推理网关过滤。**
- **三个必须补做的消融/告警**：①「关掉推理时循环」——2611.20612 诚实报告设计品味提升主要依赖 inference-time loop，跨 brief 区分度甚至不如 base model；② LoRA 在 RLVR 下 **rank collapse**（低 rank 稳、过阈值突崩 → rank 是失稳边界而非单调旋钮）；③ ICL 让 agent 变「倦」（查找次数减少但跳过验证，2611.19700）——「效率提升伴随谨慎性下降」在所有「给 agent 加记忆」的设计里都会出现。
- **框架层**：TRL v1.19.0（11-25）是月内唯一大版本——DistillationTrainer 支持多教师 + `environment_factory`（agent 可在有状态环境中被蒸馏）、AsyncGRPO packing **18s → 1s/pass**、训练 tokens/s **+28%** 且 batch bit-identical、packed SFT SDPA **2.06 → 1.02 s/step**。Agent-Lightning 保持 v1.0.3 但转做硬化（rollout 生命周期与失败语义 #706/#707/#709/#649）；参考基线 Qwen3.5-9B SWE-bench Verified **41.8% → 56.4%**、Qwen3.5-35B-A3B **仅 1.8K 样本 47.8% → 61.6%**。⚠️ OpenRLHF / TRL / LLaMA-Factory / DeepSpeedExamples 在 agentic 训练切面整月无动作，**不应与 verl/AReaL/slime 并列为同步演进**。
- **「不报错只算错」是 agentic RL 的通用失败模式**：agent-lightning 一月 ≥10 条此类修复（expert id >255 截断、**截断轨迹丢 outcome reward**、singleton group advantage 清零、零 data_id 被当 falsy）、AReaL #2010（超时保留为零奖励而非丢弃）、verl #8875/#8868。**失败模式多数不体现在 loss 上，只体现在对照实验里。**

---

## 本月 3 条范式级变化

### 一、竞争轴从「模型能力」移到「每任务成本」，再从「成本」移到「能力组织」

去年比的是 benchmark 分数，今年 11 月比的是同一个分数花多少钱：GPT-6.2 Astra 与 Claude Fable 5.2 定价完全一致（$8/$40），5.5 分的差距只能靠「成本仅 5%」「少用 22% 输出 token」来讲；Gemini 4 Hydrogen 把 1M 上下文做成统一价，GPT-6.1 Sol 把缓存价压到 $0.10。**价格战已经打完，现在是 token 效率战**——这解释了为什么本月最有分量的研究（Late Entry 5–12× 加速、Latent Lattice 1/4 状态尺寸）都在做效率而非能力上限。

更深一层的变化是：**单一模型跑完全程正在被官方主动放弃**。Google Orchestrator（会话内动态切模型，省 24% 配额）、Carbon /swarm（规划 + 轻模型并行 + 对抗验证器）、Anthropic Advisor/Orchestrator、OpenAI Codex sandbox——瓶颈从「模型推理」变成「能力组织」。工程含义：**评估一个模型不能只看 benchmark，得看它的 harness**（AHE-Beta 证明 harness 改进可跨模型迁移：GLM-5.3 +15.8%、DeepSeek-V4.1-Flash +5.3%）。国内四家同月全部把重心从权重移到 CLI/harness（`deepseek-harness` 287.6k⭐、qwen-code 31k、kimi-code 8.3k、minimax-code 2.3k），就是这个判断的市场化表达。

### 二、主要风险从「崩掉」变成「跑完了但不对」，且已到必须独立立项的密度

去年 infra 的主线是「让它跑起来」，今年 11 月的主线是「证明它跑对了」。这个月至少有五条互不相干的线索指向同一件事：

- 训练栈：DeepSpeed #9071（checkpoint `latest` 竞态致重启全失败）、#9064（all-reduce 重复）、#9068（极端 logits）；FA #3208（异步读写序竞态，不报错、只让 loss 曲线悄悄不对）；NCCL #2631（dump 写失败不报错）；Plumbline 实测 **61 个问题中 32 个静默**。
- RL 框架：verl 一个月 ≥10 条静默 issue（含 #8875 VLM 漏 EOS 一直解码到上限 → 训练数据被污染）；AReaL #1854「新权重 + 旧版本号」；agent-lightning ≥10 条。
- 推理引擎：三家同步在修 KV cache 状态机；vLLM 退役旧 model 名仍按原价计费且不报错。
- 奖励链路：verl #8656 `prime_code` 的 `__eq__` 恒真可刷满分——**可被策略主动发现的 reward hacking**。
- 安全：MoE「少激活专家」这类公认无损加速被证明削弱拒绝能力（15–28% 加速换安全代价）。

**范式含义**：测试全绿不再是可信度信号。需要新增三类**独立**回归维度——数值不变量（loss/梯度、同 ckpt 二次加载参数 hash）、生命周期（多 stream 释放/读取序）、安全（拒绝率与越狱率）。这也是本月跟踪列表里「正确性与可复现性」计数涨到 10 的原因：它不是一堆 bug，而是一个**测试范式缺口**。

### 三、开源/闭源的分界线从「权重是否开放」移到「发布节奏与可验证性」

去年问「开放权重能不能追上闭源」；今年 11 月的答案是：**能力差距在缩小，但发布节奏与可验证性的差距在扩大**。Mistral 把开放权重上限推到 1T（Le Chonk，全程欧洲基础设施，把「开放」重定义为「可自托管 + 可追溯」），而 Meta Llama 线已静默 **19–20 个月**（`llama-models` release 停在 2025-04）；Kimi K3.1 Pro 的 blog（10-24）与权重落地（11-25）错位近一个月——**只看 blog 或只看 HuggingFace 都会误判**。国内 Qwen3.8/Kimi-K3 权重仓库多周零推送，却仍是 arXiv 上的高频实验对象。

同步出现的新品类是「**可验证性作为交付物**」：Kimi `Kimi-Vendor-Verifier` 与 MiniMax `MiniMax-Provider-Verifier` 同月出现，都在校验「第三方推理服务是否真跑的是我家模型/配置」；Anthropic 用「30 小时证完费马大定理」这类可外部核验的完成品代替刷榜；OpenAI GPT-6 Cyber 的产出是 **948 个已合入上游的提权 exploit + Firefox 81 个此前未知高危漏洞**，而非分数；评测侧 Lean 证明（TCSExam）取代 LLM judge。**「发现了多少此前未知的问题」正在取代「能通过多少测试」。**

---

## 跟踪列表月度评估（2026-11）

**规则**：watchlist 连续 2 月无动态 → removed；新发现 ≥3 次 → watchlist。

**无移除**：两条 watchlist（推理引擎「组合正确性」四特性叠加状态机、推理服务层可验证性 Vendor Verifier）均首见于 2026-11-27，仅 1 个月，未达 2 月无动态判据。

**新增 watchlist 1 条**：`验证器可靠性 / 可验证性作为交付物`（count 3）——证据：W45（GIST 拆 RLVR、RcRL rubric 课程）、W47（2611.21538 精确 process oracle，faithfulness 0.731→0.667）、W48（NOPO 单边可验证、Agent-as-a-Verifier、Vendor Verifier 双厂商）。判据：是否出现跨厂商通用的验证协议或第三方评测标准。

**观察不动**：`模型发布节奏与代码仓库脱钩`（W46/W47/W48 各 1 次，接近 3 次门槛）——暂作现象记录，不单列为主题。

**active 全部续期（12 条）**，本月最强三条：正确性与可复现性（10）、Agent Harness / Skills（12）、MoE 低精度训练链路（11）。

**待月脑裁决**：① `Agent Harness / Agent Skills` 判据早已满足但仍有新问题可答，是否降为背景主题；② `训练配置自动化` watchlist（count 3）本月无新证据，是否到期移除。

---

## 本月行动清单（按优先级）

**有 deadline**
1. 盘点 CUDA 13.0 迁移影响面（vLLM wheel/镜像、TRT-LLM SM103、驱动版本）——vLLM 已单方面弃用 cu129，两个季度内会被两个主流引擎同时甩下。
2. 若在用 verl `prime_code` 跑 APPS/TACO：**历史结论可能不可信，立即复核 #8656**。
3. 若训练 rollout cap < 评测预算：**评测分数很可能系统性低估模型**（Budget Internalization）。

**本月必做**
4. 为「少激活专家」类 MoE 加速补拒绝率/越狱回归（SafeStart）。
5. verl 两个 SGLang 透传 bug 立刻 cherry-pick（#8868 `max_model_len` 失效、#8875 VLM 漏 EOS → 数据污染）；并把 #8323 KV cache salt 之前的「重置」行为当作潜在污染源排查。
6. 把「关闭推理时循环」加进长程 agent RL 的必做对照组，`Pass@(K,T)` 加进 eval。
7. CI 增加三项断言：同 ckpt 二次加载参数 hash 一致、loss/梯度不变量、checkpoint「全 rank 完成」屏障。

**两周内**
8. Megatron 配置去全局化（#8234 家族）+ MoE 接口减法（#9071）对内部 fork 的兼容性排期。
9. FA4 实机对比（hd256 + varlen），跟进 FA2 `v2.8.3.post2` 的 64 位回灌。
10. 两个零成本实验：RLVR 下改 stochastic rounding 跑两个 seed；把全部 checkpoint 当 teacher pool（Agentic-OPD，+7.4pp）。
11. 长上下文服务优先审计 indexer（全量扫描 + 历史 keys 驻留），而不是继续优化注意力核。

**持续跟踪**
- NCCL Flow API/GENK 能否进 Q1 路线（API 仍 unstable，不可上生产）
- GTP（2611.32057）迁移路径与 Megatron-FSDP 的接替节奏
- verl v0.10.0 发布窗口（已两个月未发版）与四个 BREAKING 的 rebase 计划
- 稀疏注意力的「无界组合误差」（2611.32324）是否被工程侧回应

---

*数据基准：weekly_2026-W45 ~ W48（覆盖 2026-10-31 ~ 2026-11-27，8/8 方向齐全）；仅读取各周报的方向要点与「本周最重要」章节，未重新抓取网络数据。*
*已知数据缺口：GitHub 未认证 API 限流（60/h）多周出现、`web_search` provider 在 W45/W46 部分方向不可用、Qwen/MiniMax 官网 blog 与 Meta 官方 blog 抓取失败（均为官方站反爬，非信号缺失）。*
