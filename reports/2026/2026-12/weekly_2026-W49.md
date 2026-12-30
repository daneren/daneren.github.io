# AI 技术每周进展汇总 · 2026-W49

**周期：** 2026-11-28 ~ 2026-12-04（周五）
**数据来源：** 本周 8 个方向日报（2026-12-04 采集）

---

## 1. Megatron / 训练框架

- **版本号跳跃 0.20.1 → 0.22.0**，主干直接 bump，0.21 未见 release tag，需核对是否被跳过。本周 90 个 commit，12-03 单日 34 个，属「版本切换后的集中合入周」。（📄 来自 megatron 日报）
- **Bridge 模型转换批量接入**：8 个同构 PR（"Port Bridge X into MLM"）同期 ready/draft，涵盖 Kimi K3、DeepSeek-V4、GLM-5.3、MiniMax-M3 等，Megatron 的「统一训练/转换后端」定位在强化。
- **RL post-training 被结构性提升**：`megatron.training.distillation` 划归 post-training 组 ownership（#9988），MRL 相关 commit 密度为历史最高，RL 正从边缘走向与 pretrain 并列。
- **MFSDP v2 + Muon 走向生产可用**，checkpoint 精确续训打通；FP4/MXFP8 混合低精度继续细化；全迭代 CUDA Graph 向 TE/mHC/GTP 铺开。
- **正确性警示**：#9401 修复「BF16 多 token 解码与串行解码结果不一致」（recurrent state 累加器按 token 边界取整）。线上用 SSM/Mamba 类模型做 batched decode 的需回归验证历史输出。
- **CI 成本显性化**：#9884 对高开销 PR CI 加公开闸门（需 /ci 放行），外部贡献者验证周期会变长。

## 2. AI Infra · 推理

- **本周唯一实际发布：TensorRT-LLM v1.4.0rc5（12-02）**，主线为 Modeling V2 全面接管、Rubin/SM107 与 GB300 适配、KV cache manager V2。
- **TRT-LLM 的 Known Issues 是高价值踩坑清单**：KV cache manager V2 在 chunked prefill 下超容量会崩掉全部请求；Qwen3.5 MoE + FP8 KV + 64-token block 在 Blackwell 上间歇 hang。不建议直接上生产，建议纳入自建压测用例。
- **vLLM v0.35.0 处于 cherry-pick 期**，并正式为 AMD/ROCm 配置了 committer；**SGLang 本周无 release**，但主干围绕 PD 分离控制面补全合入一串高价值 PR。
- **SGLang per-model 常量解析收敛**：#55050–#55054 五个 refactor 把 MoE 后端、线性注意力 kernel、model-runner 取值从「每步/每请求解析」改为「每模型解析一次」，小 batch / 低延迟场景直接改善 TPOT。
- **PD 分离进入「能运维」阶段**：SGLang 做 transfer backend 与 wire version 协商、KV 发送收归统一 manager；TRT-LLM rc5 修 etcd 心跳延迟导致永久停止路由、按对端路由选 UCX 接口。故障模式已从性能问题转为控制面一致性问题。
- **学术侧**：Cadence 指出投机解码均值吞吐掩盖 26–31% 请求回归；SealKV（trellis 量化 KV）在 vLLM 内 64K 下 3.44x decode 吞吐、2bit 下 6.6x 内存压缩。KV 压缩/稀疏/HBF 三条路线同周并进。

## 3. AI Infra · 训练

- **Triton 本周主线是 MemBar / 内存序基础设施重构**，lezcano 一周内落地 #13043–#13048、#13064、#13068 共 7 个 PR：编译器精细推导 barrier 需求、减少不必要同步，直接影响 Blackwell（TMEM + tcgen05）上 attention/GEMM 的同步开销。目前仅在 main，未进 release。
- **Triton GSan 引入独立 async proxy 向量时钟（#12754）**：修此前「generic store 后接 TMA 访问」被误判已排序的问题，属 race 检测能力的正确性修复。TensorRace（arXiv:2612.03145）同期出现，说明这是全行业痛点。
- **AMD gfx950 掩码 offset 回退带来 +11~12% TFLOPS（#12634）**：#12345 把 masked-off lane 的 buffer op offset 改为 -1，导致丢掉 coalesced 路径、`TCP_TOTAL_READ` 翻 4 倍；回退后 MHC 4096x4x2560 / 1024x4x7168 +11~12%，GEMM A8WFP4 +5~11%。对 MI 系列训练栈是实打实收益。
- **DeepSpeed continuous rollout graph capture 的 decode bucket 阶梯（#9153）**：按 2 的幂 + max_batch_size 惰性捕获阶梯图，Qwen3-4B 1.32x / Qwen3-8B 1.27x 加速，pad rows 6120 → 1020，KV-cache 占用不变。
- **DeepSpeed 静默 bug 警示（#8995）**：`zero_quantized_nontrainable_weights` 在 master 上完全不可用，但训练照跑、loss 有限、不报错。有 LoRA + ZeRO-3 组合应立即检查现存 checkpoint 的冻结权重是否全零。
- **flash-attention `fa4-v4.0.0.beta42`**：AMD ROCm gfx1250 正式进入 CK backend（#3199，260,680 passed / 0 failed）；`learnable_sink` 下放到 SM80/SM120（#2752），带 sink 的架构可在更便宜的卡上跑。
- **NCCL 窗口内零提交**（最后提交 2026-11-24，v2.32.7-1），无法判断是发布节奏间隙还是维护节奏变化。

## 4. GitHub Trending

- **周榜主题是「Skills 供给」**：TOP10 中 6 个是 agent skill 包，16 个项目里 8 个是 skill 包或 skill 消费方。生态竞争点从「谁的 agent 更聪明」转为「谁能供给更高密度的专业能力」。
- **榜首 `mvanhorn/last30days-skill`**：80,197 星 / 本周 +4,684，跨 Reddit / X / YouTube / TikTok 的社交搜索 agent skill。
- **`n8n-io/nod`** 6,548 星 / +2,709，拥有自己「电脑」的开源个人 agent（追发票、备会议、退订阅）；**`kajisho5/ffmpeg-skill`** 13,999 星 / +2,675，41 个 FFmpeg 工具 + MCP server。
- **Google 与阿里同时在场**：Google 以 `stitch-skills`（16,097 / +2,668）、`modern-web-guidance-src`（12,506 / +1,420）、`chrome-devtools-mcp`（60,358 / +922）占三席；阿里 `open-code-review` 58,045 星 / +1,678，把内部工程纪律产品化。
- **远程/池化控制层成型**：`t3code`（+4.76 万/月）从跨设备操控切入，`magpie`（+1.7 万/月）做订阅额度池化，真实痛点是配额与设备切换而非模型选择。
- **风险提示**：`Ebony-Vinyl/dsh-our-free-model` 以「免费无限量前沿模型」2.4 个月拿到 9.3 万星，商业模式不成立、存在凭据共享风险，**不建议安装**；`forma` 星标口径存疑未采信。安装第三方 skill 等于交出执行权，必须读源码。
- **底层硬核项目回暖**：`llm.asm`（12 KB 汇编跑 Qwen3-0.6B）、`unkernel`（真 Linux 内核编译成 WASM）、`xnulinux`（XNU 塞进 Linux）。

## 5. 国内大模型

- **四家本周均无新模型权重发布**，属发布后静默期；但能力迭代从「发权重」转向「发方法 + 修工程 + 让生态消费」。仅看 GitHub/HF 推送会误判为停滞。
- **阿里 SparkStreamer 把 MiniMax-H3（33B 音视频）加速 22–23 倍并压到单张 RTX 5090 可跑**（29.1 GiB、6.6s 请求 126.7s），是视频生成从离线出片转向实时流式的关键一步。
- **Qwen3.8-27B 成为社区微调默认底座**：4.63M downloads / 20,897 likes；而 2.4T 的 `Qwen3.8-2.4T-A95B` 仅 29.7k downloads，差 156 倍——开源旗舰与生态实际选择严重脱节，选型别被参数规模误导。
- **MiniMax-H3 实际影响力远超发布声量**：5.45M downloads，本周又被社区做成 ComfyUI LoRA 与 int8 融合加速。护城河可能已在音视频而非文本线（M3 声量平淡）。
- **Kimi 12-01 合入 tokenizer 修复（PR #202）**，紧随 11-24 的 #199：都是多模态 content 分段合并，修多段文本拼接导致的分词边界不一致，直接影响多模态 SFT 与长文档拼接的 token 序列一致性。
- **DeepSeek 维持 V4.1-Flash-1017 / V4-Pro-0813 双线且未调价**：flash 吃视觉 + 高并发（2500），pro 纯文本 + 低并发（500），价差 4–5 倍；产品分层是有意为之。
- **可拄的工程配方**：Qwen3-4B 经 SFT 冷启 + GSPO RL 后在招聘结构化抽取上超过 Qwen3.7-Max 与 DeepSeek-V4-Pro，且论文明确了 RL 增益随 reward 可验证性衰减。
- ⚠️ 未验证项：Qwen / Kimi 官方 blog 均为 JS 渲染不可读，「Qwen3.9 / Qwen4 预告」「K3.1 Pro 之后下一代」两项未能核实。

## 6. 海外大模型

- **产品与工程推进密集，模型本体静默**。Mistral 是唯一多线齐发的厂商，一周四条产品线：Crash Dynamics（物理基础模型）、Keyrings + TextOrca（水印）、Multimodal Embed/Clipstral（1.2B 开放权重多模态嵌入）、GLM-5.4 day-zero 上架 Mistral Cloud。
- **Mistral 战略信号**：开放权重从 LLM 扩到嵌入与物理仿真，护城河押在「可自托管的专用基础模型」；同时 day-zero 转售 Z.ai 旗舰（GLM-5.4，支持图像输入、100 万 token 上下文），Mistral Cloud 开始做「欧洲主权 AI 中立模型市场」。
- **OpenAI 本周全部产能投向企业落地与对齐方法论**，未发新模型；Google 补的是 API 工程能力（会话中途改指令且保留缓存）并持续铺 Gemini 4 的 agent 叙事；**Anthropic 与 Meta 确认为零新增**（已核验官方源，非抓取缺失）。
- **推理效率战场转向「不改模型就改思考节奏」**：StratEdit 用 0.3% 权重、零推理开销拿到 -57% 思考长度；而《When Budget Forcing Fails》证明提示层「强行拖延」基本无效。过度思考是权重里的固有节奏。
- **「延长 CoT 一定更好」的共识出现裂缝**：隐式推理优于显式推理、小词表下 CoT 崩溃。推理 scaling 的边际收益更多来自「选择何时想」而非「想得更久」。
- **水印与内容溯源走向可部署**：Mistral 的 Keyrings/TextOrca 明确可在投机解码下服务（要几乎零延迟开销，是水印落地最难的工程约束）；Multimodal Embed 让检测有了多模态检索底座。
- **新型号线索仅来自客户案例**：Momentic 案例中出现 GPT-6.2 Sol / GPT-6 Luna，官方无模型卡。跟踪新模型时企业 case study 页面价值上升。

## 7. verl / RL 训练框架

- **v0.10.0 于 12-03 发布，是一次「收口式」发布**：V1 成为唯一 PPO trainer，BSHD/非 fused 路径被移除，`use_fused_kernels`/`use_remove_padding`/`use_dynamic_bsz` 全部默认开启。一周内 BREAKING PR 达 5 个（#8203、#8978、#8968、#8944、#8926）。
- **低精度 RL 已成体系**：FP8_BLOCK / MXFP8 / MXFP4 / NVFP4 训练+rollout 对称能力横跨 NVIDIA B200/B300/GB200、AMD MI350/MI355、Ascend 910/950，并给出量化误差指标。per-token NVFP4 QAT 把 `k3_kl` 从 0.060 压到 0.0033。
- **性能收益可量化**：fused linear CE 在 B200(TP=4) 快 1.54–1.62×、峰值显存 49–65 GiB → 3.5–6.4 GiB；`sharded_nixl` 把 235B 模型 weight sync 从 21.7s 降到 6.35s（3.4×）；#8203 把 V1 rollout 调度搬到独立 Ray actor，64 GPU 上 80 步 55→64 分。
- **主动删掉自己的补丁层**（#8780，净删约 2.6k 行）：vLLM 0.34.0 成为默认栈，weight refit 交回上游 `start_reload`/`finish_reload`。健康信号，但副作用是 vLLM 升级节奏将更紧地绑定 verl 发版。
- **风险集中在异步/并发正确性**：本周新 issue #8976（weight sync 传过期冻结权重）、#9005（decoupled RS 残留 token-mean 分母）、#8990（NVFP4 int32 溢出）、#8893（SGLang abort 死锁）、#8913/#8903/#8902（异常路径泄漏）全部是并发或数值边界问题，CI 里不稳定复现，升级 0.10 时需对 async 路径做专门回归。
- **学术侧 verl 已从「工具」变成「baseline」**：Pacemaker（2611.37166）与 AdaFloor v2（2611.06984）均以 verl 为对照，正好对准 verl 自身的 async 调度与 MoE rollout 优化。
- **信号**：open PR 904 对 open issue 697，PR 积压偏重，#7483（250 条讨论）等长跑 PR 说明 review 带宽是当前瓶颈。

## 8. Agentic RL

- **算法焦点从「组内归一化」转向「跨 rollout 的步骤级信用分配」**：CRISP（2612.03272）指出当前 rollout group 可比较动作不足；Parity Replay（2612.00739）揭示 dynamic sampling 带来的生存者偏差；SuffiCE（2611.41420）把上下文压缩做成可训练决策。**GRPO 式组内相对优势已触天花板，下一层信号必须来自更长历史与更细步骤。**
- **Score Centering 跨框架收敛**：AGL #651/#677 + AREAL #1941（token-level IcePop 变体）同期落地，从「某篇论文的技巧」变成「框架默认算法选项」。若还在手写 advantage 归一化，这是该对齐的时候。
- **Dual-Clip PPO 被 ROLL 与 AREAL 同时重新引入**（均引用 Ye et al., AAAI 2020）：负 advantage 样本的 ratio 无界增长问题在长程 agent 场景被放大，`c_clip` 是低成本修复。两家同期做同一件事通常意味着上游出现共性需求。
- **「精度契约」是解耦式 Agentic RL 的真实成本**：AGL 的 `fix(verl)` 系列（logprob 整数化、fractional reward、rollout normalization、source logprob 保全）与 OpenRLHF 的数值修复（整数精度、千分位、fbox 提取）共享同一模式——**bug 大多不是算法错，而是数值在「框架 → 执行 → 训练」搬运中失真**。数值一致性测试优先级应高于算法调优。
- **上下文成为可训练对象**：SuffiCE / ECHO 的 selective turn memory + prune to act / verl 的截断轨迹 outcome reward 保留（#682）、trajectory prefix mismatch 诊断（#646）。上下文管理从 inference-time 工程技巧变成 policy 的一部分。
- **国产算力侧 agent 基建补齐**：verl 的 GLM-5.2 Ascend nightly（三 token MTP rollout）、CANN 8.5/9.1 镜像；ROLL 的 Ascend 文档 + FSDP2 示例；LLaMA-Factory NPU CI；论文 AscendInfraBench（24 个 Ascend NPU 工程任务）。Ascend 与 ROCm 两条非 NVIDIA 路线同周都有实质进展。
- **benchmark 从「答题」转向「执行」**：DoctorGym（医嘱执行验证）、AscendInfraBench、ReAgent（τ²-bench 工具幻觉量化，95% 对话调不存在的工具）、MolmoWeb 2 / DR Tulu 2。评测对象从「答案对不对」变成「动作链条是否可验证地推进」，直接决定 reward 怎么设计。
- **风险提示**：Agent-Lightning main 分支本周零提交，进入 v1.0.3 后的间歇期；78 open PR 里 #712/#714/#720 指向上手门槛与数值一致性两条脆弱线。RLVR 有效性存疑——2612.03956 指出其在 MATH-Perturb 上偏向复用旧答案而非真正解题。

---

## 本周最重要的 5-8 条

**1. verl v0.10.0 发布，低精度 RL 从「能不能跑」进入「误差可计量」**
12-03 发布，V1 成为唯一 PPO trainer，一周内 5 个 BREAKING。FP8_BLOCK / MXFP8 / MXFP4 / NVFP4 全栈训练+rollout 对称，横跨 NVIDIA / AMD / Ascend 三类硬件；per-token NVFP4 QAT 把 `k3_kl` 从 0.060 压到 0.0033。配套 `sharded_nixl` 让 235B 模型 weight sync 从 21.7s 降到 6.35s（3.4×）——refit 通道不再是瓶颈，误差项成为主要矛盾。**升级需注意**：异步/并发正确性是本周风险面（#8976 过期权重、#9005 token-mean 分母、#8990 int32 溢出、#8893 SGLang abort 死锁）。

**2. DeepSpeed #8995 是本季度最典型的「静默坏掉」案例，需立即排查**
`zero_quantized_nontrainable_weights` 在 master 上完全不可用，但**训练照跑、loss 有限、梯度为零、不报错**。如果有 LoRA 微调跑在 ZeRO-3 上，现存 checkpoint 的冻结权重可能已是全零。检查成本 5 分钟，漏掉的成本是几天 GPU 时间。同类：megatron #9401 修 BF16 多 token 解码与串行解码不一致（SSM/Mamba batched decode 需回归历史输出）。

**3. Triton 的同步基础设施重构：把「同步正确性」从运行时问题变成编译期问题**
lezcano 一周落地 7 个 Membar PR（#13043–#13048、#13064、#13068），让编译器精细推导 barrier 需求、减少不必要同步，直接影响 Blackwell（TMEM + tcgen05）上的同步开销。同期 GSan 引入独立 async proxy 向量时钟（#12754）修误判已排序。TensorRace（arXiv:2612.03145）同周出现说明这是全行业痛点。目前仅在 main，建议等 v3.10 发布后做 attention/GEMM 对比基准。

**4. 推理效率的战场从「训练更会想的模型」转到「不改模型就改思考节奏」**
StratEdit 用 0.3% 权重、零推理开销拿到 **-57% 思考长度**；同期《When Budget Forcing Fails》证明提示层「强行拖延」基本无效。两条合起来说明过度思考是**权重里的固有节奏**，不是解码策略能修的东西。「延长 CoT 一定更好」的共识出现裂缝——推理 scaling 的边际收益更多来自「选择何时想」，而不是「想得更久」。

**5. KV 容量已是公认结构性瓶颈，三条路线同周并进**
量化压缩（SealKV：trellis 2bit 下 6.6x 内存、3.44x decode 吞吐）、稀疏选择（AlignKV、Dual-Band Attention）、存储层级外溢到 HBF（PACER / HBFWeave / HBFresh 三篇同周）。产业界（TRT-LLM KV 远端层、SGLang HiCache L3 文件存储）与学术界已收敛到同一套分层答案。**对自研 serving 的直接含义：KV 分层不是可选项。**

**6. PD 分离的故障模式已从性能问题转为控制面一致性问题**
SGLang 本周做 transfer backend 与 wire version 协商、KV 发送收归统一 manager；TRT-LLM rc5 修「etcd 心跳延迟导致永久停止路由到活 worker」和「按对端路由选 UCX 接口」。**运维预案需要相应更新**——不再只是调参，而是要处理版本协商、心跳、路由三个控制面状态。

**7. Megatron 正把自己定位为「前沿模型的统一训练/转换后端」，且 RL post-training 被结构性提升**
8 个同构 Bridge PR 同期接入（Kimi K3、DeepSeek-V4、GLM-5.3、MiniMax-M3 等），显示内部有一套模板化模型接入流程；`megatron.training.distillation` 划归 post-training 组 ownership（#9988），MRL 相关 commit 密度为历史最高——RL 正从边缘走向与 pretrain 并列。主干版本号 0.20.1 → 0.22.0 跳跃，需核对 0.21 是否被跳过。

**8. GitHub 生态竞争点已从「谁的 agent 更聪明」转为「谁能供给更高密度的专业能力」**
周榜 TOP10 六席是 skill 包，16 个项目里 8 个是 skill 包或消费方（`last30days-skill` +4,684★、`ffmpeg-skill` +2,675★、`stitch-skills` +2,668★）。Google 占三席做「让 agent 写对前端」，阿里用 `open-code-review`（+1,678★）把内部工程纪律产品化——都不是模型竞赛，而是工程标准化竞赛。**风险：安装第三方 skill 等于交出执行权，必须读源码；`dsh-our-free-model`（9.3 万星）类项目商业模式不成立，存在凭据共享风险。**

---

## 附：本周未验证项（留痕）

- arXiv export API 429 → 训练侧论文覆盖不完整，仅 cs.DC / cs.PL 列表页；cs.LG 下训练系统论文（3D 并行、checkpointing、通信压缩）未覆盖。
- Qwen / Kimi 官方 blog 为 JS 渲染，正文不可读 → 「Qwen3.9 / Qwen4 是否已预告」「K3.1 Pro 之后下一代」两项未核实。
- GitHub REST API 匿名调用 403/429 → 训练侧全量改走 atom feed（可靠但无法获取 issue 讨论），llm_intl 改走 releases 页面 + Newsroom 双源交叉核验。
- `web_search` provider 未配置，全程不可用；llm_cn / github_trending 已用定向抓取替代路径覆盖。
- NCCL 窗口内零提交（最后 2026-11-24，v2.32.7-1），无法判断是发布节奏间隙还是维护节奏变化。
- Anthropic / Meta 确认为**零新增**（已核验官方源，非抓取缺失）。

---

*周报生成时间：2026-12-04 08:00 (Asia/Shanghai)*
*数据源：本周 8/8 方向日报（06:11–07:20，连续第 5 周完整）*
