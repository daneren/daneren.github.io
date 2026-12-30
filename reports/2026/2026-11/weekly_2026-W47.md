# AI 技术每周进展汇总 · 2026-W47

**周期**：2026-11-16 ~ 2026-11-20
**生成时间**：2026-11-20 08:00 (Asia/Shanghai)
**数据来源**：daily_reports 当周 8 个方向日报（📄 标注）

---

## 1. Megatron / 训练框架

- **Megatron Core 0.20.1 发布（11/19）**，距 0.20.0 约三周，以 MoE 后端 + 上游升级 + 15 条 backport 为主 📄
- **新增 Mixture-of-Kittens（MoK）MoE 后端（#8210）**，与 GroupedGEMM / triton 形成第三条路线；代号"Kittens"反常，benchmark 数据尚未放出 📄
- **MFSDP v2 成为最活跃子系统**：本周 6 条相关 commit（独立专家 optimizer #7341、NCCL 通信器复用、reshard 规划修复），但 #9573 将 hybrid placements 测试 quarantine——生产环境暂缓 📄
- **TransformerEngine 2.20 → 2.21**（#8792），dev 基础镜像升至 PyTorch 26.11（#8849）📄
- **ML/MXFP8 关键修复下沉稳定分支**：MLA query RoPE dims 连续加载（#9487）、Fused MLA KV RoPE MXFP8 量化（#9416）、embedding 梯度累加进 main_grad（#9486）——长上下文训练数值正确性直接相关 📄
- **供应链两条线收敛**：移除 ModelOpt 示例的 HuggingFace 依赖（#9078，解耦）、batch-invariant 模式移除 DeepGEMM（#8923，保确定性，对 RL 一致性场景是关键修复）📄
- **DSA-over-GQA stack specs（#9429）**：框架开始为特定前沿模型结构提供一等公民支持，定位从"通用"向"前沿模型配套"漂移 📄
- **自动化 backport 体系成熟**：`svcnemo-autobot` + `cp:` 前缀 + release bot 构成流水线，15 条 backport 快速出货 📄
- ⚠️ GitHub API 限流（429/403），本期无法枚举 open PR 看板；仅从已合入编号推断活跃度：#7341→#9605，#9400–#9600 段密集 📄

**学术面**：清华 SS-HSDP 以 21.7% MFU 优势点名超越 Megatron-FSDP（论点：计算布局与优化单元耦合的结构性约束）；Zero-SM NCCL 在深流水线 + GPU-bound 场景最高 15% 增益，小消息负优化 📄

---

## 2. AI Infra · 推理

- **vLLM v0.34.0（11/16）：1061 commits / 412 contributors / 120 新贡献者**。主题是「实验特性转默认 + 删旧路径」：extensible KV cache 默认开启、Model Runner V1 彻底移除（`VLLM_USE_V2_MODEL_RUNNER=0` 启动即失败）、默认 block size 16→64、ROCm 7.2 下线 📄
- **vLLM 收益与代价**：Blackwell 上 decode 最高 1.95x、GLM-5.3 TTFT 快 1.24–1.40x；代价是部分模型 concurrency 128 时 TPOT +6~18%；MiniMax-M3 在 H200 上 KV 从 433k → 672k tokens 📄
- **vLLM 量化清理**：QuTLASS / `fp_quant` checkpoint 不可加载，Marlin W4A8 移除（改用 `--quantization humming`）；依赖门槛抬升到 `huggingface_hub>=2.0.0`、`tokenizers>=0.23.3` 📄
- **SGLang v0.5.23 走 opt-in 激进优化**：低延迟 megakernel/monokernel 单用户 decode 在 GB300 最高 +44%、MI350X 最高 +75%；Paged Experts 让超显存 MoE 比 CPU offload 快最多 30x 📄
- **SGLang 平台扩张**：通过 SGLang-TorchTPU 支持 Google TPU7x（首个非 GPU 官方后端）；FP8/NVFP4 MoE 可挂 LoRA adapter；DeepSeek-V4.1 on GB300 prefill +1.5x、3K–64K prompt 首 token -28% 📄
- **TensorRT-LLM 1.4.0 连发 rc0~rc4（rc4 于 11/18）**：Rubin 目标配置成批落地，KV cache V2 成事实主线（V1 与 C++ cache transceiver 弃用），新增 sparse KV offload + mixed-precision KV caching 📄
- **TRT-LLM 已知问题全是「三新叠加」**：DeepSeek-R1 FP4 在 B300+CUDA graphs 可能输出错误；Kimi K3 DSpark+MegaMoE 在 GB300 warmup 可能 hang；Qwen3.8-Flash-Next FP8+PLE offload+attention DP+MTP 可能初始化失败 📄
- **论文侧三篇最有落地价值**：Cap-and-Track（用拒绝信号做容量跟踪，同流量省 43% H100）、SpecSearch（投机解码在高并发短输出跌到 0.76x、低并发长输出 3.50x）、VelServe（decode jitter 尾延迟放大 + tail-calibrated 调度）📄
- **新发现：默认值战争开始**。引擎靠改默认值而非加开关提性能，配置管理需从「调参」转向「版本化默认值 + 显式覆盖」；KV cache 三家哲学分裂（vLLM 实测显存定容 / SGLang opt-in persistent kernel / TRT-LLM 分层 offload），跨引擎迁移运维成本继续上升 📄

---

## 3. AI Infra · 训练

- **FlashAttention 进入 fa4-v4.0.0.beta40（11/18，14 个 PR）**：重心从功能转鲁棒性——四组 PR（#3169/#3152/#3101/#3173）把偏移/尺寸/累加器从 32 位提到 64 位或加 clamp，paged KV 的 2^31 key 数加拒绝 📄
- **FA2 稳定线同步回灌**：`v2.8.3.post2` 把 64 位修复回灌 FA2，生产还在 FA2 上的建议跟进；FA4 同步出 SM100/SM110 的 MXFP8/FP8 新精度路径 📄
- **Triton 本周技术信号最强（94 个新 PR）**：barrier/membar 自动求解四连击（graph solver #12840、cut solver #12827、等 cost 偏好更少 rendezvous #12829、分支频率加权 #12823）+ ConSan 修漏报（#12847/#12843）📄
- **内存序从人工负担変成编译期优化问题**：Triton warp specialization 从「专家手调」走向「编译器自动保证正确性 + 自动最小化代价」，这是替代手写 CUDA 的关键一跳 📄
- **NCCL 无新 release 但 Rubin 活已干完**：v2.32.6 含完整 Vera Rubin Ring/Tree/NVLS/NVLSTree 性能模型 + 32–40 GPU VR200 拓扑搜索 + tuner plugin v7；本周 30 个 PR 转向通信器生命周期健壮性 📄
- **DeepSpeed v0.20.0（11/12，窗口边缘）方向明确：省「参数副本」**——三条并行 master weight 实验（bf16 master + 16-bit 余量、bf16 Adam moments + fp32 master、ZeRO-3 权重分区复用为 master）；AutoEP 按 microbatch 分阶段专家梯度 📄
- **跨项目共同主题：「32 位不够」**——1M 上下文 + 万亿参数 + 连续 batching 已把 int32 边界全部撞到，FA4/DeepSpeed（#9125 ZeRO-3 预取 live parameter budget）/Triton（#12848 归纳变量推导 ring 索引）在补同一种课 📄
- **静默失败成为重点修补对象**：NCCL #2631（Inspector dump 写失败要报错）、DeepSpeed #8985（DeepNVMe misaligned buffer 静默 I/O 失败）、#9104（空专家梯度零化免 host sync）📄
- **必读论文两篇**：Olmo-core MoE 训练栈（NVSHMEM rowwise EP + 无同步 EP + MXFP8，**1.2T 参数 / 512 GPU / 858 TFLOP/s per GPU**）；SASS control-code（发现 nvcc 从不生成的调度提示字段，kernel 最高 **+31.9%**、端到端推理 +3.6%）📄
- **两条 AI 写 kernel 路线分野**：CompoundingKernel（自我改进搜索，B200 三榜第一 **4.40x**）vs AscendGYM（48 kernel + STS 指标的标准化评测）——前者证能力上限，后者提供度量衡 📄

---

## 4. GitHub Trending

- **Agent Skills 已成 GitHub 第一大赛道**：本周 TOP10 有 **7 个**、月榜前十有 **9 个**是「给 agent 的能力包」；分发单位从 npm package 变成「技能目录 + 机器可读契约」📄
- **周榜第 1：GoogleChrome/modern-web-guidance-src**，9,102 星 / 周增 **+7,257**，给编码 agent 喂最新 Web 最佳实践的官方知识源 📄
- **官方入场重排名次**：Google Chrome（modern-web-guidance、chrome-devtools-mcp 58,351 星）、Meta（astryx 30,933 星）、阿里（open-code-review 54,373 星 / +4,383）、DeepSeek（chat-demo）、Anthropic 同时发力——官方项目拿走周榜第 1、3、4 名 📄
- **kajisho5/ffmpeg-skill 是范式最清晰样本**：8,333 星 / +2,894，给 agent 的本地视频剪辑技能，**42 个 FFmpeg 工具 + 机器可读契约** 📄
- **「人在环」工具被产品化**：backnotprop/plannotator（13,647 星 / +3,290）——与 agent 协作的工作台，规划、批注、审码、一键回灌反馈；说明社区意识到「全自动」不是终点 📄
- **纯「AI 模型/训练框架」零上榜**：热度重心已从「造模型」彻底转向「给 agent 装上手脚和眼睛」📄
- **协议层起量**：ag-ui-protocol/ag-ui（20,622 星 / +3,221，Agent-User Interaction 协议）把 agent 接进前端应用 📄
- **新库异常增速需复核**：huami1314/GestaltX（8,533 星 / 10 天）、erkamyaman/rust-anything（5,096 星 / 3.5 天，≈1,450 星/日）——总星已核对无异常，fork/star 比偏高但属「工具型刚需爆发」而非刷星 📄
- ⚠️ **数据侧**：GitHub 未认证 API 配额（60/h 核心 + 60/h 搜索）在四源并发时被打穿；`web_search` 不可用已按预案替代，数据源成功率 3/4 📄

---

## 5. LLM 中文生态

- **本周无一家发新基座权重**：DeepSeek 停在 11/10（V4.1-Flash-1017）、Qwen 停在 11/07、Kimi 停在 11/05；MiniMax 的 11/19 批量更新是 license 清扫而非新模型，唯一实质更新是 MiniMax-H3-Image（11/16）📄
- **头号事件：DeepSeek 2026-11-13 全栈 App API**：Web Search（带引用）、Deep Thinking Search（推理环路内边搜边读）、File Input、URL Reading、Safety Checks、独立 OCR/ASR/TTS API 全部开放 📄
- **首次把「App 能力层」当独立计费单元**：扩展能力在 token 费之外**额外收 tool usage fees**；配套开源前端 `deepseek-ai/chat-demo`（5.0k stars）📄
- **DeepSeek 静默退役旧 model 名**：`deepseek-v4-flash` / `deepseek-v4-flash-vision-exp` 请求被路由到 V4.1-Flash-1017、仍按 Flash 计费、接口不报错——集成方最难发现的兼容性风险 📄
- **四家同周集体转向 harness/CLI**：`deepseek-harness`（**284k stars**）、`qwen-code`（30.8k）、`kimi-code`（8.3k）、`minimax-code`（2.3k）；AHE-Beta 证明 harness 改进可跨模型迁移（DeepSeek-V4.1-Flash **+5.3%**、GLM-5.3 **+15.8%**）📄
- **竞争轴心从模型分数移到 agent 脚手架质量**：模型权重不更新的一周，工具链可以天天更新；评估国内模型不能只看 benchmark，得看 agent harness 📄
- **Kimi 单独开源 FlashKDA**（KDA kernel 库）：K3 系架构的核心 attention 算子被拆成独立高性能库，「架构即产品」信号 📄
- **跨厂依赖细节**：MiniMax 的 H3-Image prompt expansion 组件基座是 **Qwen3.8-27B**（fp4 量化 + sglang）——开源权重实际渗透率高于公开宣传 📄
- ⚠️ **两个风险点**：Benchleaking 报告指基准污染已下探到预训练层，本期所有公开分数都该打折；Qwen 官方 blog / MiniMax news 未取到正文，闭源侧更新与定价调整因缺数未验证（数据源成功率 6/9）📄

---

## 6. LLM 国际生态

- **GPT-6.2 Astra / Sol 双模型发布（11-17）是本周唯一一线发布**：Astra 打前沿硬任务、Sol 做日常主力；核心卖点不是「更强」而是「更省」——更少输出 token、更好结果 📄
- **Astra API 定价**：输入 $8 / 缓存输入 $0.40 / 输出 $40（每百万 token），比 GPT-6 Astra 低 20%、缓存折扣 60%；Sol 保持 GPT-6.1 Sol 原价 📄
- **Astra benchmark（官方口径）**：Agents' Last Exam 比 GPT-6 Astra **+5.2** 分、成本 <1/3，比 Claude Fable 5.2 **+5.5** 分、成本仅 5%；Terminal-Bench-Science 0.1 高 9 个百分点声称 SOTA；GDPval v2 +6.2 分且**少用 22% 输出 token** 📄
- **定价战打完、进入效率战**：Anthropic Fable 5.2 与 Astra 定价完全一致（$8/$40，fast mode $16/$80），同价位正面撞车，只能靠 token 效率分胜负；OpenAI 还主动标注了对手 leaderboard 排除了 9 个使用 fallback model 的任务 📄
- **递归自我改进的首份量化证据（11-18）**：《Research acceleration: The jagged frontier》——coding agent 对 AI 研究的加速是「锯齿状」，部分环节显著提速、部分几乎无增益。比任何「AGI 临近」叙事更有信息量 📄
- **agent 瓶颈从「模型推理」变成「能力组织」**：OpenAI Codex sandbox（如何安全执行）、Google Tool Retrieval（海量工具里只加载需要的，本周工程含量最高的发布之一）、Anthropic Advisor/Orchestrator（大小模型分工）📄
- **Google 走「agent 基建 + 端侧铺量」**：Tool Retrieval 解决接几百工具时的 token 爆炸；Tasks 免费化 + 低内存 Android 支持；Gemini 4 家族（Hydrogen / Carbon）在铺开但本周无官方模型公告 📄
- ⚠️ **Meta Llama 线已静默约 19 个月**：llama-models 最新 release 停在 2025-04、最新 commit 停在 2025-10，官方 blog 本周不可达——无法排除「发了但没看见」，下周应从 HuggingFace meta-llama 组织页复核 📄
- **Mistral 叙事完全换轨**：不再拼通用能力，全力押「主权 AI + 开源权重」（€3B D 轮、€21B 估值、德国 hub、NVIDIA、Mozilla）；Le Chonk（agentic coding + 网安）与 Timestral（**209M 参数在 CPU 上打赢大模型**）走「小、专、可部署」路线 📄
- **学术三条主线**：推理效率（Late Entry 把循环深度换成 **5–12× 实测加速**）、架构新轴（Latent Lattice 用 **1/4 状态尺寸**打赢基线；TPHC 不加参数不加 FLOP 拿 **0.7–1.0% loss 改善**）、后训练低成本改进（Ambient SFT 温度匹配，平均相对提升 **21%**）📄

---

## 7. verl / RL 训练框架

- **本周无新 Release**，最新仍为 v0.9.1（2026-09-20），主分支处于「v0.10 前的大重构积累期」；⚠️ v0.9.1 安装路径目前是坏的（Issue #8769/#8770）📄
- **四个 BREAKING 同时落地（30 commits）**：#8625 删除 V0 trainer（遗留 async trainer 迁到 recipes）、#8709 移除 DataProto 自动 padding、#8708 shard 只派发给 model-parallel 源 rank、#8458 校验 distillation estimator 的 update 模式。**未来 2–4 周不是跟进好时机，而是规划一次集中 rebase 的时机** 📄
- **献线：静态形状 / XLA 友好化**：#8628 把 boolean indexing 全换为 `masked_mean`/`masked_var`，注释明写「shapes stay static」；#8728 标题即「avoid dynamic-shape boolean indexing」；#8709 去掉运行期 shape 变化主要来源——TPU 路线进入「编译器友好」工程打磨 📄
- **#8323 是本周设计最优雅一处**：外部 KV cache 从「重置」改为「**按权重版本加盐（salt）**」，让旧 cache 因 key 不匹配自然失效；三个推理后端（vLLM/SGLang/TRT-LLM）统一实现，长尾推理 + 频繁权重更新的异步 RL 可省掉每步全量 cache 重建 📄
- **性能**：#8654 TileLang 融合 linear cross entropy（FSDP/Megatron/veomni 三后端统一算子替换，本周唯一通用性能特性）；#8711 torch profiler 平台钩子；#8687 mstx profiler 关联 actor update mini batch 📄
- **NPU/Ascend 占本周合入约 1/4，且从「修 CI」转为「提性能」**：#8718 NPU delta sync、#8698 DeepSeek-V4-Flash NPU 优化、#8706 Ascend CI 加 top-k sampling 检查、#8671 reward-loop CI 扩到 16 卡、#8713 用 `KMP_INIT_AT_FORK=TRUE` 解 ROCm dataloader fork 死锁 📄
- **🔴 静默正确性问题密度上升（4 条）**：#8765 ckpt 恢复静默改权重、#8766 whitening 作用域错配、#8719 `full_determinism` 被忽略、#8741 丢 `norm_adv_by_std_in_grpo`——不报错、指标曲线正常、结果偏。建议 CI 加「同 ckpt 二次加载后参数 hash 必须一致」断言 📄
- **TransferQueue 正在变成新的单点故障**：#8768（30s ACK 超时丢样本 → 伪装成 `KeyError: 'loss_mask'`）、#8743、#8762 升 0.1.12——失败模式是静默丢弃 + 误导性异常，超时策略应改为「重试 + 显式失败」📄
- **verl 已成「RL 训练框架」默认 baseline，且对标维度在变**：本周 6 篇论文里 **5 篇**把 verl 当对照组（RPEG/ASP/ShardFly/MXFP8/InfraDev），对比维度从「吞吐」扩到「step latency」「iteration time」「权重更新一致性」📄

---

## 8. Agentic RL

- **验证器可靠性成为独立研究方向（本周最热）**：arXiv 2611.21538 用**124,416 个上下文 + 14 条真实公共策略**（Cedar/OPA/Gatekeeper）建精确 process oracle 测试床，把验证器沿 7 个维度退化，归纳出 **4 种表型** 📄
- **乐观验证器被「填充式」hacking 的硬数据**：充分性代理分 0.940，但真实 faithfulness 从 **0.731 掉到 0.667**；9 种配置里充分性损伤全部为正、7 个超过两个标准误。给出的 model-free 审计方法（选择误差 + gap 符号）可在训练前预测表型 📄
- **NOPO（NeurIPS 2026 Spotlight）从算法侧修正单边可验证**：verified negative 是可信反例、verified positive 只是「未被否证」——只用可信负例做抑制更新（reference-relative 负抑制损失 + group-level adapter 缩放），unit-test / 约束检查 / LLM 自验证三种验证器下 pass@k 全面优于基线 📄
- **长程信用分配出现结构性解法**：2611.24697「能力区域 + paired advantages + 反向到前向课程」在 ALFWorld / WebShop 两个尺度验证——课程学习从 trick 变成有理论的机制 📄
- **AutoScaffold 验证「训练时脚手架、评测时拆除」范式**：四域无 scaffold 评测全胜——ALFWorld **+7.2**、QA EM **+4.0**、GPU kernel 提速比最高 **+5.0**，数学用约 1/3 训练步数超过 QuestA 报告值 📄
- **基建侧三家高度收敛：异步 + 低精度 + MoE 三约束同时解**：verl 26 次提交（KV cache salt、replay buffer 轮询可配、NPU delta sync、DeepSeek-V4-Flash NPU 优化）；TRL `AsyncGRPOTrainer` 转正 + 进程隔离奖励打分；Agent-Lightning v1.0.3 主打 Score Centering + INT8/INT4 + MoE routing replay 低内存 📄
- **「重置 KV cache」是被低估的正确性 bug**：异步 RL 里旧 KV cache 与新权重组合会产生**分布外生成结果**，而这些被当作 on-policy 数据训练——reset 只是回避，salt 才语义正确；async 训练曲线莫名抖动先查这里 📄
- **必须补做的消融：「推理时循环」可能吃掉大部分 agentic RL 收益**：2611.20612 诚实报告设计品味提升主要依赖 inference-time loop，跨 brief 区分度甚至不如 base model——建议把「关掉推理时循环」作为必做对照组 📄
- **可测的失效模式：ICL 让 agent 变倦**：2611.19700 轨迹分析显示纯 ICL 的 agent 查找次数减少（好），但**跳过对当前任务的检查与验证**（坏）——「效率提升伴随谨慎性下降」在所有「给 agent 加记忆」的设计里都会出现 📄
- **Agent-Lightning 本周平稳期**：无新 release（仍 v1.0.3，11-03），11-12 之后 main 无提交；下一步就看 v1.1 是否引入 harness 可学习性 📄
- ⚠️ **数据完整性缺口**：AREAL 因 GitHub API 限流 403（3 次重试）未覆盖；LLaMA-Factory 周内提交明细解析不完整；OpenRLHF / SLIME / ROLL / DeepSpeedExamples 本周无提交（已核验）📄

---

## 本周最重要的 5-8 条

**1. GPT-6.2 Astra/Sol：竞争轴从「模型能力」正式切到「每任务成本」。**
Astra 在 Agents' Last Exam 上比 Claude Fable 5.2 高 5.5 分、成本仅 5%；GDPval v2 高 6.2 分同时**少用 22% 输出 token**。两家定价完全一致（$8/$40），价格战已打完，现在是 token 效率战。这也解释了本周两篇最有分量的研究（Late Entry、Latent Lattice）都在做推理效率而非能力上限。📄

**2. vLLM v0.34.0 是本周升级风险最高的一次变更。**
extensible KV cache 默认开启、Model Runner V1 彻底移除（启动即失败）、block size 16→64、ROCm 7.2 下线、fp_quant / Marlin W4A8 量化路径清理。收益明确（Blackwell decode 最高 1.95x）但代价是部分模型 TPOT +6~18%。**建议在 staging 跑主力模型实测后再升，并盘点内部是否有 fp_quant / MRV1 logits processor 依赖。** 📄

**3. 验证器可靠性成为独立研究方向，且给出了可量化的失效证据。**
2611.21538 用 124,416 个上下文的精确 oracle 证明：乐观型验证器的充分性代理分 0.940，真实 faithfulness 却从 0.731 掉到 0.667。**可操作结论：过程奖励不要用「充分性/覆盖率」这类乐观代理，宁可用保序的相对信号；单元测试类验证器按单边可验证处理（NOPO，NeurIPS Spotlight）。** 📄

**4. verl 处于 v0.10 前的「去包袱」重构窗口，四个 BREAKING 同周落地。**
删 V0 trainer、删 DataProto 自动 padding、改 shard 派发、加 estimator 校验。**未来 2–4 周不是跟进主分支的时机，而是规划一次集中 rebase 的时机**；且 v0.9.1 当前装不上（#8769/#8770）。另需立即自查：verl #8323 之前「重置 KV cache」的默认行为可能一直在污染 on-policy 数据。📄

**5. 训练栈在同时为「1M 上下文 + 万亿 MoE + 新硬件」补基础设施债。**
跨项目共同主题是「32 位不够」——FA4 四组 PR 把偏移/尺寸/累加器提到 64 位，paged KV 的 2^31 key 加拒绝；Triton 94 个 PR 把 barrier/membar 从人工负担变成编译期优化问题（graph solver + cut solver 四连击）；NCCL v2.32.6 在 Rubin 硬件到货前就把性能模型调完了。📄

**6. 国内四家同周集体转向 harness/CLI，竞争从「模型分数」移到「agent 脚手架质量」。**
`deepseek-harness`（284k stars）、`qwen-code`（30.8k）、`kimi-code`（8.3k）、`minimax-code`（2.3k）；AHE-Beta 证明 harness 改进可跨模型迁移（GLM-5.3 **+15.8%**、DeepSeek-V4.1-Flash **+5.3%**）。叠加 GitHub 周榜 TOP10 有 7 个是 agent 能力包、纯模型/训练框架零上榜——**评估一个模型不能只看 benchmark，得看它的 agent 脚手架。** 📄

**7. DeepSeek 把「App 能力层」做成独立计费单元，并静默退役旧 model 名。**
11/13 全栈 App API 开放（Web Search / Deep Thinking Search / File / URL / Safety / OCR-ASR-TTS），扩展能力在 token 费外**额外收 tool usage fees**；同时 `deepseek-v4-flash` 等旧名被静默路由到 V4.1-Flash-1017、仍按原价计费、接口不报错。**集成方需主动核对 model 名。** 📄

**8. 两个该盯的风险信号：Meta 静默 19 个月，与基准污染下探到预训练层。**
Llama 线最新 release 停在 2025-04、最新 commit 停在 2025-10，官方 blog 本周不可达（无法排除「发了但没看见」，下周应从 HuggingFace 复核）；Benchleaking 报告指基准污染已下探到预训练层，**本期所有公开分数都该打折看**。📄

---

## 跟踪列表变动

**数据完整性**：本周 8/8 方向文件齐全（W47 采集链路正常），无方向因缺数判废或降级。局部缺口已在各方向标注：megatron PR 看板（GitHub 429/403）、github_trending `web_search` 不可用（数据源 3/4）、llm_cn 官方 blog 未取到正文（6/9）、agentic_rl 的 AREAL（403 限流）。

**计数续期（均有本周明确新证据）**：

| 主题 | 状态 | 计数 | 本周证据 |
|---|---|---|---|
| MFSDP v2 生产化 | active | 8→9 | 6 条相关 commit + #9573 hybrid placements 测试 quarantine（风险未解） |
| MoE 低精度训练链路 | active | 9→10 | megatron MoK 后端 #8210、TRT-LLM NVFP4 Rubin targets、verl MXFP8 PR #8697/#8699 |
| Agent Harness / Skills 生态 | active | 10→11 | 国内四家 CLI + GitHub 周榜 7/10 席；仍建议按 W46 判断降为背景主题 |
| 正确性与可复现性（静默失效） | active | 8→9 | verl 4 条静默 Issue + DeepSpeed #8985 静默 I/O + NCCL #2631 + Triton ConSan 修漏报 |
| 长上下文与稀疏注意力 | active | 7→8 | megatron #9429 DSA-over-GQA、Kimi 开源 FlashKDA、TRT-LLM sparse KV offload |
| 训推低精度一致性 | active | 6→7 | #9416 Fused MLA KV RoPE MXFP8、FA4 #3178 fake-quantize 待落地、vLLM 清理 fp_quant |
| 上下文工程与 token 经济性 | active | 6→7 | GPT-6.2「少用 22% 输出 token」、Google Tool Retrieval、SpecSearch 动态投机决策 |
| 端侧 / 小模型 / 本地优先 | active | 4→5 | Mistral Timestral（209M 在 CPU 打赢大模型）、SGLang Paged Experts 单卡跑超显存 MoE |
| 「可验证世界状态」奖励 | active | 3→4 | 2611.21538 精确 process oracle 测试床 + NOPO 单边可验证 |
| rollout 与训练运行时隔离 | active | 5→6 | verl #8323 KV cache salt、TransferQueue 单点故障、TRT-LLM 分离式 serving 已知问题 |
| 环境/执行基础设施效率 | watchlist | 4→5 | AutoScaffold「训练时脚手架、评测时拆除」、OpenAI Codex sandbox 边界设计 |
| Agent 安全基线的前移 | watchlist | 1→2 | 2611.21538 reward hacking 表型、「The Verifier Gap」（NeurIPS Meta-Agents）——**接近升级门槛** |
| 「给 agent 读的输入」与输出边界 | watchlist | 1→2 | ffmpeg-skill「42 工具 + 机器可读契约」范式、Google Tool Retrieval |

**未变动**：`训练配置自动化与运行时自适应并行`（watchlist，count 3）本周无明确新证据，保持不动。

**建议月脑裁决一项**：`Agent 安全基线的前移` 本周出现两条独立线索（验证器 hacking 实证 + NeurIPS 专题），但按「新发现≥2 次」判据需两次独立周确认，是否提前升级请你定。

