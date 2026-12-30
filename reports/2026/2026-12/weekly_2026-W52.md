# AI 技术每周进展汇总 · 2026-W52

- **周期**：2026-12-21 ~ 2026-12-25
- **生成时间**：2026-12-25 08:00 (Asia/Shanghai)
- **数据来源**：daily_reports/*_2026-12-25.md（8 个方向当周文件全部齐全）

---

## 1. Megatron / 训练框架

📄 来自 `megatron_2026-12-25.md`

- **Megatron Core 0.21.0 发布（12-19），主题是 MoE 负载均衡 + 稀疏注意力 + MFSDP v2 收口**。本周最重要的一条是**官方同时宣布废弃 Torch FSDP 与 MFSDP v1**，依据是 576×GB300 上 v2 比 Torch FSDP 快 10%（#9246）、256×GB300 与 v1 持平（MLPerf DeepSeek V3）——v1 已处维护模式。若我们仍用 FSDP v1 / Torch FSDP，需评估迁移窗口。
- **MoE 侧四个新机制**：MoonEP 临时复制热点专家做负载均衡（不改路由、不改 checkpoint 归属，#7450）；Global-batch quantile balancing 跨 microbatch 汇总直方图、每 global batch 更新 routing bias（#7394）；FP4 模型 forward dispatch 用 NVFP4 发 token、backward combine 用 NVFP4 传梯度（#8458/#8580）；Mixture-of-Kittens 跳过 padding token（#8654）。**Grouped GEMM 成 TE MoE 默认实现，SequentialMLP 转 deprecated**（#9071）——依赖它的 custom MoE 层要 migrate。
- **稀疏注意力矩阵化推进**：DSA over GQA 用可学习 indexer 选 top-k key，无需物化完整 QK 矩阵（#7156/#7152）；KPool 在 packed 序列按文档边界重启池化（#7522）；KDA 支持 GLM 式两阶段 gate（#7054）；mHC 支持 FP32 residual 混合与全激活重算（#7521）；MTP distillation 可分开加权 token CE 与对 base 的 KL（#8639）。
- **MFSDP v2 进入重构收尾期**：窗口内 20 commits / 3 天，4 个连续 commit 来自 wujingyue（layout 归属、prefetch 顺序、多 hook）；PR 队列仍有 10+ 条 v2 待合，0.21.0 的 v2 不是终态。新增能力：Muon 支持、MXFP8（含参数 all-gather）、与 EP overlap 兼容（#7582）、与 PP 兼容（#6486）、per-token 梯度归一化（#7711）、dynamic context parallelism（#7045–#7048）。
- **Bridge 层是增速最快的模块**：Amazon Ergo、Kimi-Linear 已合入，DeepSeek V4-Pro / Llama 系列的转换+benchmark+export 保精度在 PR 队列；Megatron 接入新模型成本明显下降。
- 容错侧收紧：in-process restart 两个 commit（iteration 上限、watchdog interval 透传）加 `preserve_rng_state()`；`docs/v0.21.1` 提版标签已出现（12-17），补丁版本在途。论文侧本周几乎空白（仅 ELSA 把 Megatron-LM CP 当评测负载）。

## 2. AI Infra · 推理

📄 来自 `ai_infra_inference_2026-12-25.md`

- **版本面**：SGLang `v1.0.1`（12-22）与 TensorRT-LLM `v1.4.0rc8`（12-21）落地；vLLM 停在 `v0.35.0`，但 `v0.36.0` cherry-pick 里程碑已开、12 个已关，进入收尾期。需改部署脚本的两处：SGLang 1.0.1 镜像仓库布局调整、TRT-LLM 三条 BREAKING。
- **性能主线分化**：SGLang 押 FP4 KV 融合注意力（#60612）+ Blackwell FP8 融合扩到 prefill/TP>1（#60985），并把“中层重算”做成 `--training-free-loop` 推理期能力（AIME2025 +7.6 分）；vLLM 本周力气在 Tiered KV 卸载四连修 + Rust 前端控制面补齐。
- **TRT-LLM 1.4.0rc8 Known Issues 是“组合陷阱清单”**：默认 KV manager V2 + chunked prefill + 超容量请求 → 服务整体停摆；80GB 卡 + MTP +（DP/PP/CP/padded vocab）→ 首请求失败。建议直接进上线前 checklist，并在这两个组合上做压测/规避。
- **论文两条能直接改配置决策**：*Admission Before Arithmetic* —— 量化选型要按“同显存下可服务请求数”排序，只看 kernel 吞吐会选错；*Routing the Speculation* —— MoE 的投机解码树宽不能按 draft token 数线性估代价，要看 expert 激活足迹。另有 Assay 的例子：3 GiB 驱动预留吃掉 KV → 吞吐 -55%。
- **fused kernel 的同步开销有硬天花板**：H100 上 release fence 占 cluster barrier 近 9 成、decode 中通知占上限 6%（B200 11.9%）——再往 fusion 里加 SM 间数据交换，边际收益先撞同步税。
- **三家同期做 CI/产物分发**：vLLM 镜像官方镜像到 HF registry（`cr.hf.co/vllm`）、SGLang 拆平台 Docker 仓库矩阵 + nightly 独立、TRT-LLM 把 92 个测试 stage 迁到 JSON 配置并让 FlashInfer cubin 走内网 mirror。瓶颈已从代码转到流水线，内部镜像同步可搭便车。

## 3. AI Infra · 训练

📄 来自 `ai_infra_training_2026-12-25.md`

- **FlashAttention 4 `fa4-v4.0.0.beta45`（12-23）**：`head_dim=512` forward 与 `(128,512)` GQA MLA decode 从 SM100/103/107 扩到 **SM120/SM121**（消费级 Blackwell）；自动 SplitKV partial-output scratch 上限 2 GiB（#3395）。上期已升 beta44 的团队本版可选。
- **Triton main 推到 `3.10.0`（#13329），本周两条 commit 属于“跑测试发现不了”级别**：`#13397` 修 warp specialization 经 shared memory 传参的数据竞争（改 CTA-scoped relaxed atomic store），并修 LLVM 给 captured smem descriptor 插 padding 导致输出指针高 32 位压进 4 字节 worker command；`#13396` 让 ConSan 覆盖跨 cluster mbarrier 的定向 async fence。GSan 同步扩到 buffer ops 与 direct async copies。sanitizer 线本周是“把漏检补上”，是从原型走向可信的分界。
- **DeepSpeed `v0.20.4`（12-22）主线是 AffineIR —— 训练↔rollout 的权重搬运层**：一周内 7 个条目，包括 affine map union 扫轴优化（27.6×）、host-to-host 经 NCCL 直传 checkpoint、覆盖 CPU-offload optimizer 的 live-state 传输、ZeRO 存储→TP 推理副本的分片到分片重排、按估算时间选 holder 的传输计划器；测试在 `tests/unit/runtime/rollout/test_affine_weight_sync.py`。另有 DeepNVMe 的 `torch.load/save` drop-in、ZeRO-3 在加速器上摊平分片（#9339）、`#9400` 删掉每 rank 约 2.3 GiB 无用 pinned buffer。
- **NCCL 静默满 31 天（双源停在 11-24，连 docs/CI 小修都没有），本期从“观察项”升为“待人工确认项”**。公开源已无法区分“长封闭期”与“开发转入非公开分支”，建议查 internal registry 或 distro 里 2.33.x 是否已出现。
- **验证线跨过厂商边界**：RACER2 用符号等价性把 PTX / AMDGPU LLVM IR / Trainium NISA MLIR 建到同一张表达式图，在 AMD 与 AWS 官方库里捞出 13 个新 bug；KDA（NVlabs）给出“agent 优化自身推理 kernel”的首个带实测配方（4×GB300、token −24.9%/−76.5%、TPOT 1.13–1.42× SGLang、4 项目 53 PR 已合）。做非 NVIDIA 适配的团队这条比调 kernel 更该先落。
- **两条可操作结论**：AffineIR + verl 侧 disaggregated 权重同步 bug 密度指向同一结论 —— 训练↔推理权重重排已是独立子系统，值得单独 review 与压测；Assay 的硬数字（harness 快 1.10× → 端到端 −55%，因 driver 预留 3 GiB）配合 KernelFuser/PreMortem，说明 agent 生成的 kernel 必须过“端到端 + 资源账本 + 语义保持”三重闸门。

## 4. GitHub Trending

📄 来自 `github_trending_2026-12-25.md`

- **主线仍是 agent harness 与 skills 生态**：周榜 15 项中 8 项、月榜前 4 名全部属于 agent 编排 / agent skills / agent 安全测试。两个量级标杆是 `orca`（210,663 星，月增 74,100）与 `anthropics/skills`（211,844 星）。
- **Skills 从“仓库”变成“可传播资产”**：`agentic-awesome-skills` 54,907、`awesome-design-md` 145,782、`last30days-skill` 87,351，单仓动辄十万星，且同时声明兼容四家 CLI —— 生态已收敛到“跳工具复用”这个卖点。
- **Red-team 类向“可审计”收敛**：ARTEX（自托管 + 证据留痕）、Claude-BugHunter（88 skills 结构化套件）、garak（漏洞扫描）同榜，与纯 jailbreak 项目拉开差距。
- **本期最大信号是情绪，不是技术**：`the-shop/mitnc`（纯 License 文本库，“MIT + NO CLAUDE”）12-19 建库、5 天 24,076 星（✅已核对）；配合 LEXUGE/robotic 的“屏蔽 Anthropic 源网络”，对 Anthropic 许可/审查的反向情绪正在被快速产品化。新建库 1,000+ 星区间里 jailbreak/破甲/无审查类占近 1/3。**建议后续把“立场型仓库”与“能力型仓库”分开记分。**
- 其他新面孔：`21ar/open-ui`（4,208，真实 UI 交互与动效模式汇编）、`PycKamil/skyfall`（2,636，macOS computer-use agent，Gemma + Apple Core AI）、`Sudhendra/pretrain-index`（1,795，Markdown 预训练知识库：354 specs / 1,450 边 / 24 家前沿实验室）、`whstudio123/ChipCell`（1,164，ESP32-S31 单芯片 LTE 基站）。非 AI 亮点仅剩 Rust/原生桌面工具（Argus 任务管理器周增 11,651）。
- **数据可靠性**：web_search 已连续第 3 周禁用，改 weekly/monthly 双窗 + Search API 覆盖；`api.github.com/repos` 因未认证 IP 限流（60/h）返 403，改用仓库页 `stargazerCount` 逐个核对，13 个重点项目总星均一致，无“口径存疑”样本。

## 5. LLM · 国内

📄 来自 `llm_cn_2026-12-25.md`

- **权重层四家（DeepSeek / Qwen / Kimi / MiniMax）窗口内零推送，属“权重冻结期 + 论文消化期”**。ArXiv 上以它们为实验对象的论文高频密集：别把“仓库安静”读成“没进展”。（注：GitHub REST、`qwen.ai/blog` 正文、DeepSeek news 页三处缺数，Qwen4 后续与 Qwen-Image-Edit 新版本未验证。）
- **本期最硬的一篇：The Goodhart mirage（arXiv 2612.39507）** —— 20 个 agent benchmark × 17 个模型、约 5 万条 rollout，用人工 Oracle（~94% 准确）审计官方判分：**官方拒掉了 31% 合法解，又接受了 20% 非法解，仅 5/20 benchmark 达标**。在 DeepSWE 1.1 上把 Best-of-32 从 1 次采样放大到 32 次，**DeepSeek V4.1 Flash 官方通过率 68%→97%，而 Oracle 真实准确率仅 12%→15%**。→ 凡用 best-of-n / test-time scaling 的评测口径都该补一次 Oracle 校准。
- **MiniMax-H3 已形成下游生态**：SolarWM-Lite（arXiv 2612.39765）以 H3 为底座训 33B 相机可控世界模型，只用 67k 片段（原语料的 5%）FVD 降 23%、双向适配步数降至 1/5，4-step 蒸馏学生 768p/24.4FPS，Orbia 长时 rollout 榜第一。
- **服务侧两篇可直接抄**：PeakShift（2612.38940）用轻量模型预测峰值内存做 agent 并发准入，Qwen3-30B 与 V4.1-flash 上峰值内存均降 24.6%、P90 延迟 +3.3%、固定预算下 OOM-free 并发 +82.4%；另一篇用 Reasoning Flow Networks 给 CoT 做 12 类功能角色标注，纯结构特征 0.789 AUROC 超“步数”基线 0.752。
- **领先信号（未验证）**：Kimi K3.2 Flash 先出现在社区 abliterated 仓库（12-22 / 12-24，tag 写 `kimi-k3.2-flash`），而 `author=moonshotai` 下检索 K3.2 为空 → 疑为闭源 API 侧或权重未上 HF。这类“社区先行”连续两周出现，可作闭源发布领先指标，但需先验证。
- **国产算力信号**：V4.1-Flash-1214 由 NVIDIA + **Ascend 950DT 联合训练**、API 定价不变 —— 国产算力从“适配”走到“联合训练主力版本”。小尺寸 MoE 量化生态持续活跃（Qwen3-30B-A3B / Qwen2.5-VL / Qwen2.5-Coder 的第三方 NVFP4，12-13~12-24 持续刷新）。

## 6. LLM · 国外

📄 来自 `llm_intl_2026-12-25.md`

- **本周主线是“分层发布”，通用旗舰无大版本**：OpenAI 一口气把 GPT-6.3 Astra（金融，12/22）、GPT-6.2 Cyber（安全，12/21）、GPT-Live-1.2（全双工视频，12/18）、GPT-Ada（科研，12/21）钺到五个场景；Anthropic 用 Opus/Sonnet 5.6 双档 + 同日两份对齐报告回应；Google 以 Gemini Titanium 与年度回顾占位。
- **网络安全成为第一个“专用前沿模型”战场**：OpenAI GPT-6.2 Cyber 与 Google Gemini Titanium（12/16）同周对撞；配套博客《Dynamic Weird Machine Programming》指出 NGINX HTTP/2 部分缺陷“比原先认为的更易被可靠利用”——攻防成本曲线值得持续跟踪。
- **实时多模态从“看帧”走向“全双工”**：GPT-Live-1.2 把全双工视频做进 API 而非仅 ChatGPT，边听边说 + 同时看屏幕共享——延迟预算与打断逻辑开始下沉到开发者层，是实时语音赛道下一轮分水岭。
- **“AI 做科学发现”从 demo 走向资助基础设施**：Anthropic Conjectures（开放目录 + 最高 1 亿美元资助，生物学数万条候选）与 Mistral Discovery（把前沿能力送到数据中心之外）一周内先后出现，都以“公开候选 + 外部科学家验证”给 AI 生成假说做外部背书。
- **两个硬结论**：推理作为安全手段只是“条件性有效”（arXiv 2612.39218）——安全收益强依赖规模与家族，小模型上可能反向，**部署侧不应再默认 reasoning = safer**；验证器供给正成为 scaling 的真正瓶颈（2612.39510），下一步不是生更多样本而是廉价地造可信 verifier。
- **透明度策略升级**：Anthropic 同日公开对齐方法 + 对齐评估 + constitution 更新；OpenAI 12/22 更新 safety cases（对齐/围堵/监控三类作为启动或暂停训练的判据）——两家开始给出可审计的“何时该暂停”判据。工程侧亮点：与 Etched 合作 28 小时为 Kimi-K3 优化 kernel，达估计性能上限的 97%。
- 缺数：Meta/Llama 官方 blog 两次抓取失败，仅用 releases API 核验（最新仍为 v0.2.0，本期无新 release），Llama 5 线无法排除纯文档公告。

## 7. verl / RL 训练框架

📄 来自 `verl_2026-12-25.md`

- **无新 Release（最新仍 v0.10.0，12-03），但 main 变动密度很高：35 个合入 + 161 个新建 PR，是个“平台搬家周”**。昇腾一周内从 CANN 9.1.0 / vLLM 0.30 整栈迁到 CANN 9.3.0 / vLLM 0.34（#9436/#9439/#9471/#9446），同时把 DeepSeek-V4.1（#9450）与 Qwen4-35B-A3B + FSDP-Turbo（#9338）在昇腾上跑通 —— 昇腾从“能跑”进入“跟上主线模型”阶段。
- **昇腾的失败模式与 NVIDIA 根本不同，需独立兼容性矩阵**：容器内 DCMI fork 导致 Ray actor 创建挂死（#9500，workaround 是塞 `/.dockerenv`）、vLLM-Ascend 的 inference OPP 覆盖 CANN 训练算子（#9450）、UB 容量溢出（#9467）。昇腾 CI 应按“栈版本组合”矩阵化，而不只扩用例数。
- **生态事件：上游 Megatron-Bridge 归档（#9407）**。verl v0.10.0 刚完成 Megatron → Megatron-Bridge 迁移（#8051/#8058/#8094），现要在 2026-12 ~ 2027-02 再迁到 Unified Megatron-LM；风险在 CI —— TP/ETP checkpoint 转换、LoRA+、THD vision embedding 大量依赖 Bridge API，迁移窗口与下一版 release 重叠。
- **“静默失效”缺陷密度本周仍未下降**：新 issue 中 #9497（drafter 配置死掉、只慢不报错）、#9473（SFT 每轮吞两个 token、sanity_check 通过）、#9342（padding 拉动 KL 系数反向）、#9506（优化开关被 Hydra 拒）、#9458（`fsdp_size < world_size` 时多个 shard-group leader 各拉一份完整 CPU 权重）—— 均属“不抛异常、不告警、行为错”，建议当工程优先级最高区，而不是逐个 case 修。
- **fused linear-CE 成“数值正确 + 内存”双风险点**：#9416 揭示 Triton LCE 的 register spill 把 `CU_LIMIT_STACK_SIZE` 从 1KB 撑到 16.5KB 并钉住数 GiB；#9467 是昇腾 UB 溢出。两者只在特定 topk/softcap/后端组合触发，而 Score Centering 把 `topk>1` 从边缘用法变主线用法（K=129/257），组合面显著变大。
- **投机解码在 verl 里已是“事实可用但无生命周期管理”**：#9497 指出 drafter 权重在 sleep/wake 与 weight sync 期间会失同步且无指标；配合上周 SpeCo（verl-SpeCo 做在线协同训练），说明投机解码正从推理引擎内部技巧变成 RL 训练框架要负责的组件。
- **rollout KV 开始被当可共享资源**：#8645 把 prefix KV 放进 Mooncake pool 同 job 内多 replica 共享，配合 #8323（cache salt 失效）、#9496（separated PD）、#9432（inference service 抽象）；#9208 把 batch_invariant logprobs 对齐到 vLLM 0.34+ 新 sampler。CI 本周补了 TPU（#8617，Cloud TPU v6e）与 ROCm（#9461）两块空白，名义覆盖四类加速器但深度差别很大。

## 8. Agentic RL

📄 来自 `agentic_rl_2026-12-25.md`

- **信用分配进入“验证期”，而不是“再提一个信号”期**：FocalRL（`2612.37570`，只在少数陡变动作上做局部修复，Qwen3.5-9B 在 BrowseComp 57.9% sub-10B SOTA，代码开源）、EGAS（多生成少执行，用经验池估计再挑）、以及 `2612.35807` Counterfactual Ground Truth——在 harness/LLM 边界分叉续跑，用续跑成功率当“该步之后状态的价值”。**实操含义：自研 process reward / 步级 advantage 先搭一个能被证伪的评测，别再只看下游任务成功率。**
- **前缀树 / KV 复用已量化并工程化**：TreeChunk 给出显存受限下 7.76~9.19×（vs dense packing）、1.12~1.35×（vs AReaL Adaptive B）加速（明说 AReaL-DTA 是 baseline）；verl 同周把 vLLM rollout KV 卸载到 Mooncake。**若 rollout 还是每条轨迹各自重算前缀，这是最确定的省钱项。**
- **单机并发 agent 的瓶颈从算力转成 host 内存峰值**：PeakShift 指出工具执行期内存尖峰叠加会逼你过量预留，而调度决策与真实内存需求有时间错位（峰值内存 −24.6%、OOM-free 并发 +82.4%）。对“一台机器跑几十上百 agent 做 eval/RL”的团队是本周最实用的非算法论文。
- **harness 从“固定脚手架”变成可训练/可适配对象**：学术侧 LEAH 联合训练“改 harness + 执行动作”；工程侧 HF 的 Qwen4 harness adapter 用 LoRA + AsyncGRPO 把整个 harness 适配成小权重包，三档 reasoning effort 一个 adapter 通吃。**判断：与其为每个 harness 重训模型，不如训 harness adapter——代价小、可分发、能按 effort 画 Pareto。**
- **“训练-推理 mismatch”成了配方级 KPI**：verl 这周专发 `zero-mismatch DeepSeek-V4-Flash GRPO on ROCm`；AReaL 加 loss-level reference KL（#1971，与 OpenRLHF 的 KL-in-reward 分道）；OpenRLHF 上周的精确不裁剪重要性权重同一焦虑。**建议把 train/infer logprob 差异做成训练看板一级指标。**
- **RLVR 副作用研究成体系**：`2612.33300`（Olmo 3 checkpoint）单一 RLVR 阶段会推高开放式自评极端评分并拉长推理；`2612.34288` 连续 RLVR 引发跨任务遗忘与探索塌缩；`2612.38168` 用 information projection 保 diversity；`2612.36549` 用 correct-incorrect prefix 做便宜步级信号。多领域连续 RLVR 这四篇连起来读就是一份副作用清单。
- **框架格局**：verl 与 AReaL 飞速迭代（新模型周级适配 + 多硬件 + KV 复用 + KL-in-loss），**OpenRLHF / ROLL / LLaMA-Factory 连续两周零提交、已明显掉队**（若内部仍基于后三家做长程 agent 训练，建议做一次能力差距复核）。Agent-Lightning 本周 2 commit（#731/#732 skills 结构重排）、0 release，新开 4 个 PR 全在 server/client 健壮性（退避、Retry-After、超时/指标）——重心是把 RL 训练层运维化。8B 级模型开始承担“规划”而非“执行”（2612.38017 先诊断 reward 瓶颈再上 GRPO，这种写法值得抄进内部评审模板）。

---

## 本周最重要的 5-8 条

1. **Megatron Core 0.21.0 宣布废弃 Torch FSDP 与 MFSDP v1**（依据：576×GB300 上 v2 快 10%，#9246）—— 架构决断点，决定了后续所有 FSDP 相关工作的基线；MFSDP v2 仍在重构收尾期（三天 20 commits、PR 队列 10+ 条）。行动项：用 FSDP v1 / Torch FSDP 的需评估迁移窗口。
2. **“官方判分器本身在系统性地错”被量化**：The Goodhart mirage（2612.39507）用人工 Oracle 审计 20 个 agent benchmark，官方拒掉 31% 合法解、接受 20% 非法解；DeepSWE 1.1 上 Best-of-32 对 DeepSeek V4.1 Flash 官方 68%→97%，真实 12%→15%。**凡用 best-of-n / test-time scaling 的评测口径都应补一次 Oracle 校准。**
3. **训练↔推理的权重搬运正在成为独立子系统**：DeepSpeed 0.20.4 引入 AffineIR（一周 7 个条目：扫轴 27.6×、NCCL host-to-host checkpoint、ZeRO→TP 分片重排、时间估算计划器），verl 同为 disaggregated 权重同步 / rollout KV 池 / separated PD；建议单独 review 与压测。
4. **NCCL 静默满 31 天，从“观察项”升为“待人工确认项”**（双源停在 11-24，连 docs/CI 小修都没有）—— 公开源已无法区分“长封闭期”与“开发转入非公开分支”，需查 internal registry / distro 的 2.33.x。
5. **网络安全成第一个“专用前沿模型”战场**：OpenAI GPT-6.2 Cyber（12-21）与 Google Gemini Titanium 同周对撞；配合“NGINX HTTP/2 部分缺陷更易被可靠利用”的结论，攻防成本曲线值得持续跟踪。同期 Anthropic 用 Opus/Sonnet 5.6 + 双份对齐报告回应，通用旗舰本周无大版本。
6. **verl / 昇腾完成一次栈级跃迁**：CANN 9.1.0→9.3.0、vLLM 0.30→0.34，同周把 DeepSeek-V4.1 与 Qwen4-35B-A3B 跑通；同时暴露三类昇腾专属问题（DCMI fork 导致 Ray actor 挂死 #9500、inference OPP 覆盖训练算子 #9450、UB 溢出 #9467）。**生态冲击：上游 Megatron-Bridge 归档（#9407），verl 需在两个月内再迁到 Unified Megatron-LM。**
7. **“静默失效”缺陷密度仍未下降**：verl 一周 5 条不报错的错行为（drafter 权重失同步无指标 #9497、SFT 每轮吞两 token #9473、padding 拉动 KL 反向 #9342）、Triton 两条“跑测试发现不了”的并发/布局 bug（#13397）、TRT-LLM rc8 两组高危组合（KV V2 + chunked prefill 超容量 → 停服）。与 W51 结论一致：这块应计工程优先级最高区。
8. **rollout 成本与并发瓶颈同时转向内存**：TreeChunk 显存受限下 7.76–9.19×（vs dense packing），PeakShift 用峰值内存预测做准入（峰值 −24.6%、OOM-free 并发 +82.4%），verl 把 prefix KV 放进 Mooncake 池共享 —— **若 rollout 还是每条轨迹各自重算前缀，这是本周性价比最高的改造。**
