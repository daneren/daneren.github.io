# AI 技术每周进展汇总 — 2026 年第 44 周（W44）

**周期**：2026-10-24 ~ 2026-10-30
**数据基准日**：2026-10-30（周五）

---

> ## ⚠️ 数据可用性告警（先读这段）
>
> 本周 8 个方向中**仅 3 个产出成功**（ai_infra_training / verl / agentic_rl），**5 个方向文件缺失**：megatron、ai_infra_inference、github_trending、llm_cn、llm_intl。
> 缺失方向最后一次成功产出日均为 **2026-10-16**（已连续两周无有效采集，W43 全缺、W44 缺 5/8）。
>
> **判定：采集链路部分故障，而非「本周无技术进展」。**
> 本期周报**不可用于完整技术判断**——尤其无法评估 Megatron 核心、推理侧与中外大模型发布动态。请先修复采集任务（详见文末「数据链路告警」）。
> 有数据的 3 个方向（AI Infra 训练 / verl / Agentic RL）内容完整，可直接使用。

---

## 数据源状态总览

| 方向 | 状态 | 文件 | 最后成功 |
|---|---|---|---|
| Megatron | ❌ 缺失 | megatron_2026-10-30.md | 2026-10-16 |
| AI Infra 推理 | ❌ 缺失 | ai_infra_inference_2026-10-30.md | 2026-10-16 |
| AI Infra 训练 | ✅ 成功 | ai_infra_training_2026-10-30.md（08:11, 13KB） | 2026-10-30 |
| GitHub Trending | ❌ 缺失 | github_trending_2026-10-30.md | 2026-10-16 |
| 大模型国内 | ❌ 缺失 | llm_cn_2026-10-30.md | 2026-10-16 |
| 大模型国际 | ❌ 缺失 | llm_intl_2026-10-30.md | 2026-10-16 |
| verl | ✅ 成功 | verl_2026-10-30.md（08:13, 16KB） | 2026-10-30 |
| Agentic RL | ✅ 成功 | agentic_rl_2026-10-30.md（08:23, 22KB） | 2026-10-30 |

---

## 1. Megatron / 大规模训练框架　⚠️

- **本周缺失**：无 `megatron_2026-10-30.md`，且无 2026-10-23 文件（已连续两周）。最后可用数据 2026-10-16。
- 因缺文件，**本方向不得据此判废或降级**；跟踪列表中 MFSDP v2 等条目按「无证据，不动」处理。

## 2. AI Infra — 推理　⚠️

- **本周缺失**：无 `ai_infra_inference_2026-10-30.md`。最后可用数据 2026-10-16。
- 推理侧（vLLM / SGLang / TensorRT-LLM 等）本周无独立采集，下文推理相关内容仅来自 verl/Agentic RL 的交叉片段（如 `#8362` SGLang logprobs_mode 被忽略），**覆盖不完整**。

## 3. AI Infra — 训练

本周是**版本周**：Triton 3.9.0（10-27）、DeepSpeed v0.19.9（10-29）、FlashAttention fa4-beta37（10-28）三线齐发；NCCL 连续两周无动作。📄 来自 ai_infra_training 周报

- **正确性修复压过性能优化**：FA4 beta37 七条变更中六条属「未使用/越界数据污染输出」类修复——前向 NaN、后向 dQ、SM90/SM100 双路径、ragged descriptor；Triton 亦集中修 Multi-CTA 同步、非对齐 TMA、E8M0 解码等**静默错数**问题。此类 bug 在 varlen / KV cache / MoE 场景最易触发。📄
- **Triton 3.9.0 补齐原子访存原语**：`atomic_load` / `atomic_store`（默认 acquire/release）+ `atomic_poll`（带超时等值等待），覆盖此前必须写 inline PTX 才能表达的语义，自研 all-gather、流水线同步类 kernel 可直接迁移。另有 `#12538` 修「inactive gather 行被当作非零输入」。📄
- **DeepSpeed 重心转向 MoE 专家并行 + RL 后训练**：`#8838` 新增 vocab-parallel logprobs / entropy / KL 三个 kernel（PPO/GRPO 在 vocab 并行下的必备算子）；AutoEP 融合 kernel、ZeRO-3 下分区组顺序一致性同向推进。📄
- **NCCL 静默期 = 下一个大版本信号**：v2.32.3 已含 sm107、CX9 rail/plane 检测、MPS+MoLpart 等 Rubin 初版支持，但明确声明「不含 Rubin 性能调优，下版本补齐」。📄
- **论文侧出现成对工作**：JustGoal（AI 生成 kernel 超过专家）+ InfraDev（如何评估 agent 开发 AI infra），方向已从「能不能做」进入「怎么可信验证」。📄

## 4. GitHub Trending　⚠️

- **本周缺失**：无 `github_trending_2026-10-30.md`。最后可用数据 2026-10-16。
- 无法给出本周热门仓库榜单；相关生态信号仅可从 agentic_rl 的仓库活跃度段落间接推断（见第 8 节）。

## 5. 中文大模型动态（llm_cn）　⚠️

- **本周缺失**：无 `llm_cn_2026-10-30.md`。最后可用数据 2026-10-16。
- ⚠️ 本周恰有重要发布窗口（如 Agentic RL 侧记录的 Mistral Large 4 / Qwen3.5 生态推进），**中文厂商动态无法在本期确认**，需修复采集后补查。

## 6. 海外大模型动态（llm_intl）　⚠️

- **本周缺失**：无 `llm_intl_2026-10-30.md`。最后可用数据 2026-10-16。
- 已知两条海外发布仅来自 Agentic RL 方向的旁证：**Mistral Large 4（Le Chonk）10-29 发布，1T/A52B 开源权重**；ThinkingBox-Training（Microsoft × Hugging Face，10-22）。非 llm_intl 正式采集，仅作线索。

## 7. verl / RL 训练框架

本周未发版（连续 5 周无 tag），但主干合并 **22 个 PR**、新建 **15 个 Issue（含 4 个 RFC）**。📄 来自 verl 周报

- **硬件后端补齐竞赛**：约 14/22 个 PR 属此类。NPU/Ascend 910B 上的 DeepSeek-V4-Flash（`#8251`）、TPU v7x 上的 Qwen3.5-35B-A3B（`#8382`，GSM8K 55%→96%）、ROCm 上的 DeepSeek-V4 VeOmni（`#8371`）。`verl-hardware-plugin` 外置插件化是关键设计——新后端「No changes to verl Python code」。📄
- **Qwen3.5 成为一等公民**：一周内 FSDP（`#8400`）、TPU v7x（`#8382`）、Megatron（v0.9.1 已含）、NPU（`#8251` 顺带验证 35B）四条后端路径同时补齐。📄
- **权重同步 = 异步 RL 第一瓶颈**：`#8397` 单条修复省 5–14 s/次同步；`#8315` 引入 rl-insight 按阶段追踪 weight-sync；`#8352` 重构 LoRA bucket staging。论文侧给出 7 条权同步不变量，其中 5 次失败是静默的。📄
- **正确性债务集中显形（四条都会让 A/B 结论反向）**：`#8406` GMPO 忽略零 IS 权重、`#8362` SGLang 忽略 logprobs_mode、`#8376` logprob 舍入为 0、`#8367` agent 场景 outcome score 被丢弃。📄
- **DeepSeek-V4 支持进入攻坚期**：`#8251`/`#8371`/`#8381`/`#8361` 四条线索均指向 V4；`#8251` 的「两维相等导致双重转置」是典型静默精度 bug 范式。MXFP4 专家 + `deep_gemm` 冲突待解。📄

## 8. Agentic RL

- **TRL v1.17.0（10-29）为本周最重框架发布，带破坏性变更**：支持 Mistral Large 4 单节点 1T LoRA、重要性采样无偏化、score centering 转默认。⚠️ 若用 vLLM 且开启 importance sampling correction，必须显式设 `top_k`，否则 `GRPOConfig` 直接抛错（旧版则静默偏置）。📄 来自 agentic_rl 周报
- **异步 RL 数值正确性的集体清算**：理论侧 `2610.34044` 给出 sampler mismatch 的**熵符号律**；工程侧 TRL v1.17 候选集归一化、Agent-Lightning `#651`/`#662`、verl FSDP-Turbo 与 barrier 修复在同一周处理同一根因。📄
- **可验证「世界状态」奖励打开了新的奖励面**：Microsoft × Hugging Face 的 ThinkingBox-Training（10-22）用数据库状态 diff 做 reward，Qwen3.8-27B 在 50 步 GRPO 内把「20 次全对」任务数从 **38 提升到 107**。数据瓶颈从「标注答案」变成「构造可 diff 的环境」，后者可自动化生成。📄
- **全失败样本是 RLVR 吞吐的隐形税**：`2610.36849`（全失败时 GRPO/RLOO 梯度塌为 0）+ TRL `#7609`（AsyncGRPO 过滤零 advantage 组）指向同一事实，建议统计「零 advantage 组占比」。📄
- **硬件多平台化提速**：AReaL 一周内补上 Intel XPU 与 AMD ROCm，文档主推切到华为 Ascend；verl 把 Ascend nightly 迁到 800i runner。国产/非 NVIDIA 卡正从「能跑」走向「有 CI」。📄
- **Agent-Lightning 进入可靠性打磨期**：本周 10 个 PR 中 7 个是 fix，集中修静默失败与数值精度，Issue↔PR 一一对应且 1~2 天内响应；方向性动作是 `#654` 的 AGL-SKILL 技术报告（把「优化 agent」本身 skill 化）。📄

---

## 本周最重要的 5-8 条

1. **静默正确性缺陷是本周最硬的一条主线，且已被三个方向独立交叉验证。** verl 一周内暴露四条会让 A/B 实验结论**反向**的缺陷：`#8406` GMPO 忽略零 IS 权重、`#8362` SGLang 忽略 logprobs_mode、`#8376` logprob 舍入为 0、`#8367` agent 场景 outcome score 被丢弃；AI Infra 训练侧独立得出同构结论（FA4 beta37 七条变更中六条是「未使用/越界数据污染输出」类修复）；Agentic RL 侧 `2610.34044` 给出 sampler mismatch 的熵符号律。**行动：把 logprob mismatch 指标接入训练监控告警，不要只信 loss 曲线。** 📄

2. **Triton 3.9.0 + DeepSpeed v0.19.9 + FlashAttention fa4-beta37 三线齐发（本周是版本周）。** 对自研栈最直接可用的能力是 Triton 新增的 `atomic_load`/`atomic_store`/`atomic_poll` 原子原语（默认 acquire/release + 带超时等值等待），可替代相当一部分 inline PTX；DeepSpeed `#8838` 补齐 vocab-parallel logprobs/entropy/KL 三个 RL 后训练必备算子。 📄

3. **verl 权重同步被确认为异步 RL 的第一瓶颈，且它同时是性能问题与正确性问题。** `#8397` 单条修复省 5–14 s/次同步，`#8315` 让同步各阶段可观测，`#8352` 重构 LoRA bucket staging；论文侧给出 **7 条必须保持的不变量，其中 5 次失败是静默的**。 📄

4. **TRL v1.17.0（10-29）是本周最重框架发布，且带破坏性变更。** Mistral Large 4 单节点 1T LoRA、重要性采样无偏化、score centering 转默认。⚠️ **若用 vLLM 且开了 importance sampling correction，必须显式设 `top_k`**，否则 `GRPOConfig` 直接抛错（旧版本则是静默偏置，更危险）。 📄

5. **verl 硬件矩阵扩到 5 条线，插件化是关键设计。** GPU / NPU(Ascend 910B, 800i) / TPU(v6e,v7x) / AMD ROCm / Blackwell 五线并进，22 个合并 PR 中约 14 个属硬件后端补齐；`verl-hardware-plugin` 让新后端「No changes to verl Python code」。Qwen3.5 一周内补齐 FSDP/TPU/Megatron/NPU 四后端；DeepSeek-V4 的 MXFP4 专家 + QAT 是当前最集中的兼容性战场。 📄

6. **「可验证世界状态」奖励打开了比「可验证答案」宽一个量级的奖励面。** Microsoft × Hugging Face 的 ThinkingBox-Training（10-22）用数据库状态 diff 做 reward，Qwen3.8-27B 在 50 步 GRPO 内把「20 次全对」任务数从 **38 提到 107**。数据瓶颈从「标注正确答案」变成「构造可 diff 的环境」——后者可自动化生成。叠加 CoHARL（`2610.36469`）的 harness 与 policy 协同演化，指向新范式。 📄

7. **🟡 采集链路故障：5/8 方向连续两周无数据（本期最大风险项）。** megatron、ai_infra_inference、github_trending、llm_cn、llm_intl 最后成功产出均为 **2026-10-16**；W43 为 8/8 全缺，W44 缺 5/8。**这意味着 Megatron 核心、推理侧、GitHub 榜单、中外大模型发布四条线已两周不可见**，本期不可用于完整技术判断。根因在模型端点可用性（`FailoverError: network connect`），需配 fallback model 或更换 provider（超出周任务权限）。 📄

8. **NCCL 两周静默 + Rubin 性能调优待补，是下一个大版本的信号。** v2.32.3 已含 sm107、CX9 rail/plane 检测、MPS+MoLpart 等 Rubin 初版支持，但明确声明「不含 Rubin 性能调优，下版本补齐」。有 Rubin 资源规划的话，关注下个 release 的 cost model 与 CTA 调优策略。 📄

---

## 本周行动清单

- [ ] **P0**：检查现有 vLLM rollout 配置——`top_p < 1.0` 时是否设了 `top_k`（TRL v1.17 会直接报错，旧版则静默偏置）
- [ ] **P0**：把 logprob mismatch / 权重级 refit 校验接入训练监控（不要只靠 loss 判断正确性）
- [ ] **P0**：修复采集链路——为缺失的 5 个方向任务配置 fallback model 列表，或更换更稳的 provider
- [ ] **P1**：若跑 NPU + DeepSeek-V4，立刻跟 verl `#8251`，否则会踩「双重转置」静默精度坑
- [ ] **P1**：检查 GMPO / `geo_mean` 实验是否被 `#8406` 污染；跨后端对比（vLLM vs SGLang）先确认 `#8362` 是否影响 logprob 口径
- [ ] **P1**：在 attention 与 MoE kernel 回归测试中补「尾部 padding / 未使用 cache 条目为脏数据」用例
- [ ] **P2**：统计训练中「零 advantage 组」占比，评估 rollout 算力浪费
- [ ] **P2**：评估把自研 flag-based 生产者-消费者 kernel 迁移到 Triton 3.9 原生原子原语
- [ ] **P2**：规划 v0.10 升级时预留 `experimental/fully_async_policy` / `one_step_off_policy` 迁往 verl-recipe 的适配窗口

---

## 数据链路告警（必须处理）

**现象**

| 周次 | 成功方向数 | 说明 |
|---|---|---|
| 2026-W42（10-16） | 8/8 | 最后一次完整采集 |
| 2026-W43（10-23） | 0/8 | 全缺，周报退化为告警壳 |
| 2026-W44（10-30） | 3/8 | 部分恢复（训练/verl/agentic_rl），其余 5 个仍缺 |

**缺失方向与最后成功日期**

- `megatron` — 最后成功 2026-10-16 06:00（连续 2 周缺失）
- `ai_infra_inference` — 最后成功 2026-10-16 06:05（连续 2 周缺失）
- `github_trending` — 最后成功 2026-10-16 06:15（连续 2 周缺失）
- `llm_cn` — 最后成功 2026-10-16 06:21（连续 2 周缺失）
- `llm_intl` — 最后成功 2026-10-16 06:25（连续 2 周缺失）

**成功方向（本周正常）**

- `ai_infra_training` — 2026-10-30 08:11，13KB
- `verl` — 2026-10-30 08:13，16KB
- `agentic_rl` — 2026-10-30 08:23，22KB

**判断与建议**

1. 这是**采集链路部分恢复**的一周：08:00 后的三个任务跑通，06:00 批次的五个任务仍未产出。疑似与批次/时段相关（早批模型端点不可用）。
2. **不是「本周无技术进展」**——Megatron、推理侧、中外大模型发布在这两周必然有大量动作，只是不可见。**缺失方向不得据此判废或降级**，tracking_list 中相关条目按「无证据，不动」处理。
3. 已尝试过的加固（超时 300→900s、`failureAlert after=1`、周汇总前置校验）只能止血。**根因在模型提供商可用性（`FailoverError: LLM request failed: network connect`）**，需为方向任务配置 fallback model 列表，或更换 provider。此项超出周任务权限，需用户批准。
4. 下期（W45）若缺失仍 ≥4 个方向，将再次输出故障报告而非空壳周报。

---

*报告生成：2026-10-30 08:2x (Asia/Shanghai) ｜ 数据基准：daily_reports/*_2026-10-30.md*
*说明：仅读取当周 3 个可用方向文件的「新发现 / 总结」章节，未做任何实时网络抓取，未读取历史日期文件。*
