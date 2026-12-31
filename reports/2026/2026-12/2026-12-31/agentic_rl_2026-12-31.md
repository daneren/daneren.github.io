# Agentic RL+Agent-Lightning 日报 — 2026-12-31

统计区间（北京时间）：2026-12-30 17:19 至 2026-12-31 14:32（实际起止 17:19:34、14:32:29，不含截止时刻）。

覆盖：29 个公开通道均返回，按原始链接去重 412 条候选，包含提交、PR 和多分类论文索引；无当期正式发布证据。Agent-Lightning 单独计有 2 条开放 PR 更新、无提交或 Release 命中。PR 时间为采集所见的更新；论文 RSS 时间不代表首发。

## 论文亮点

以下为 12-31 13:00 入索引的代表性预印本线索。判断只基于题目所标识的研究问题，不引述未经核实的基线、效果或数据集覆盖。

| 论文 | 技术问题 | 可核验的比较 |
| --- | --- | --- |
| [Coverage Is Not Credit](https://arxiv.org/abs/2612.48111) | 工具使用和文本规划都出现，不一定能识别两者对最终回报的贡献 | 同一任务成对改变工具决策或文本规划；记录工具结果、最终可验证状态与步骤回报，区分覆盖率和信用。 |
| [PAGE](https://arxiv.org/abs/2612.48089) | 长程 GUI Agent 的进度感知训练与分层优势 | 在相同终局评分下比较有／无子目标进度，检查重复动作是否会被误奖，以及失败任务的回收情况。 |
| [Measuring Gradient Geometry in Language-Model RLVR With Sketched Gradients](https://arxiv.org/abs/2612.47910) | 用梯度草图衡量可验证奖励训练中的梯度几何 | 小模型先与完整梯度夹角和范数排序对照，确认近似在所需分辨率内可信，再扩到较大模型。 |
| [PaperGlass](https://arxiv.org/abs/2612.48894) | 科学文档重建中将判断与序列化分离 | 对同一公开文档分别核对内容正确性、应保留的证据与输出结构的完整性，避免格式通过掩盖内容错误。 |
| [Benchmarks, Skills and Workflows: Agentic AI for Materials Simulations](https://arxiv.org/abs/2612.47202) | 材料仿真任务中的 Agent 技能、流程与基准 | 把允许公开的模拟输入与输出版本固定，检查是否能重复验证结果，而非只比较步骤是否走完。 |

第一、二条的共同待验点是奖励是否对真实进度敏感：仅把轨迹分段、给每段日志，并不会自动得到正确的 credit assignment。第四、五条为应用侧对照；当外部产物可重新计算或比对时，可把验收从文本表述移到可追溯状态。以上是验证建议，不是各论文已经完成同一实验的断言。

## 框架代码

| 框架 | 变更 | 状态 | 时间（北京） | 原始链接 |
| --- | --- | --- | --- | --- |
| OpenRLHF | loss、KL 按 optimizer step 求均值记录 | 已合入 | 12-30 18:29 | [提交](https://github.com/OpenRLHF/OpenRLHF/commit/5edf404b8b6294e5126ab5dbb022e32a5dc81879)、[#1532](https://github.com/OpenRLHF/OpenRLHF/pull/1532) |
| OpenRLHF / Qwen3.5 | 打包样本边界传到线性注意力层 | 已合入 | 12-30 18:28 | [提交](https://github.com/OpenRLHF/OpenRLHF/commit/950bc4ab06b24de76c54d222c788b04936ff179a)、[#1556](https://github.com/OpenRLHF/OpenRLHF/pull/1556) |
| TRL | 异步 trainer 为 rollout 指标保留快照 | 已合入 | 12-30 22:21 | [提交](https://github.com/huggingface/trl/commit/ce5f2c8ce4528c2f6ca92747c4e5cc04f5e6efad)、[#9130](https://github.com/huggingface/trl/pull/9130) |
| TRL / AsyncGRPO | 适配 GLM-5 与 Mistral Large 4 | 仓库提交，非模型发布 | 12-31 02:04 | [#9268 对应提交](https://github.com/huggingface/trl/commit/c59cb4cf72e4271dc5187292b1e6ac0cd9fde54d) |
| AReaL v2 | 使用 vLLM 的 LoRA routes 更新权重 | 已合入 | 12-31 10:57 | [提交](https://github.com/inclusionAI/AReaL/commit/2e851611bd42e13083e9436e8bae05694042ee57)、[#2310](https://github.com/areal-project/AReaL/pull/2310) |
| AReaL / GRPO 样例 | 保留组相对优势，避免样例中的冗余 batch `adv_norm` | 已合入 | 12-31 10:56 | [提交](https://github.com/inclusionAI/AReaL/commit/9f129b350ed009d590b3e669f0846afa60bcf909)、[#1945](https://github.com/areal-project/AReaL/pull/1945) |
| LLaMA-Factory | 主线记录是文档 logo 更新；多项工具数据转换 PR 待审 | 文档合入，非训练功能 | 12-31 12:49 | [提交](https://github.com/hiyouga/LLaMA-Factory/commit/193bad5132223572365b02d89ebe49af98fcde89) |

**先让指标可比，再判断算法变化。** OpenRLHF #1532 改的是日志聚合单位；TRL #9130 改的是异步观测时点；AReaL #1945 则触及样例中的优势变换。固定同一批 rollout、有效 token mask、优化器步边界和权重版本，先复算分步的 numerator／denominator，另报 token 加权与步均值的区别，再单独做优势归一化对照。若日志曲线改变而相同 optimizer step 的实际更新不变，应解释为观测口径变化，不是训练更稳定。OpenRLHF #1556 另涉及样本状态边界：将相同序列分别单独跑和打包跑，检查边界之后的状态及输出有无串扰；不能靠最终平均 loss 掩盖单条样本偏差。

## Agent-Lightning 动态

| 项目 | 本期记录 | 状态 | 更新时间（北京） | 原始链接 |
| --- | --- | --- | --- | --- |
| Agent-Lightning server | 拒绝 rollout 列表接口的负数 limit | 开放修复 PR | 12-31 08:32 | [#748](https://github.com/microsoft/agent-lightning/pull/748) |
| Agent-Lightning / `per_rollout_loss` | 文档增加 Dual-Clip PPO 的论文引用 | 开放文档 PR | 12-30 17:31 | [#747](https://github.com/microsoft/agent-lightning/pull/747) |
| Agent-Lightning 仓库与 Release | 指定通道无区间内提交或版本标签 | 未命中 | 全区间 | [仓库](https://github.com/microsoft/agent-lightning)、[Releases](https://github.com/microsoft/agent-lightning/releases) |

#748 指向服务输入契约，不是 rollout 调度性能功能；测试可检查正常分页与非法输入是否得到明确、可区分的响应。#747 是引用说明，不能解读为 PPO 公式、默认配置或学习效果更新。对 Agent-Lightning 的跟踪优先保留 rollout ID、trace 与奖励绑定是否可验证，独立于其他框架的热度；目前没有足够证据宣称训练后端、版本或吞吐上新。

## 重点 PR

| 项目 | 变更 | 状态 | 更新（北京） | 原始链接 |
| --- | --- | --- | --- | --- |
| TRL / harness | 让自带执行循环的 Agent 接入异步蒸馏 trainer；另有 Harbor 样例 | 待审，非正式可用性承诺 | 12-31 13:07 | [#9315](https://github.com/huggingface/trl/pull/9315)、[#9321](https://github.com/huggingface/trl/pull/9321) |
| slime / rollout | 取消时处理 fan-out 组和任务错误 | 待审 | 12-31 12:11 | [#2791](https://github.com/THUDM/slime/pull/2791) |
| slime / 权重同步 | 同步时导出 GLM-5.3 Flash 的 DSA block scales | 待审 | 12-31 11:25 | [#2792](https://github.com/THUDM/slime/pull/2792) |
| slime / 权重同步 | 限制 disk-delta pinned pool，流水化 D2H 编码 | 待审 | 12-31 13:36 | [#2793](https://github.com/THUDM/slime/pull/2793) |
| slime / KL 消融 | 固定参考的 centered local KL 消融方案 | 待审 | 12-30 22:32 | [#2790](https://github.com/THUDM/slime/pull/2790) |
| AReaL / reward | 结构化奖励输出与分组归约 | 待审 | 12-31 11:58 | [#1200](https://github.com/areal-project/AReaL/pull/1200) |
| OpenRLHF / reward | 在 baseline shaping 之前 clip 原始奖励，不剪截整形后的 advantage | 待审 | 12-31 06:28 | [#1537](https://github.com/OpenRLHF/OpenRLHF/pull/1537) |
| LLaMA-Factory / tool 数据 | ranking 转换中保留 `tool_calls` | 待审 | 12-30 17:54 | [#11217](https://github.com/hiyouga/LlamaFactory/pull/11217) |

**异步蒸馏需要可核对的轨迹契约。** 当 harness 持有自己的交互循环，训练端仍需知道哪部分 token 是 Agent 决策、哪部分是工具观察、哪个策略和 teacher 快照被用来打分。可用一个有两次工具交互的可判定任务，比较同步基线和异步队列的轨迹键、步骤边界、action mask、教师归属及失败原因。若成功率变化伴随遗漏失败轨迹或 teacher 版本混用，不能把差值归因于蒸馏质量。slime 取消与 LLaMA-Factory 数据转换分别提示了任务生命周期和序列化两个风险位置，不代表用了同一实现。

## 业界动态

[Hugging Face 博客 RSS](https://huggingface.co/blog/feed.xml) 未命中当期条目，[ROLL](https://github.com/alibaba/ROLL) 与 [DeepSpeedExamples](https://github.com/microsoft/DeepSpeedExamples) 的指定仓库、PR、Release 通道也未命中。各跟踪框架的指定发布通道本期没有标签；前一期的 [OpenRLHF v0.13.0（12-30 13:11，区间前背景）](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.13.0) 可作基线，不能因 [版本文件更新（12-30 18:28）](https://github.com/OpenRLHF/OpenRLHF/commit/c97bb27b8273e991a16d21b9b9e532788500727c) 报作另一次发版。应用侧现有材料主要是待审训练样例与公开论文问题，尚缺可核验的生产部署证据。

## 新发现

**奖励可调试至少要同时保存时间边界和可验证产物。** 探索任务如果只保留最终得分，不易区分工具调用贡献、规划贡献、重放造成的重复计分和无意过滤。可以在本地最小样例从同一初始状态出发，分别作完整执行、去掉一次无关观察、将一个关键观察延迟三组对照，核对最终状态、轨迹长度、有效样本数和每个奖励值的依据。将这些证据与 trainer 的参数版本一起记录，才能复访前一期「通过率变化是不是分母变化」的问题。如果删掉无关观察就改了 reward，或降低了评估覆盖，要先查评分契约和采集再讨论算法；不将缺少执行证据的结果视作模型已学会工具。

## 总结与技术亮点

本期实质合入集中在 OpenRLHF 打包边界与指标口径、TRL 的异步指标快照、AReaL 的 LoRA 权重更新和 GRPO 样例；Agent-Lightning 只有两条开放 PR。下期优先用固定轨迹分离动作归属、失败样本保留和按步聚合，再做同步／异步可比对照。对后训练系统的推荐顺序是先验证轨迹和权重版本正确，再看 KL、通过率与吞吐，不把论文或 PR 标题当作成熟度证据。
