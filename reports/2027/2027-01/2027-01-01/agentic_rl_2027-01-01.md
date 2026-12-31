# Agentic RL+Agent-Lightning 日报 — 2027-01-01

北京时间采集区间：**2026-12-31 14:32 至 2027-01-01 07:30（截至 07:30:13，不含截止时刻）**。覆盖 8 个框架或示例仓库的提交、PR、Release，另有 Hugging Face 博客和四个 arXiv 分类，共 29 个通道，去重 106 条，未报告通道错误。Agent-Lightning 指定源单独命中 1 条 PR 活动；以下活动时间均为北京时间，除论文原始日期另注。

## 论文亮点

本窗 [cs.AI](https://rss.arxiv.org/rss/cs.AI)、[cs.CL](https://rss.arxiv.org/rss/cs.CL)、[cs.DC](https://rss.arxiv.org/rss/cs.DC)、[cs.LG](https://rss.arxiv.org/rss/cs.LG) 无新增命中。**窗口外背景：**[Coverage Is Not Credit](https://arxiv.org/html/2612.48111v1) 的 arXiv v1 标注 2026-12-30，区分工具使用的采样覆盖、权重和最终结果。它支持把三项分别记录的研究问题，不证明本期 RL 框架已采纳此方法。取相同的只读任务集，检查终态可验证结果与失败路径是否都保留；工具步骤较多或轨迹覆盖较广，不自动等于这些动作对最终结果贡献更大。

## 框架代码

| 项目 | 变更 | 状态 | 北京时间 | 原始证据 |
| --- | --- | --- | --- | --- |
| TRL | 在 `train()` 中用替身 vLLM 服务测试 AsyncGRPO | 已合入；为训练入口与协议的集成测试，不是实服务吞吐证据 | 12-31 20:08 | [#8784](https://github.com/huggingface/trl/pull/8784)、[提交](https://github.com/huggingface/trl/commit/860d4b94986bbcdbf95608f856a6918f2321bf66) |
| TRL | 修复 SDPO、SDFT 在 FP16 + ZeRO-3 下的 `inf` 梯度 | 已合入；适用组合明确 | 12-31 19:04 | [#7758](https://github.com/huggingface/trl/pull/7758)、[提交](https://github.com/huggingface/trl/commit/f8d49eb645c11904b2604959a8b84c6c07a8ad59) |
| AReaL | 更新路线图中的小版本节奏 | 已合入文档，不是正式 Release | 12-31 15:27 | [#2321](https://github.com/areal-project/AReaL/pull/2321) |

TRL 的两项合入让两类验证能分开：替身服务测试样本、请求和响应是否正确流转；真实分布式精度测试才覆盖梯度有限性、同步、异常路径和成本。一方通过不能替代另一方。如果手工对照，应固定相同 prompt、loss mask 和训练 step，分别观察替身和实际服务的 rollout 元数据，再比较 FP16 与参考精度的有限梯度比例，并记录目标版本。

## Agent-Lightning 动态

| 项目 | 变更 | 状态 | 北京时间 | 原始证据 |
| --- | --- | --- | --- | --- |
| Agent-Lightning / server | 将 expert routes 与第一个 completion 对齐 | 待审，唯一命中的 PR 活动 | 12-31 22:27 | [#749](https://github.com/microsoft/agent-lightning/pull/749) |

[仓库](https://github.com/microsoft/agent-lightning) 无独立提交命中，[Release](https://github.com/microsoft/agent-lightning/releases) 亦无命中。这个 PR 的标题给出的是索引和身份对齐，不是任何特定路由算法的收益。值得为同一请求构造多个长度不同的 completion，并给每条不同可区分的专家路线；检查回复、token 位置、route 以及训练侧实际选择的样本是否指向同一个 completion。单 completion 通过不是充分条件；如果改用多个候选仍无错配，则需要查 PR 所针对的返回形状或适用后端再评价风险。

## 重点 PR

| 项目 | 变更 | 状态 | 北京时间 | 原始证据 |
| --- | --- | --- | --- | --- |
| OpenRLHF | batch 中 `extra_logs` 键不同时保持 rollout 对齐；单轮执行器传播 reward 错误 | 两项待审 | 01-01 01:52／00:03 | [#1483](https://github.com/OpenRLHF/OpenRLHF/pull/1483)、[#1500](https://github.com/OpenRLHF/OpenRLHF/pull/1500) |
| OpenRLHF | return 计算隔离被 mask 的非有限奖励；多轮步骤没有分数时回退 `total_reward` | 两项待审，前者数值边界，后者奖励契约 | 12-31 20:08／18:47 | [#1572](https://github.com/OpenRLHF/OpenRLHF/pull/1572)、[#1565](https://github.com/OpenRLHF/OpenRLHF/pull/1565) |
| slime | worker 释放一个 prefetch 位置时轮换轮询；回放聊天记录只 tokenize 后缀；共置换权与 bucket 准备重叠 | 三项待审 | 12-31 15:21／19:36／19:35 | [#2795](https://github.com/THUDM/slime/pull/2795)、[#2798](https://github.com/THUDM/slime/pull/2798)、[#2799](https://github.com/THUDM/slime/pull/2799) |
| AReaL | Archon MoE 实验性原生 R3 回放；支持 vLLM 全量权重从磁盘更新 | 两项待审，路由回放与版本更新分别验收 | 01-01 03:49／03:45 | [#2331](https://github.com/areal-project/AReaL/pull/2331)、[#2328](https://github.com/areal-project/AReaL/pull/2328) |
| AReaL | 单 completion 奖励失败时丢弃代理 session；可选的 sample-level rollout refill | 两项待审 | 12-31 23:29／22:55 | [#2319](https://github.com/areal-project/AReaL/pull/2319)、[#1722](https://github.com/areal-project/AReaL/pull/1722) |
| LLaMA-Factory | 保留 SGLang 非流式 stop reason、vLLM 视频元数据、排序转换中的 `tool_calls` | 三项待审，分别处于聊天、推理、数据入口 | 01-01 06:49／05:29／03:09 | [#11232](https://github.com/hiyouga/LlamaFactory/pull/11232)、[#11231](https://github.com/hiyouga/LlamaFactory/pull/11231)、[#11230](https://github.com/hiyouga/LlamaFactory/pull/11230) |
| TRL | 训练侧指标与真正消费样本的 step 对齐；Harbor 编码 Agent 的 on-policy 蒸馏示例 | 两项待审 | 12-31 20:53／18:24 | [#9211](https://github.com/huggingface/trl/pull/9211)、[#9321](https://github.com/huggingface/trl/pull/9321) |

**实际应用看失败路径。** 对适用的助手或代码修补任务，可隔离在非生产环境，用同一公开输入构造成功、任务失败、工具超时三组；看停止原因、无分数和零分是否区别，并在启用 refill 前后分别计数有效、被替换和丢弃的轨迹。如果成功率提升来自过滤失败而非更好终态，就不是策略改善。路由回放也应与同请求、同权重版本的 completion 对齐之后再谈 KL 变化。

## 业界动态

8 个指定框架 Release 通道未命中；[Hugging Face 博客](https://huggingface.co/blog/feed.xml)、[ROLL 仓库](https://github.com/alibaba/ROLL) 和 [DeepSpeedExamples 仓库](https://github.com/microsoft/DeepSpeedExamples) 未命中本期证据。来自 TRL 的 [Harbor 示例](https://github.com/huggingface/trl/pull/9321) 是待审应用方向：将环境、学生策略和 teacher 贯穿为可复验的编码训练流程，不是已验证部署或性能结果。关注示例能否保留环境版本、终态和训练数据来源，而不把示例运行成功当成算法胜出。

## 新发现

1. **指标的时间归属和轨迹的身份归属是同一个验收问题的两层。** [TRL #9211](https://github.com/huggingface/trl/pull/9211) 处理 consumption step，[Agent-Lightning #749](https://github.com/microsoft/agent-lightning/pull/749) 涉及 completion 的路线。最小台账应能配对 request ID、completion index、policy version、train step 与 reward/stop reason；如果只能回到同一个 prompt 就认为匹配，可能掩盖异步错配。
2. **前缀复用不要破坏训练输入。** [slime 后缀 tokenization 提案](https://github.com/THUDM/slime/pull/2798) 对长对话有成本价值；但模板角色边界、空白、工具调用结构变化都可能改变 prefix segmentation。用相同对话比较全量与后缀 tokenization 的 token IDs、loss mask 和工具边界，确认相等后才测耗时。上一期关于工具步骤贡献的核验仍待使用终态证据完成，本期没有新增实验结果。

## 总结与技术亮点

本期不是 Agent-Lightning 新版本：其主要信号是 **一个待审的 completion 与专家路线对齐修复**。TRL 已合入异步入口集成测试与特定精度梯度修复，但其它框架的 reward 对齐、补样、换权多在待审。下期优先追 [#749](https://github.com/microsoft/agent-lightning/pull/749) 的多 completion 回归，以及 [#2319](https://github.com/areal-project/AReaL/pull/2319) 与 [#1722](https://github.com/areal-project/AReaL/pull/1722) 是否还有可核验的失败率与分母记录；不拿吞吐、平均 reward 或榜单热度替代对照。
