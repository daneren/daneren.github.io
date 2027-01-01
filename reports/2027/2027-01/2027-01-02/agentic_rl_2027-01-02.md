# Agentic RL+Agent-Lightning 日报 — 2027-01-02

统计区间（北京时间）：2027-01-01 07:30 至 2027-01-02 07:30（截止；精确区间 2027-01-01 07:30:13 至 2027-01-02 07:30:13，左闭右开）。  
覆盖：8 个公开框架或示例仓库的提交、PR、Release，加 Hugging Face 博客及 arXiv 四分类，共 29 个公开渠道，无采集报错。去重 85 条，提交和对应 PR 可以是同一变更。Agent-Lightning 指定仓库只有 1 条待审 PR，提交与 Release 均未命中。

## 论文亮点

下表是本次 arXiv 01-01 13:00（北京时间）索引的 2026-12 编号预印本，证据是论文条目而非复现实验；索引时间不是 v1 时间。它们共同提出了「如何取样和分配信用」，但不等于给出同一算法。

| 论文线索 | 研究问题 | 建议的验证边界 | 原始链接 |
|---|---|---|---|
| Tail approximation 与 score centering | 哪种中心化误差真正改变优化 | 同采样器、同实际支持集合，比较完整参考与尾部近似下的梯度偏离和后续训练；只看平均误差可能掩盖尾部差异 | [arXiv:2612.49984](https://arxiv.org/abs/2612.49984) |
| Group-relative RL 的 selective continuation | 把后续计算留给哪些 prompt 或组内轨迹 | 固定总 token 与任务分母，区分组内选择和跨 prompt 选择造成的分布变化 | [arXiv:2612.49920](https://arxiv.org/abs/2612.49920) |
| 共享前缀下的信用分配 | 公共前缀与分叉步骤得到怎样的信用 | 在同一环境中比较共享前缀后才有有效动作的树；分别统计早期 token 和分叉后 token 的更新 | [arXiv:2612.50673](https://arxiv.org/abs/2612.50673) |
| OmniPlex-RL | 原生多模态 Agent 训练的上下文压缩 | 压缩前后对照图像证据保留、工具调用参数、终态以及每个有效 episode 成本 | [arXiv:2612.50992](https://arxiv.org/abs/2612.50992) |

## 框架代码

| 项目 | 变更 | 状态 | 北京时间 | 原始链接 |
|---|---|---|---|---|
| TRL | Gemma 4 chat template 支持 assistant-only loss | PR 已合入；本期无新 Release 命中 | 01-02 00:34 | [#8493](https://github.com/huggingface/trl/pull/8493) |
| TRL | 给实验 BCO、CPO、ORPO、PRM trainer 添加评测数据初始化测试 | PR 已合入；不是新增算法 | 01-02 00:35 | [#6399](https://github.com/huggingface/trl/pull/6399) |
| DeepSpeedExamples | 把 DeepSpeed-Chat 和 MII 示例标记为不维护 | 主线有提交、PR 已合入，仅指这些示例 | 01-01 11:53 | [commit a9c5f16](https://github.com/microsoft/DeepSpeedExamples/commit/a9c5f16fc59c23a7037aa334f959ea3e189e1c94) |
| DeepSpeedExamples | 用请求窗口计算 benchmark 查询吞吐 | 主线有提交、PR 已合入；测量口径修正 | 01-01 11:36 | [commit c4048ea](https://github.com/microsoft/DeepSpeedExamples/commit/c4048ea5df47c5a832c882eb969d3aba3f9c5ba6) |

TRL 的 [assistant-only loss](https://github.com/huggingface/trl/pull/8493) 值得以含 system、user、assistant 和工具响应的样本检查掩码。训练 loss 降低不能证明只更新了预期的 assistant token；应比对实际 mask、有效 token 计数与其他模板下的结果。DeepSpeedExamples 的 [吞吐计量](https://github.com/microsoft/DeepSpeedExamples/commit/c4048ea5df47c5a832c882eb969d3aba3f9c5ba6) 是另一类测量边界：区分首末请求的时间窗口、暖机和整个进程墙钟，口径变化不等于程序更快。

## Agent-Lightning 动态

[仓库提交](https://github.com/microsoft/agent-lightning)、[Releases](https://github.com/microsoft/agent-lightning/releases) 均在窗口内未命中。[#750](https://github.com/microsoft/agent-lightning/pull/750)（01-01 19:18，开放）是本期唯一条目，提出多模态 QA 示例不要对部分计数给满分。它反映了奖励定义可能允许「对象找对一部分」被记作精确完成，不证明所有示例存在相同问题，也不表明修复已生效。

建议先做一组公开、无副作用的对照：完全正确、少计、多计、格式无效、超时。每个样本保留原始回答与独立标签，计算自动评分和独立判定各自的混淆矩阵；分母包括所有尝试，超时既单列也不能静默丢弃。对工具型任务，用只读或可重置的公开环境状态替代文本自报。若只在格式无效或超时上差异明显，应先改评测口径，再讨论奖励改进是否提升策略；本期尚未取得这样的实测，上一期复盘问题保留。

## 重点 PR

| 项目 | 变更 | 状态 | 北京时间 | 原始链接 |
|---|---|---|---|---|
| OpenRLHF | 尾部采样的 score centering 保留 sampler 实际 top-k | 开放 | 01-01 14:12 | [#1579](https://github.com/OpenRLHF/OpenRLHF/pull/1579) |
| OpenRLHF | 多轮 Agent 遵守每样本生成预算 | 开放 | 01-01 23:55 | [#1405](https://github.com/OpenRLHF/OpenRLHF/pull/1405) |
| slime | 将分布式队列中的并发单组读取批量化 | 开放 | 01-01 13:17 | [#2806](https://github.com/THUDM/slime/pull/2806) |
| slime | 输出到达和关闭时唤醒本地全异步收集 | 开放 | 01-01 10:57 | [#2802](https://github.com/THUDM/slime/pull/2802) |
| AReaL | 将冻结的采样 mask 传到 PPO | 开放 | 01-01 13:14 | [#1934](https://github.com/areal-project/AReaL/pull/1934) |
| AReaL | 单次 completion 奖励失败时丢弃对应代理会话 | 开放 | 01-02 07:27 | [#2319](https://github.com/areal-project/AReaL/pull/2319) |
| ROLL | 尾部 padding 不应改变 GAE response advantage | 开放 | 01-02 01:54 | [#48](https://github.com/alibaba/ROLL/pull/48) |
| LLaMA-Factory | 将 ASFT 参考输入与多模态 policy batch 对齐 | 开放 | 01-01 14:43 | [#11233](https://github.com/hiyouga/LlamaFactory/pull/11233) |
| TRL | Harbor 上的编码 Agent on-policy 蒸馏示例 | 开放 | 01-01 22:20 | [#9321](https://github.com/huggingface/trl/pull/9321) |

[OpenRLHF 的 top-k](https://github.com/OpenRLHF/OpenRLHF/pull/1579)、[AReaL 的冻结 mask](https://github.com/areal-project/AReaL/pull/1934)、[ROLL 的 padding](https://github.com/alibaba/ROLL/pull/48) 分别针对支持集、训练用掩码与优势计算。它们提示同一个验收标准：同一有效动作序列，不应仅因重新组批或增加尾部 padding 而改变所算优势；如果改的是采样支持，日志必须说明概率条件发生了什么变化。三条 PR 尚未证明共同算法或性能。[slime 队列](https://github.com/THUDM/slime/pull/2806) 则应将服务收益与样本分布分开，比较入队/出队时延、退出时未消费样本、用于更新的权重版本年龄；更快但样本陈旧度变高可能抵消训练收益。

## 业界动态

[Hugging Face 博客源](https://huggingface.co/blog/feed.xml) 全窗口未命中，Agent-Lightning、OpenRLHF、slime、AReaL、ROLL、TRL、LLaMA-Factory、DeepSpeedExamples 的指定 Release 源均未命中。TRL 的 [Harbor 示例](https://github.com/huggingface/trl/pull/9321) 和 [AsyncGRPO 示例迁移 OpenEnv 1.2.1](https://github.com/huggingface/trl/pull/9342) 同在 01-01 22:20 有活动且开放，说明公开示例正在尝试把环境与训练接起来；不是产品发布或行业采用统计。验收应分开环境恢复、教师标签或奖励的可核验性、端到端成本三层，不能从示例合入预先推断实际产线效果。

## 新发现

一个相邻路线是把验证对象从「返回文本」变为「记录完整的环境终态」。[Warp](https://github.com/NVIDIA/warp) 在 01-02 07:30:42 的 [Trending 周榜](https://github.com/trending?since=weekly) 被观察到，虽在本期统计截止后，仍可作 GPU 可重复仿真的项目线索。一个低成本研究问题是：在固定公开任务、种子和状态序列下，CPU 参考与 GPU 并行模拟是否得到同一离散成功判据？若临界状态随硬件精度变化，就必须先解决终态判定再引入 RL。没有证据表明上述框架已接入 Warp。

## 总结与技术亮点

本期落地的是 TRL 的模板掩码支持和 DeepSpeedExamples 维护/指标口径更新；Agent-Lightning 则只有开放的计数奖励修正。下一轮应分别追踪三件事：奖励与独立终态判分的差异是否在全尝试分母下消失；尾部采样与训练得分是否使用同一支持集；全异步的吞吐收益是否保留更新所需的新鲜样本，而不靠丢失、重试重复或排除超时得到表面改善。
