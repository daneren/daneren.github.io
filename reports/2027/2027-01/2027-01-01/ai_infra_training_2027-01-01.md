# AI Infra 训练基础设施日报 — 2027-01-01

北京时间采集区间：**2026-12-31 14:32 至 2027-01-01 07:30（截至 07:30:13，不含截止时刻）**。覆盖 FlashAttention、Triton、NCCL、DeepSpeed 的提交、PR、Release 及 4 个 arXiv 分类，共 16 个通道、33 条去重记录，未报告通道错误。以下 PR 活动时间与提交时间分别记录；同一变更可能同时有 PR 和提交两条证据。

## 训练基础设施动态

| 项目 | 变更与覆盖 | 状态 | 时间（北京时间） | 原始证据 |
| --- | --- | --- | --- | --- |
| FlashAttention | 6 条 PR 活动；FA4 SM100 前向 `correction_rescale` 提议等待 TMEM 读取后再覆盖 | 待审；独立提交源未命中 | 01-01 01:02 | [#3447](https://github.com/Dao-AILab/flash-attention/pull/3447) |
| Triton | 1 条提交与 3 条 PR 活动；移除过时的 YAML anchor 预提交 hook | 已合入，属于 CI 变更 | 12-31 19:05 | [#13446](https://github.com/triton-lang/triton/pull/13446) |
| NCCL | 1 条 PR 活动；通道数较少时 splitShare communicator 的 NVLS lazy buffer 初始化 | 记录为关闭，未标合入；独立提交源未命中 | 12-31 16:51 | [#2753](https://github.com/NVIDIA/nccl/pull/2753) |
| DeepSpeed | 2 条提交和 20 条 PR 活动；UlyssesSPAttentionHF 在 Q/K/V all-to-all 前后保留 HF 原生连续序列布局 | 已合入 | 12-31 17:46（提交 17:03） | [#9437](https://github.com/deepspeedai/DeepSpeed/pull/9437)、[提交](https://github.com/microsoft/DeepSpeed/commit/26f049536bc172d23bbef8664f44af980bf1ce5e) |
| DeepSpeed | ZeRO-3 针对 singleton DP group 将预分片参数还原为非分片 | 已合入 | 12-31 20:14（提交 19:28） | [#9286](https://github.com/deepspeedai/DeepSpeed/pull/9286)、[提交](https://github.com/microsoft/DeepSpeed/commit/fa4f62f4f7a3661077dfed05e05ab8059f2ba52a) |

**DeepSpeed 的两条合入各有不同的验证对象。** Ulysses 改的是序列到 head 分布通信边界的布局契约；对同样的 packed Q/K/V，先查 `shape`、stride 和逻辑 token 顺序，再用已知小样本比输出及输入梯度。ZeRO-3 修改的是单成员组路径，普通多卡 DP 路径本身通过不能覆盖它：用同一预分片检查点同时看 DP=1 和常规 DP 的首次 forward/backward 以及一步参数更新。两者都没有给出可外推的吞吐结果。

**NCCL 续查。** 上一期把 [#2753](https://github.com/NVIDIA/nccl/pull/2753) 作为待审项，本期输入仅证明后来标记 `closed`，不证明实现进入已发布库。对共享 communicator 的初始化行为，要在目标版本上分别覆盖父组、较少通道的子组及首次真实 collective；单测 group 创建返回成功不会覆盖 lazy buffer 的第一使用点。若找不到替代提交，不改变生产开关。

## Release 亮点

本窗口 [FlashAttention Releases](https://github.com/Dao-AILab/flash-attention/releases)、[Triton Releases](https://github.com/triton-lang/triton/releases)、[NCCL Releases](https://github.com/NVIDIA/nccl/releases) 和 [DeepSpeed Releases](https://github.com/microsoft/DeepSpeed/releases) 均未命中。项目主线提交、待审 PR、编译器 CI 清理和正式构建产物分开处理，暂不据此调整 CUDA、PyTorch 或通信组件的支持矩阵。无可核实的本期新训练基础设施项目发布。

## 重点 PR

| 项目 | 变更 | 状态 | 时间（北京时间） | 原始证据 |
| --- | --- | --- | --- | --- |
| FlashAttention | SM100 deterministic packed MHA backward 融合，范围标注混合 batch、每文档不超过 384 token；另有 SM90 sparse mask tile 与 block 对齐 | 两项待审，不能跨设备外推 | 12-31 16:49 / 16:48 | [#3444](https://github.com/Dao-AILab/flash-attention/pull/3444)、[#3354](https://github.com/Dao-AILab/flash-attention/pull/3354) |
| Triton | AMD 后端 `UpdateAsyncWaitCount` 保守处理调用；布局推断保护 null 和非线性布局 | 均待审 | 01-01 00:12 / 00:26 | [#13447](https://github.com/triton-lang/triton/pull/13447)、[#13416](https://github.com/triton-lang/triton/pull/13416) |
| DeepSpeed | Ulysses 合并 Q/K/V all-to-all，避免额外拼接拷贝；Ulysses SP 和 AutoSP 共用 HF 布局辅助函数 | 均待审，不是 #9437 已合入部分 | 12-31 23:39 | [#9473](https://github.com/deepspeedai/DeepSpeed/pull/9473)、[#9474](https://github.com/deepspeedai/DeepSpeed/pull/9474) |
| DeepSpeed | 外部 loss scaling 下修正融合 logits loss 的 head 梯度；AutoEP grouped GEMM backward 把空专家梯度置零移到非原地路径 | 两项待审 | 12-31 19:08 / 01-01 03:17 | [#9472](https://github.com/deepspeedai/DeepSpeed/pull/9472)、[#9268](https://github.com/deepspeedai/DeepSpeed/pull/9268) |
| DeepSpeed | 用与布局无关的摘要校验训练状态；向子组传递 `init_distributed` 的 timeout | 均待审；数值校验与超时边界不同 | 01-01 06:05 / 07:27 | [#9475](https://github.com/deepspeedai/DeepSpeed/pull/9475)、[#9476](https://github.com/deepspeedai/DeepSpeed/pull/9476) |
| DeepSpeed | 修正 universal checkpoint 恢复时 fused/capturable 优化器的设备及 dtype 失配 | 记录为关闭、未标合入 | 01-01 02:52 | [#8889](https://github.com/deepspeedai/DeepSpeed/pull/8889) |

**FA4 最小对照。** `correction_rescale` 的等待边界与确定性 backward 是两条实现路径，不能用 forward 不崩溃替代 backward 对齐。对支持设备，用相同输入和 ragged 文档分界分别对比输出、参考梯度和多次重跑差异；覆盖 384 token 两侧，明确何时走融合路径和回退。若只是少了 launch，而尾部误差、回退或编译成本上升，不足以支持默认替换。

**编译器与应用的诊断边界。** Triton 的 wait-count 和非线性布局保护分别对应代码生成与布局推断。用无调用与有调用的同类小内核、线性和非线性布局比较生成路径及数值结果；编译通过不是流水等待正确的证据。只在目标 AMD 架构与固定软件组合解释结果，不从后端 PR 推出 FlashAttention 或 DeepSpeed 会自动获益。

## 论文亮点

本期 [cs.AI](https://rss.arxiv.org/rss/cs.AI)、[cs.CL](https://rss.arxiv.org/rss/cs.CL)、[cs.DC](https://rss.arxiv.org/rss/cs.DC)、[cs.LG](https://rss.arxiv.org/rss/cs.LG) 指定源未命中新增论文。**窗口外背景：**[PanPipe](https://arxiv.org/abs/2612.40826) 首版提交于 2026-12-24 11:36 UTC，研究跨不同注意力机制的长上下文序列流水线。参考它的问题设置，把 packed 数据的长度偏斜固定为实验变量，分别记录通信时间、计算工作划分和流水线空泡；不把论文的结论当作上述库已经合入的实现或性能保证。

## 新发现

1. **通信次数、内存复制和布局是三个指标。** [Ulysses 布局合入](https://github.com/deepspeedai/DeepSpeed/pull/9437) 保住逻辑序列顺序，[all-to-all 合并提案](https://github.com/deepspeedai/DeepSpeed/pull/9473) 才直接对应额外复制。验收先比逐 token 输出和梯度，再分开数 collective 次数、内存拷贝峰值及最慢 rank 等待；若通信变少却增加布局转换，就按端到端尾部表现判断。
2. **保存成功和可继续训练分开。** [布局无关摘要](https://github.com/deepspeedai/DeepSpeed/pull/9475) 可用于在逻辑张量维度上识别错误，[checkpoint 恢复 PR](https://github.com/deepspeedai/DeepSpeed/pull/8889) 提醒运行态 device/dtype 同样重要。至少对照未中断的一步和恢复后的一步，分别核对参数、优化器状态、loss scale 与梯度。如果逻辑摘要相同但恢复第一步不等价，应排查运行时和精度策略，而不是将摘要通过当成充分条件。

## 总结与技术亮点

本期证据最明确的是 **DeepSpeed 的布局与 singleton DP 两条合入**；FlashAttention 和 Triton 的核心内核/编译器改动仍待审，NCCL 的目标 PR 从待审变为关闭而无合入确认。下一期核对 [FA4 SM100 #3447](https://github.com/Dao-AILab/flash-attention/pull/3447) 的回归覆盖和 [DeepSpeed #9473](https://github.com/deepspeedai/DeepSpeed/pull/9473) 是否同时报告数值等价、额外复制和尾部时间。训练侧验收先跑边界形状、首次通信、恢复第一步，再谈稳态吞吐。
