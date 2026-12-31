# AI Infra 训练基础设施日报 — 2026-12-31

统计区间（北京时间）：2026-12-30 17:19 至 2026-12-31 14:32（实际起止 17:19:34、14:32:29，不含截止时刻）。

覆盖：16 个公开来源通道均返回，按原始链接去重 70 条候选（10 条仓库提交、59 条 PR 记录、1 条论文索引）；覆盖 FlashAttention、Triton、NCCL、DeepSpeed。PR 状态是采集所见；同一变化的提交与 PR 不等于两项功能。

## 训练基础设施动态

| 项目 | 变更 | 状态 | 时间（北京） | 原始链接 |
| --- | --- | --- | --- | --- |
| FlashAttention / SM100 | CuTe 按文档长度拆分打包 MHA 的确定性反向路径 | 已合入 | 12-31 12:29 | [提交](https://github.com/Dao-AILab/flash-attention/commit/c840ef83157aa79e3edf521076883cecea2c8e7b)、[#3400](https://github.com/Dao-AILab/flash-attention/pull/3400) |
| Triton / AMD | 修复单 warp 和 batched WMMA 布局的 round-trip | 已合入 | 12-31 11:01（提交） | [提交](https://github.com/triton-lang/triton/commit/fe69c02563356f7bcf0212d7f734700f97c1c8fe)、[#13433](https://github.com/triton-lang/triton/pull/13433) |
| NCCL / NVLS 与内存 | 指定提交源未命中；PR 源有 3 条讨论更新 | 待审，非发布 | 12-31 01:35–03:11 | [仓库](https://github.com/NVIDIA/nccl)、[PR 列表](https://github.com/NVIDIA/nccl/pulls) |
| DeepSpeed / AutoEP | DeepEP 后端支持 AutoEP 与 AutoTP folding | 已合入 | 12-31 08:04（提交） | [提交](https://github.com/microsoft/DeepSpeed/commit/f4b3cf535cb84be57ab7ba19de35ce0314912dcb)、[#9112](https://github.com/deepspeedai/DeepSpeed/pull/9112) |
| DeepSpeed / AutoEP | 将异步 combine 的张量保留在 DeepEP event 生命周期内 | 已合入 | 12-31 08:31（提交） | [提交](https://github.com/microsoft/DeepSpeed/commit/adc231e3d27910ed29603fbccf8b28464d93309e)、[#9105](https://github.com/deepspeedai/DeepSpeed/pull/9105) |
| DeepSpeed / AutoEP | 不经 host sync 对空专家权重梯度置零 | 已合入 | 12-31 10:20（提交） | [提交](https://github.com/microsoft/DeepSpeed/commit/e11d78b5cc2433a6aec03447d135125fb557eaea)、[#9104](https://github.com/deepspeedai/DeepSpeed/pull/9104) |
| DeepSpeed / 权重同步 | `weight_sync` 增加 `affine_transfer` 配置块 | 已合入 | 12-31 09:54（提交） | [提交](https://github.com/microsoft/DeepSpeed/commit/26269716421d275ea5cb9e25de897e05da6908e7)、[#9431](https://github.com/deepspeedai/DeepSpeed/pull/9431) |
| DeepSpeed / AffineIR | 通过 relay 使每元素跨网络对每节点只发送一次 | 已合入 | 12-31 11:53（提交） | [提交](https://github.com/microsoft/DeepSpeed/commit/e2a46dc2cddd8714370a577c190ed2a97ee8fc8f)、[#9446](https://github.com/deepspeedai/DeepSpeed/pull/9446) |

**FlashAttention：确定性打包反向要按长度分布试。** #3400 的范围明确限定在 CuTe、SM100、packed MHA 的确定性反向，不是 FA2／FA3 或所有输入的一体升级。对训练方，真实 batch 的短文档与长文档混合比例会影响工作划分；需要分别测均一长度、带离群长文档、变长 batch。固定逻辑序列和 mask，比较打包与逐文档参考的 `dQ/dK/dV`，并对同形状重复运行核对确定性。只跑无 padding 的等长序列既不覆盖这一新分流，也看不出峰值和长尾取舍。

**Triton：布局能 round-trip 是正确性前置，而非吞吐证据。** #13433 对应 AMD WMMA 布局，关注 round-trip 后是否仍表达原先的元素与线程映射。可在最小 kernel 中分单 warp、带 batch 维和不同 stride 测参考输出，另把编译验证和运行对照分开。与下述 MMAv5 operand 生命周期议题不同：前者是表达转换，后者是复用缓冲是否过早。两者都应先做差分正确性，再谈编译或执行时间。

**DeepSpeed：并行兼容、生命周期、网络复用是三条线。** #9112 扩展后端与并行拼接的适用范围，#9105 修正异步工作与张量所有权关系，#9104 去除空专家路径的主机同步。先固定专家路由与 token 数，以关闭 overlap 为参考，测开 overlap 时梯度与步时；加入空专家、多样的 expert token 分布后，再确认无额外同步且 zeroing 语义未变。#9446 则应按节点比较跨机字节与 relay 负载，relay 压力或节点内拷贝可能抵消跨网节省。训练 step 趋势与一次权重推送耗时应分开汇报。

## Release 亮点

本区间 [FlashAttention](https://github.com/Dao-AILab/flash-attention/releases)、[Triton](https://github.com/triton-lang/triton/releases)、[NCCL](https://github.com/NVIDIA/nccl/releases) 和 [DeepSpeed](https://github.com/microsoft/DeepSpeed/releases) 的指定发布源均未命中。上一期 [FA4 beta46（12-30 16:11）](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46) 在本区间之前，可作为回归参考标签，不据此推断已包含本期 #3400。对编译器、通信库和框架组合试验要分别记录版本与 CUDA／ROCm 环境，否则难以隔离回归来自哪一层。

## 重点 PR

| 项目 | 变更 | 状态 | 更新（北京） | 原始链接 |
| --- | --- | --- | --- | --- |
| NCCL / splitShare NVLS | 修复较少 channels 时的 lazy buffer 建立 | 待审 | 12-31 02:16 | [#2753](https://github.com/NVIDIA/nccl/pull/2753) |
| NCCL / split NVLS | 限制子 communicator 的 `nvlsChannels` 不超过父 communicator | 待审 | 12-31 01:35 | [#2745](https://github.com/NVIDIA/nccl/pull/2745) |
| NCCL / FABRIC | 在 `ncclMemAlloc` 复用探测并合并并发重试 | 待审 | 12-31 03:11 | [#2761](https://github.com/NVIDIA/nccl/pull/2761) |
| Triton / pipeliner | 将 MMAv5 operand buffer 保留到最后一个读者 | 待审 | 12-31 14:05 | [#12777](https://github.com/triton-lang/triton/pull/12777) |
| Triton / runtime | 退出时 drain 异步编译并处理 finalize 失败后的清理 | 待审 | 12-31 07:02 | [#13172](https://github.com/triton-lang/triton/pull/13172) |
| FlashAttention / Triton | LayerNorm 反向网格乘子按 `M`、`BLOCK_N` 和 partial buffer 数量调整 | 待审 | 12-30 22:46 | [#3442](https://github.com/Dao-AILab/flash-attention/pull/3442) |
| FlashAttention / Triton | 小 batch、大词表交叉熵的 split-vocab 前向归约 | 待审 | 12-30 19:57 | [#3441](https://github.com/Dao-AILab/flash-attention/pull/3441) |
| DeepSpeed / rollout | affine weight sync 只发送发生变化的元素 | 待审 | 12-31 11:44 | [#9447](https://github.com/deepspeedai/DeepSpeed/pull/9447) |
| DeepSpeed / 恢复 | 恢复指定调度器的 `get_last_lr()` | 待审 | 12-31 12:45 | [#9468](https://github.com/deepspeedai/DeepSpeed/pull/9468) |

**NCCL 的验收要跑到父子组第一次实际通信。** 组创建成功并不能说明 lazy buffer 对子组大小和 channels 都正确。用同一拓扑分别测不 split、split 后 channels 相同／更少，在第一次和后续集合通信核对结果、分配错误与耗时；不支持 NVLS 的环境只作回退对照。FABRIC 探测复用侧重启动和分配，不应用稳态大消息带宽来证明其收益。

**增量同步要证明完整性。** #9431 有配置入口，#9446 有 relay 改动，而仅发变化元素的 #9447 仍待审，不合为一个已上线功能。预期最小对照是固定前后两个权重快照和两种布局，用全量参考与增量重构比较目标张量、传输字节、额外编码和内存代价；空 delta 及高变化率都应测试。若高变化率下收益消失，也不能把小 delta 的结果外推。

## 论文亮点

[PanPipe](https://arxiv.org/abs/2612.40826) 是本方向唯一去重论文线索，12-31 13:00 记录于 [cs.DC](https://rss.arxiv.org/rss/cs.DC) RSS；该记录是索引时间，不作首发日期。题名聚焦跨注意力机制的通用序列流水线。值得核验的是状态交换与 softmax 注意力通信能否采用一致的调度抽象、序列长度偏斜时流水段是否受最慢 rank 限制。可用固定总 token、不同文档长度分布，分别记录每阶段计算、通信、空泡和峰值显存。现有线索不支持声称任何具体幅度或在上述库中已有实现。

## 新发现

**缓冲区的最后消费者是独立的正确性维度。** 将 DeepSpeed #9105、Triton #12777、NCCL #2753 并看，三处分别出现通信 event、编译器流水读者、子组 lazy buffer 三类所有权边界；这是共同的排查视角，不是共用同一个根因。如果只用同步模式跑功能测试，异步顺序和大小偏斜都可能没有覆盖。建议先做同步参考，再单独打开 overlap、改变 shape 或拆分 communicator，并保存首个差异的阶段与张量。若问题只在低精度出现，还要另设同布局高精度参考，不能把所有偏差归到生命周期。本期没有足够证据单列新项目。

## 总结与技术亮点

本期代码侧最值得单测的是 FlashAttention 的确定性变长反向、Triton 的 AMD WMMA 布局与 DeepSpeed 的异步 AutoEP；NCCL 仅 PR 有讨论。以正确性为闸门，保留首次调用、稳态和错峰负载三组数据，并把计算吞吐与跨节点流量分别评估。若同样的长度分布或路由下梯度不一致，先停止性能外推；若只在发布标签上部署，另核对提交是否已进入标签。
