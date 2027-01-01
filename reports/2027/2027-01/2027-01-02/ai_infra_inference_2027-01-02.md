# AI Infra 推理引擎日报 — 2027-01-02

统计区间（北京时间）：2027-01-01 07:30 至 2027-01-02 07:30（截止；精确区间 2027-01-01 07:30:13 至 2027-01-02 07:30:13，左闭右开）。  
覆盖：vLLM、SGLang、TensorRT-LLM、FastChat 的提交、PR、Release 与 arXiv 四分类，共 16 个公开渠道，无采集报错。按链接去重 1,854 条；同一合入的提交和 PR 可以各占一条，活动量不等于新增功能或已合入数。FastChat 三类指定源均未命中。

## 推理引擎动态

| 引擎 | 提交 / PR / Release 链接数 | 代表作与状态 | 北京时间 | 原始链接 |
|---|---:|---|---|---|
| vLLM | 20 / 590 / 0 | MultiConnector 的乱序读不应破坏待写入 KV；已合入 | 01-01 14:25 | [#78797 commit](https://github.com/vllm-project/vllm/commit/3b007229bd8881d90e838c639b96edf70099245c) |
| SGLang | 78 / 955 / 0 | HiSparse 对投机验证、提交钩子增加 `spec_swap.enabled` 门控；主线提交 | 01-01 20:34 | [#63609 commit](https://github.com/sgl-project/sglang/commit/3cc47920c5a418356ebf00e3741bbe9c89c1aab4) |
| TensorRT-LLM | 15 / 151 / 0 | KV-Cache V2 增加冷前缀恢复 preflight；已合入 | 01-02 00:32 | [#25033 commit](https://github.com/NVIDIA/TensorRT-LLM/commit/27437dd31b3f7825e96015636816d35d72e2ad43) |
| FastChat | 0 / 0 / 0 | 指定源无命中；不代表分支或下游停止维护 | 全窗口 | [仓库](https://github.com/lm-sys/FastChat)、[PR](https://github.com/lm-sys/FastChat/pulls)、[Release](https://github.com/lm-sys/FastChat/releases) |

**vLLM：先验证 KV 生命周期，再看 offload 的带宽。** [#77969](https://github.com/vllm-project/vllm/pull/77969)（01-02 01:23，已合入）处理异步 load 尚在进行时保留型 pause 丢弃缓存的情况；[#78789](https://github.com/vllm-project/vllm/pull/78789)（01-01 15:43，已合入）处理辅助输出窗口越过 prompt 后仍需保留整段 KV load。加上乱序读写修复，几个变更分别涉及所有权、边界和时序，不能仅用命中率衡量。固定请求比较无 offload、单 tier、多 connector 三组；分别观察 cache 读完成或回退是否与请求最终态一致，并统计排队延迟、TTFT、输出一致性。[跳过 prefill 已终止请求的 decode 提交](https://github.com/vllm-project/vllm/commit/1e4a4a2119039e2777d9b7270c13c2d98f6f7813)（01-02 01:24）还提醒：应单列 prefill 结束的短请求，避免混在稳态 decode 吞吐里。

**SGLang：区分后端门控和硬件限定提速。** [#63218](https://github.com/sgl-project/sglang/commit/e24c26f428eb734857d062c0c17585e7031397b2)（01-02 07:09）处理 AMD MLA monokernel 的非 DSA 及 DCP 复制交接；[gpt-oss 在 SM120、BF16 KV 上默认 FA4 的提交](https://github.com/sgl-project/sglang/commit/fdcc10c123002d529252840d190e0f2f3b0f255a)（01-01 20:46）限定模型、卡型及缓存 dtype。正确性矩阵应独立打开 DCP、稀疏注意力和投机，不把三种状态视为同一条路径。扩散侧，[Qwen-Image Hopper 图与 timestep modulation](https://github.com/sgl-project/sglang/commit/ace039df4c5dbd2945312b202c8d5ea41d6e2264)（01-02 05:27）与 [MAGI-2 refiner 在 B300 的 paged FA4](https://github.com/sgl-project/sglang/commit/76baff3ad4ced427d946199f1e9eda4fc69051a1)（01-02 00:42）是不同任务和设备的主线变更，勿合并成语言推理通用加速。

**TensorRT-LLM：同批有容量路径、序列裁剪和同步修复。** [Mooncake EGM over NVLink / GPU memory lend](https://github.com/NVIDIA/TensorRT-LLM/commit/82ec0f541ee2f68fc3053f30d47015cb7e6fa856)（01-01 13:45）提供容量与数据放置方向的证据，不代表任意 NVLink 拓扑均受益；[Qwen MTP context attention 后每请求保留一行](https://github.com/NVIDIA/TensorRT-LLM/commit/700486b4a4c1d84e14939698cc638870095a7cc9)（01-02 02:20）作用在特定 MTP 路径；[CuTe DSL attention 复用缓冲前等待读者](https://github.com/NVIDIA/TensorRT-LLM/commit/413938fbf27563c05c780200fe2b018c85e14e82)（01-01 17:20）则是同步正确性。分别在长冷前缀、混合请求长度、多 stream 重复运行场景中评估容量、峰值与输出回归，不把三个提交的影响相加。

## Release 亮点

窗口内 [vLLM Releases](https://github.com/vllm-project/vllm/releases)、[SGLang Releases](https://github.com/sgl-project/sglang/releases)、[TensorRT-LLM Releases](https://github.com/NVIDIA/TensorRT-LLM/releases)、[FastChat Releases](https://github.com/lm-sys/FastChat/releases) 都没有采到新条目。评估发布版本时须先核实目标 tag 是否包含上面的提交、对应后端是否启用以及硬件/依赖组合是否受支持；不把主线变更当作默认行为。

## 重点 PR

| 项目 | 变更 | 状态 | 北京时间 | 原始链接 |
|---|---|---|---|---|
| vLLM | 修正异步 KV 读取失败后，重试与其阻塞请求的调度顺序 | 开放 | 01-02 05:34 | [#78346](https://github.com/vllm-project/vllm/pull/78346) |
| vLLM | 直接权重重载补回省略的 KV scale 默认值 | 开放 | 01-01 15:09 | [#78449](https://github.com/vllm-project/vllm/pull/78449) |
| vLLM | 投机 padding 超过调度预算时避免无限停滞 | 开放 | 01-02 04:53 | [#79617](https://github.com/vllm-project/vllm/pull/79617) |
| SGLang | SM120 batched sparse decode 直接读 QSA 的 FP4 KV pool | 开放 | 01-02 05:32 | [#62407](https://github.com/sgl-project/sglang/pull/62407) |
| SGLang | 部分 Qwen2/Llama 模型融合 RoPE 与 KV store | 开放 | 01-02 06:22 | [#59716](https://github.com/sgl-project/sglang/pull/59716) |
| TensorRT-LLM | attention metadata v2 支持 DSA/QSA 与 MTP-Eagle 组合 | 开放 | 01-02 03:59 | [#25017](https://github.com/NVIDIA/TensorRT-LLM/pull/25017) |
| TensorRT-LLM | 六模型 attention metadata v2 精度验证 | 开放 | 01-02 03:36 | [#24947](https://github.com/NVIDIA/TensorRT-LLM/pull/24947) |

[#62407](https://github.com/sgl-project/sglang/pull/62407) 和 [#25017](https://github.com/NVIDIA/TensorRT-LLM/pull/25017) 都涉及稀疏解码，但一个改 KV 读取，一个改组合元数据，不是同一种优化。验证应先核对 KV scale 的形状、稀疏索引和每个请求的有效槽位，再报告吞吐；只要逐 token logprob 或投机接受序列超出预先定义的容差，就不能用提速作为替换依据。六模型测试 PR 的题目也不代表各种卡型与批长都已覆盖。

## 论文亮点

以下为 arXiv 在 01-01 13:00 的索引条目（均为 2026-12 编号），不把 RSS 时间当首发日期；没有据此引用未核实的加速数字。

| 预印本 | 论文线索 | 适合验证的对照 | 原始链接 |
|---|---|---|---|
| DChord | 面向结构化输出的 schema-aware 投机解码 | 在同一 schema 下记录合法性、接受率和端到端时延，对照不投机 | [arXiv:2612.49951](https://arxiv.org/abs/2612.49951) |
| Tangra | 注意力与 FFN 分离场景中的双向激活压缩 | 固定网络带宽和并发，拆开通信节省与精度/编解码成本 | [arXiv:2612.50965](https://arxiv.org/abs/2612.50965) |
| PassFlow | 循环语言模型按 pass 提供服务 | 分离初次入队和循环重入队的长尾，比较同预算基线 | [arXiv:2612.49994](https://arxiv.org/abs/2612.49994) |
| PAREX | 在无金标条件下做保答案早停 | 在独立有标签集拆开「继续生成也错」「停止反转正确答案」 | [arXiv:2612.50363](https://arxiv.org/abs/2612.50363) |
| PanAgretti | 将服务系统的设计对象扩大到 agentic AI | 检验计算时间与外部工具等待分别占多少，不能引用短单轮结果代替 | [arXiv:2612.49614](https://arxiv.org/abs/2612.49614) |

## 新发现

本期没有证据表明「冷前缀、热前缀、热前缀叠加 prefill/decode 分离」三组已达到一致。冷恢复已合入的 [preflight](https://github.com/NVIDIA/TensorRT-LLM/pull/25033) 与仍开放的 [KV scale 重载](https://github.com/vllm-project/vllm/pull/78449) 值得纳入同一类回归，但不要求跨引擎 bitwise 相同。更可操作的分法是先在单引擎固定权重、量化配置、采样、随机种子和请求，逐层记录 scale、缓存索引和逐 token logprob；找出第一个偏离的组，再检查前缀恢复还是跨端交接。缺少实际对照结果，跟踪项保持未验证。

另一个公开线索是 [basalt](https://github.com/jesdga95/basalt)：本次收集启动后的 [GitHub 月榜快照](https://github.com/trending?since=monthly) 报到 C++ 项目，项目自述面向 Blackwell 本地推理。这只是项目发现，不是窗口内发布或对三大引擎的比较结果；应先核实可运行模型、卡型和输出一致性，再谈是否值得和主流引擎比较。

## 总结与技术亮点

这一窗口最强的证据是关于**缓存状态与调度交互**的实际合入，而不是一个通用吞吐提升版本。近期升级评估可以先跑三组：相同请求的冷/热/热+PD 分离；异步 offload 配合暂停或取消的状态清理；稀疏/投机路径的有效 token 与槽位映射。任一组出现输出偏离、请求滞留或资源未清理，应先解决正确性，再解释 TTFT、吞吐或显存数据。FastChat 指定源无可报告进展，未用其他引擎旧新闻代替。
