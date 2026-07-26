# Route B 架构

## 项目边界

MetaX Model Preflight 的主产品是 checkpoint 静态检查器。它在模型进入
vLLM-MetaX 加载流程前，检查配置、safetensors metadata、量化 tensor 集合及经过审阅的
目标并行契约。它默认不下载权重，也不转换权重；缺失 snapshot 只有在用户显式允许下载
时才解析。它不替代 vLLM-MetaX、MetaX runtime 或生产压测。

```text
checkpoint + 目标 TP/vLLM 版本
              │
              ▼
       lint：静态事实与规则集
              │
       text / JSON findings
              │
       ┌──────┴────────┐
       ▼               ▼
 doctor：高级证据流   export-support：脱敏副本
```

主路径不依赖 GPU、torch、vLLM 或 mcoplib。硬件探测和 runtime 只属于显式启用的
`doctor` 高级路径。

## 公开接口

主入口：

```bash
metax-model-preflight lint MODEL \
  --tensor-parallel-size N \
  --target-vllm-version X \
  --format text
```

`--format json` 输出同一检查结果的机器可读表示。显式
`--target-vllm-version` 优先；省略时只通过 distribution metadata 观察已安装版本，
不导入 vLLM。无论 TP1 还是 TP>1，两种来源都无法提供受支持的稳定版本时，稳定 lint
不能得到 `PASS`，聚合结论为 `UNKNOWN`。

高级证据入口：

```bash
metax-model-preflight doctor MODEL --output-dir DIR
```

默认 `doctor` 仍不探测 GPU。硬件和最小运行需要显式的
`--probe-hardware --run-runtime`，runtime 还受
`METAX_PREFLIGHT_ENABLE_GPU=1` 门禁保护。

面向公开 Issue 或支持工单的派生入口：

```bash
metax-model-preflight export-support SOURCE --output-dir DIR
```

它从既有报告或证据目录生成较小的脱敏副本，不修改原始证据。详见
[支持材料导出](support-export.md)。

## 状态与生命周期

规则结论严格使用 `PASS / FAIL / UNKNOWN`：

- `PASS`：该规则覆盖的具体静态契约已由完整证据满足；
- `FAIL`：存在规则覆盖范围内的确定性矛盾；
- `UNKNOWN`：版本、格式、架构、tensor 覆盖或来源不足。

静态 `PASS` 只证明对应 checkpoint 契约，不代表模型已在 C500 上运行，更不代表生产
可部署。完整聚合语义见 [状态语义](status-semantics.md)。

Route B 的稳定静态规则仅有：

- `MXPF-WEIGHT-001`：tensor 命名与集合完整性；
- `MXPF-WEIGHT-002`：packed tensor shape 及目标 TP 契约；
- `MXPF-WEIGHT-003`：配置与实际权重一致性。

模型能力、量化能力、软件环境、kernel 和资源规则仍为 capability preview。preview
结论可保留在高级报告中，但不能被描述为 Route B 已稳定支持的硬判定面。

## 静态检查

`model/` 只读取配置、index、shard 列表和 safetensors header，不物化 tensor payload，
也不执行模型仓库代码。`checks/` 把这些事实转换为稳定 rule ID 的 finding。

目标版本契约由包内
`src/metax_model_preflight/data/route_b_ruleset.v1.json` 提供，加载器位于
`checks/tp_contracts.py`。首个规则集覆盖：

- GPTQ 与 AWQ；
- `Qwen2ForCausalLM` / `model_type=qwen2`；
- vLLM `0.17.0`、`0.18.0`、`0.19.0`、`0.20.0`；
- 每层七个量化投影的布局与精确小写 `.qweight/.qzeros/.scales` 后缀；
- GPTQ bits `2/4/8` 且 `desc_act` 为 bool，AWQ bits `4` 且 `zero_point` 为 bool；
- AWQ `version` 不参与稳定格式契约；
- I32 `qweight/qzeros` 与 F16/BF16/F32 `scales`；
- `qwen2-linear-input-partition-v1` 的输入、输出 packing 和 Qwen2 head 拓扑约束。

七投影布局只核对 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj` 的量化
tensor，不检查 `embed_tokens`、norm、`lm_head` 等非量化权重的完整性。别名或大小写
变体不被自动归一化到稳定命名契约，相关输入保持 `UNKNOWN`。

TP1 和 TP>1 都必须精确选中经过审阅的目标版本契约并取得完整维度证据。TP1 对七个投影
检查 full-input group 和 packed output；TP>1 进一步按 row/column parallel 布局检查
input partition、output packing、attention-head 整除及 KV head 的分区或复制关系。
缺少目标版本、版本未覆盖、架构不适用或 tensor 覆盖不足均返回 `UNKNOWN`。

GPTQ 的非空 `dynamic`、`modules_in_block_to_quantize`、`lm_head`，以及 AWQ 的非空
`modules_to_not_convert` 尚未进入检查器语义模型，相关 checkpoint 保持 `UNKNOWN`。
检查器接受的 `checkpoint_format` 拼写只是本项目的审阅边界，不被描述为 upstream 或
MetaX 的穷尽官方枚举。

官方源码关系表明，vLLM-MetaX 是接入同版本 upstream vLLM 的 adapter 插件，而不是包含
整套量化实现的 fork；GPTQ/AWQ 的 `from_config`、`get_config_filenames` 和
`create_weights` 沿用同版本 upstream 实现。规则集据此固定 upstream revision、URI 和
可核验摘要，并记录 adapter 的版本对应关系。`0.17.0`—`0.20.0` 是静态源码契约范围；
已有真实 C500 runtime 证据只覆盖 `0.17.0`，不能外推到其余版本。规则集内容发生语义
变化时必须提升版本，不能用临时 Python 分支扩大适用范围。

## Doctor 与 runtime 边界

`doctor` 组合静态检查、可选环境事实、capability preview 和可选 runtime。GPU 代码只在
隔离 worker 中延迟导入，父进程负责超时、退出状态和证据收集。

当前最小 runtime 使用 vLLM 的高层接口：

1. `LLM(...)` 返回，证明“引擎初始化与权重加载的组合调用”完成；
2. `generate(..., max_tokens=2)` 返回并产生足够 token，证明“prefill 与 decode 的组合
   工作负载”完成；
3. worker 清理并干净退出，完成进程级生命周期闭环。

高层接口没有提供独立的引擎内部边界计时。因此报告可以记录
`init_and_load` 和 `prefill_and_decode` 两个组合耗时，不能声称已经分别测得初始化、
权重加载、prefill 和 decode 耗时。失败只能定位到最后完成的组合阶段；没有额外
instrumentation 时不得进一步归因。

runtime 未执行时为 `NOT_RUN`；执行证据不完整、超时或无法可靠分类时为 `UNKNOWN`。
一次成功只适用于该模型、软件、硬件和参数指纹。

## 报告与支持材料

JSON 对象是 text renderer 的事实源。`doctor` 证据包遵循
`metax-preflight-evidence/1`，包含工具与规则集身份、模型和环境指纹、findings、决定、
复现参数及完整性信息。

`export-support` 是原始证据的派生视图。默认省略 `extensions.internal`、主机和用户
身份、绝对路径以及 runtime stdout/stderr/traceback，只保留支持沟通所需的结论、
稳定技术事实、摘要和来源报告摘要。

## 模块与依赖方向

```text
CLI / orchestration
├── reporting
│   ├── text / JSON
│   └── support export
├── runtime adapter（doctor 可选）
├── checks + packaged ruleset
├── metax facts / capability preview
└── model facts
        ↓
     domain models / util
```

领域模型、静态解析和规则集加载不能依赖 CLI 或 GPU runtime。目标支持数据进入版本化
规则集或 capability manifest，不能散落在命令处理代码中。

## 安全边界

- 不默认联网、探测 GPU、加载模型或运行推理；
- 不执行 checkpoint 内的 Python 代码或默认开启 `trust_remote_code`；
- 不修改模型文件、系统环境或官方 MetaX 软件栈；
- 不在公开输出中保留凭据、主机身份、绝对路径或原始私有日志；
- 不把模型权重和原始 GPU 证据提交到仓库；
- 只写入用户指定的窄范围目录，已有 support 目录不被覆盖。
