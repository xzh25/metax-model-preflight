# 首期规则目录

机器可读规则目录位于：

```text
data/rules/catalog.json
```

首期规则 ID 一经发布不得改变含义。规则算法可以修复，数据可以更新，但同一个 ID 不能被重新用于另一个问题。

## 1. 规则清单

| Rule ID | 阶段 | 判定类别 | 检查内容 |
|---|---|---|---|
| `MXPF-MODEL-001` | capability_match | capability_membership | 量化算法支持性 |
| `MXPF-MODEL-002` | capability_match | capability_membership | 模型架构支持性 |
| `MXPF-QUANT-001` | capability_match | capability_membership | bits 支持性 |
| `MXPF-QUANT-002` | capability_match | capability_membership | group size 支持性 |
| `MXPF-QUANT-003` | capability_match | capability_membership | packing layout 支持性 |
| `MXPF-QUANT-004` | capability_match | capability_membership | scale dtype 支持性 |
| `MXPF-QUANT-005` | capability_match | capability_membership | compute dtype 支持性 |
| `MXPF-QUANT-006` | capability_match | capability_membership | zero-point 模式支持性 |
| `MXPF-QUANT-007` | capability_match | capability_membership | GPTQ desc_act 支持性 |
| `MXPF-WEIGHT-001` | static_model | structural_invariant | tensor 命名与集合完整性 |
| `MXPF-WEIGHT-002` | static_model | structural_invariant | packed tensor shape 一致性 |
| `MXPF-WEIGHT-003` | static_model | structural_invariant | 配置与实际权重一致性 |
| `MXPF-ENV-001` | environment | version_matrix | 软件栈版本组合 |
| `MXPF-KERNEL-001` | environment | runtime_inventory | 必需 kernel 可用性 |
| `MXPF-RESOURCE-001` | environment | resource_estimate | 最小运行显存容量 |

目录恰好包含首期要求的 15 条规则。它定义检查契约，不声明任何未经确认的 C500 支持数值。

`MXPF-000-RESOLUTION` 与 `MXPF-016-RUNTIME` 保留给输入解析和最小运行流程 finding；二者可以出现在报告和回归案例中，但不计入“15 条首期兼容规则”。其他流程性状态优先通过 stage `reason_code` 表达，不临时发明新的业务规则 ID。

## 2. 规则对象

每条规则包含：

| 字段 | 含义 |
|---|---|
| `rule_id` | 稳定规则 ID |
| `title` | 人类可读标题 |
| `stage` | 所属检查阶段 |
| `category` | 报告 finding 类别 |
| `decision_category` | 判定方法类别 |
| `scope` | 适用算法或模型范围 |
| `input_fields` | 需要读取的标准化字段 |
| `decision.pass_when` | PASS 的充分条件 |
| `decision.fail_when` | FAIL 的确定性条件 |
| `decision.unknown_when` | 必须 UNKNOWN 的情况 |
| `remediation` | 给使用者的修复建议 |
| `data_source_requirements` | 每个事实允许的来源等级和缺失行为 |

目录中的 decision 是实现契约和审阅依据，不是需要在运行时 `eval` 的表达式。实现应使用明确的类型化逻辑，不能执行目录中的自然语言或任意代码。

## 3. 判定类别

### capability_membership

比较模型事实与 capability。必须遵守：

- profile 上下文优先于扁平列表；
- 不把扁平维度做笛卡尔积；
- provisional 不产生 capability PASS/FAIL；
- 非 exhaustive 列表未命中时 UNKNOWN；
- 负向判定需要足够权威和完整的来源。

### structural_invariant

直接检查本地配置、safetensors header 和已验证格式契约。

当存在数学上或结构上的直接矛盾时，可以不依赖 C500 GPU 提前 FAIL。若格式变体本身无法识别，则必须 UNKNOWN。

### version_matrix

比较当前精确软件版本组合与可信兼容矩阵。只比较版本字符串但不知道其语法、适用版本或组合关系时必须 UNKNOWN。

### runtime_inventory

检查当前环境真实存在的 kernel feature。能力文档说“支持”不等于当前安装环境真的存在；应优先使用成功且可复核的 inventory/probe。

`MXPF-KERNEL-001` 不接受“任意非空列表”作为成功证据。首期可审计 inventory
契约至少包含：

```json
{
  "producer": {"name": "mcoplib 或正式 probe 名称", "version": "版本"},
  "probe_executed": true,
  "complete": true,
  "required_features": ["feature.name"],
  "features": [
    {"name": "feature.name", "state": "available"}
  ]
}
```

`producer` 也可使用非空稳定字符串；对象形态更适合同时记录版本。Capability 中的
`kernel_features[].parameters.required_for` 负责把 feature 绑定到模型上下文，例如
`quantization_algorithms`、`model_architectures` 和 `bits`，其 `source_ids` 必须
链接到可审计来源。只有 effective authority 为 official/verified、kernel coverage
为 exhaustive、inventory 的 `required_features` 与当前模型所需集合完全一致，而且
每个 feature 都有唯一明确状态时，规则才可 PASS。

无 producer、probe 未完成、inventory 不完整、旧式裸列表、required feature
未声明或未对齐、重复/未知 feature 状态都返回 UNKNOWN。只有完成上述对齐后，逐项
记录明确报告 `missing` / `unavailable` 等缺失状态时才可 FAIL。

### resource_estimate

使用版本化估算器和实际设备容量。权重文件大小不是完整显存需求，仍需考虑运行配置、KV cache、workspace、并行策略和安全余量。

## 4. 数据来源要求

每个 `data_source_requirements` 项包含：

- `fact`：需要证明的事实；
- `accepted_authorities`：允许的最低证据类型；
- `must_be_exhaustive_for_negative`：做负向结论时是否必须证明集合完整；
- `missing_result`：缺失时固定为 UNKNOWN。

能力相关事实通常要求 `official` 或 `verified`。模型文件和当前环境探测属于 `observed`，但必须能引用实际 evidence。

一个来源满足 authority 并不自动满足规则。还要检查：

- 目标 GPU；
- 软件版本；
- 模型架构；
- 量化算法；
- profile 参数；
- lifecycle；
- coverage。

## 5. 首期规则的安全边界

以下规则可以在 CPU 阶段依据直接结构证据产生 FAIL：

- `MXPF-WEIGHT-001`
- `MXPF-WEIGHT-002`
- `MXPF-WEIGHT-003`

前提是格式契约已经验证，且不是靠猜测识别格式。

### `MXPF-WEIGHT-002` 的目标 TP 版本边界

该规则仍是一个 ID；目标 TP 检查是 packed tensor shape 契约的一部分，不新增规则数量。
当前硬判定仅覆盖以下条件的交集：

- GPTQ 且 `group_size` 为正整数；
- `architectures[0] == Qwen2ForCausalLM` 且 `model_type == qwen2`；
- tensor 名称完整匹配
  `model.layers.N.self_attn.o_proj` 和 `model.layers.N.mlp.down_proj`；
- config 层数、hidden/intermediate/head 维度与每组 packed tensor shape 可以互相验证；
- 当前执行环境为稳定 vLLM `0.17.x`；
- 目标 `tensor_parallel_size` 为明确正整数。

依据的版本契约是 vLLM 0.17
`GPTQLinearMethod.create_weights` 对
`input_size_per_partition % group_size == 0` 的要求。以已观测的 Qwen2.5 GPTQ
checkpoint 为例，hidden input 为 896，TP2 后为 448，`448 % 128 == 64`，因此可以在
加载完整权重前确定性 FAIL；TP1 不触发分区检查。

来源记录：上游位置为
`vllm/model_executor/layers/quantization/gptq.py::GPTQLinearMethod.create_weights`；
远端复现实验报告 ID 为 `20260725T140527Z-c258b1c829`。

vLLM 版本缺失、不是稳定 0.17.x、架构或 row-parallel 命名不明确、层覆盖不完整、维度
不能由 config 与 tensor 双向确认时，目标 TP 子检查固定返回 UNKNOWN。扩展到其他版本、
架构或布局前，必须重新核对上游实现并增加真实正负案例，同时升级 ruleset version。

以下规则在只有 `c500-provisional.json` 时通常为 UNKNOWN：

- 所有 `MXPF-MODEL-*` capability 匹配；
- 所有 `MXPF-QUANT-*` capability 匹配；
- `MXPF-ENV-001` 的版本矩阵部分；
- `MXPF-KERNEL-001`；
- `MXPF-RESOURCE-001` 中缺少可信估算或实际设备数据的部分。

这正是预期行为，不应通过填入猜测值来减少 UNKNOWN。

## 6. Finding 输出

规则执行结果应写入 report finding：

```json
{
  "finding_id": "本次报告内唯一-ID",
  "rule_id": "MXPF-QUANT-002",
  "status": "UNKNOWN",
  "category": "capability_match",
  "severity": "warning",
  "message": "没有权威 group size 能力数据。",
  "inputs": {},
  "evidence_refs": [],
  "source_ids": [],
  "remediation": "获取当前 mcoplib/kernel 的机器可读能力描述。",
  "details": {}
}
```

示例只说明报告结构，不代表该规则在任何具体模型上的实际结果。

## 7. 规则演进

新增规则时：

1. 选择新的、未使用过的 ID；
2. 明确 scope 和阶段；
3. 列出标准化输入字段；
4. 分别写清 PASS、FAIL、UNKNOWN；
5. 写明来源要求；
6. 添加至少一个正例、负例和证据缺失例；
7. 增加 ruleset version；
8. 旧报告因 ruleset 变化按策略标记 STALE。

修改规则时：

- 修复同一语义下的实现缺陷可以保留 ID；
- 改变判定含义或来源门槛时应升级 ruleset；
- 完全不同的问题必须使用新 ID；
- 废弃 ID 只能标记 deprecated，不能重新分配。

## 8. 与回归案例的关系

回归案例使用 `schemas/regression-case.schema.json`，并通过：

- `required_findings`
- `forbidden_rule_ids`
- `expected.final_status`
- `metrics`

验证规则行为。

历史失败案例应计入 `failure_recall`，已知可运行案例应计入 `false_block_rate`。synthetic 案例可以验证解析和边界条件，但不能代替真实历史案例完成验收指标。
