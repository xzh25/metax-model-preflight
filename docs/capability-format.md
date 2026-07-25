# Capability Manifest 格式

Capability manifest 描述特定 MetaX 硬件和软件栈能够支持什么。它是兼容规则的数据来源，不是由预检工具自行猜测的硬编码列表。

首期 Schema：

```text
schemas/capability.schema.json
```

C500 占位模板：

```text
data/capabilities/c500-provisional.json
```

## 1. 顶层结构

| 字段 | 用途 |
|---|---|
| `schema_version` | 数据结构版本，首期为 `1.0.0` |
| `capability_id` | 稳定能力描述 ID |
| `display_name` | 人类可读名称 |
| `authority` | `official`、`verified`、`observed` 或 `provisional` |
| `authority_details` | 发布者、适用性声明和可选签名引用 |
| `target` | 硬件厂商、产品系列、GPU 型号和拓扑范围 |
| `constraints` | 架构、量化、软件、kernel 和资源约束 |
| `sources` | 每项事实可追溯的来源 |
| `lifecycle` | 创建、更新、生效、过期和替代关系 |
| `notes` | 给使用者看的限制说明 |
| `extensions` | 命名空间化扩展字段 |

Schema 对标准字段使用 `additionalProperties: false`，避免拼写错误被静默接受。实验字段应放进 `extensions`，成熟后再通过新的 schema version 提升为标准字段。

## 2. `null`、空数组和非空数组

三者语义严格不同：

| 值 | 语义 | 默认判定影响 |
|---|---|---|
| `null` | 未知、未声明或当前无法取得 | UNKNOWN |
| `[]` | 明确声明该集合为空 | 只有可信且 exhaustive 的来源才能据此 FAIL |
| 非空数组 | 声明了一组已知值 | 命中可作为正向证据；未命中是否 FAIL 取决于 coverage |

禁止把 `null` 当作空集合，也禁止把空数组当作“尚未填写”。

C500 provisional 模板的 bits、group size、packing、dtype 等字段均为 `null`，因为项目说明书没有给出任何官方支持值。

## 3. Coverage

每个可枚举约束都有对应 coverage：

- `exhaustive`：在声明适用范围内是完整集合；
- `partial`：只列出部分已知值；
- `unknown`：无法判断是否完整。

负向推断必须同时满足：

1. 当前值没有出现在声明中；
2. 对应 coverage 是 `exhaustive`；
3. authority 是 `official` 或满足项目复核要求的 `verified`；
4. 软件版本、GPU 型号、模型架构、算法等上下文完全匹配；
5. source 可追溯。

否则结果必须是 UNKNOWN。

## 4. 扁平约束与 profile

`constraints` 提供以下扁平维度：

- `model_architectures`
- `quantization_algorithms`
- `bits`
- `group_sizes`
- `packing_layouts`
- `scale_dtypes`
- `compute_dtypes`
- `zero_point_modes`

这些列表适合展示和粗筛，但不能假定它们的笛卡尔积均受支持。

例如，某能力文件分别列出两个 bits 和两个 group size，不代表四种组合都受支持。算法、架构、bits、group size、packing 和 dtype 的可用组合必须写入 `quantization_profiles`：

```json
{
  "profile_id": "由数据提供方分配的稳定-ID",
  "quantization_algorithm": "算法名称",
  "model_architectures": null,
  "bits": null,
  "group_sizes": null,
  "packing_layouts": null,
  "scale_dtypes": null,
  "compute_dtypes": null,
  "zero_point_modes": null,
  "parameters": {},
  "source_ids": []
}
```

上例只展示结构，不声明任何 MetaX 支持值。实际 profile 不应保留无来源的猜测。

## 5. 软件、kernel 与已知不兼容

`software_components` 描述组件约束，例如：

- 驱动；
- MACA；
- mcoplib；
- vLLM-MetaX；
- PyTorch。

每个组件包含：

- `name`
- `version_spec`
- `state`
- `source_ids`

`version_spec` 的表达式语法必须由 manifest 生产方记录。在项目统一版本比较约定之前，不要混用 PEP 440、SemVer 和厂商自定义版本语义。

`kernel_features` 描述机器可读 feature 名称、支持状态、参数和来源。预检工具应优先通过 mcoplib/kernel 提供的正式接口生成或验证这些数据。

`known_incompatibilities` 保存有稳定 ID 的不兼容条件。其 `condition` 是可扩展对象；条件语言和版本必须在 `extensions` 中声明。无法识别条件语言时返回 UNKNOWN，不能回退到字符串猜测。

当前实现只识别软件版本条件语言 v1。manifest 必须声明：

```json
{
  "extensions": {
    "metax_model_preflight.known_incompatibility_condition_language": {
      "name": "software_versions",
      "version": "1"
    }
  }
}
```

对应条件的唯一字段是 `versions`，组件名映射到 `==`、`>=`、`<=`
或精确版本表达式：

```json
{
  "condition": {
    "versions": {
      "driver": "==3.8.30",
      "torch": "==2.8.0+metax3.5.3.9"
    }
  }
}
```

`versions` 不能放在 `known_incompatibilities` 条目的顶层；该形状不符合
capability schema。条件语言、形状、版本表达式或当前组件版本无法识别时，
规则返回 UNKNOWN。已能证明至少一个子条件不匹配时，整个合取条件视为未命中。

## 6. Authority 使用规则

### official

由事实所有者直接发布。使用时仍要验证：

- `authority_details.issuer` 和 `statement` 是否非空；
- 是否至少有一个 `vendor_manifest` 或 `vendor_document` 来源，且该来源有
  URI 或 digest，并记录 `retrieved_at`；
- 是否适用于当前 GPU 型号；
- 是否适用于当前软件版本；
- 是否过期；
- coverage 是否 exhaustive；
- manifest 是否完整且未被篡改。

### verified

项目维护者已经完成复核，并能指出官方资料、测试矩阵或可复现实测。应在 `sources` 写清证据。
至少一个来源必须是 vendor 材料、`verified_test`、`runtime_observation` 或
`historical_case`，并有 URI 或 digest 及 `retrieved_at`。只有
`internal_note` 不能把自声明的 `verified` 提升为有效 authority。

### observed

只描述某个精确环境的一次观测。它可以证明该精确组合运行过或某个 kernel 在该环境存在，但不能证明未测试组合不受支持。

### provisional

占位、草案或待确认信息。它的约束不得单独导致 capability PASS 或 FAIL。

### 声明 authority 与有效 authority

`authority` 是 manifest 生产者的声明，不是工具内置的信任根。加载器只有在以下条件
全部成立时，才允许 `official` / `verified` 参与 capability PASS 或 FAIL：

1. `authority_details.issuer` 和 `statement` 非空；
2. 至少存在一个符合上文种类要求、可定位且有获取时间的来源；
3. 当前时间不早于 `valid_from`（若有），且早于 `expires_at`（若有）；
4. `created_at`、`updated_at` 以及生效/过期区间内部一致。

条件不足时，报告保留生产者声明的 authority，同时把 effective authority 降为
非权威，相关规则返回 UNKNOWN。过期 manifest 可以作为历史 evidence 展示，但不能
继续产生 authority PASS 或基于 exhaustive 列表产生 FAIL。

`authority_details.signature` 是可选的 detached-signature 引用，可以为 `null`。
首期加载器不验证密码学身份，也不应把“字段非空”描述成签名已经验证；来源和 issuer
只提供最低限度的可审计 provenance。需要更强信任时，应在上层发布流程配置独立的
签名验证和信任根。

## 7. Source 要求

每个 source 有稳定 `source_id`，并记录：

- 类型；
- 标题；
- URI；
- 内容 digest；
- 获取时间；
- 说明。

这里的“可审计”至少要求 source 有非空 URI 或内容 digest，并记录 `retrieved_at`。
只有标题或内部说明、但无法定位原始材料的 source，不足以让 `official` /
`verified` 成为有效 authority。约束中的 `source_ids` 还应指回真正支持该事实的
source，不能用一条无关来源为整个 manifest 背书。

优先级建议：

1. vendor machine-readable manifest；
2. vendor document；
3. 可复现且经过复核的测试；
4. 当前 runtime observation；
5. 历史案例；
6. 内部说明。

来源优先级不能代替适用范围判断。一份官方文档若没有覆盖当前版本，仍然不能据此 FAIL。

## 8. Provisional C500 模板

`c500-provisional.json` 只确认目标产品系列名称，不确认：

- GPTQ/AWQ 是否支持；
- bits；
- group size；
- packing layout；
- scale/compute dtype；
- zero-point 模式；
- 模型架构；
- kernel feature；
- 软件版本组合；
- 显存或拓扑限制。

因此，CPU 阶段读取该文件时应：

- 正常展示 capability ID 和 provisional 状态；
- 对依赖这些约束的匹配规则返回 UNKNOWN；
- 继续执行不依赖 MetaX 能力事实的确定性静态结构规则；
- 不产生“C500 不支持某参数”的结论。

## 9. 从 provisional 提升

不要直接把 provisional 政名为 official。建议：

1. 获取机器可读官方能力或明确的官方文档；
2. 为每项事实添加 source；
3. 填写精确 target 和 lifecycle；
4. 先建立单个完整 quantization profile；
5. 只有确认集合完整时才设置 `exhaustive`；
6. 用真实 C500 回归案例复核；
7. 分配新的 capability ID 或通过 `supersedes` 建立替代关系；
8. 计算并保存 manifest digest。

一次运行使用的 capability 快照应进入 evidence bundle。之后 capability digest 变化时，旧报告应标为 STALE。

## 10. 本地验证

所有 JSON 文件先做语法校验：

```bash
python -m json.tool schemas/capability.schema.json >/dev/null
python -m json.tool data/capabilities/c500-provisional.json >/dev/null
```

若环境安装了 `jsonschema`，再校验 Schema 和实例：

```bash
python -c 'import json; from jsonschema import Draft202012Validator as V; s=json.load(open("schemas/capability.schema.json")); V.check_schema(s); V(s).validate(json.load(open("data/capabilities/c500-provisional.json")))'
```
