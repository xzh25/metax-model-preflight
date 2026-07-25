# 分层状态与最终判定语义

规则和内部阶段继续使用严格三态；公开评估层使用与证据强度相匹配的专用状态，避免把
“未发现阻断”或一次限定 runtime 写成生产可部署。

## 1. 三种状态

### PASS

有足够、可追溯且与当前模型和环境精确匹配的证据，证明被检查事项满足要求。

PASS 不是“没有发现问题”的同义词。未执行检查、缺少 capability、解析器不认识某个字段，都不能因为没有发现错误而 PASS。

### FAIL

存在确定性的、可复核的不兼容或结构错误证据，并且证据来源达到该规则要求。

典型例子：

- 配置声明与实际权重 shape 确定性矛盾；
- 一个可信且声明为 exhaustive 的能力集合明确排除当前组合；
- 当前精确版本组合命中已确认的不兼容规则；
- 完整 kernel inventory 证明必需 kernel 缺失；
- C500 最小运行得到已可靠分类的权重布局或 kernel 错误。

### UNKNOWN

当前证据不足以可靠地产生 PASS 或 FAIL。

典型例子：

- capability 字段为 `null`；
- capability 的 `authority` 为 `provisional`；
- 能力列表是 `partial`，且当前值未命中；
- GPU 尚未启动，runtime 阶段没有执行；
- 模型字段、软件版本或 kernel inventory 不能读取；
- 运行失败属于设备繁忙、探测器异常、超时或无法归类异常；
- 两条强证据互相冲突。

UNKNOWN 不是成功，也不是失败。调用方可以选择在发布流程中阻断 UNKNOWN，但不能把它改写为 FAIL。

## 2. 证据权威等级

能力文件使用以下 `authority`：

| authority | 含义 | 可否单独证明通用支持范围 |
|---|---|---|
| `official` | MetaX、mcoplib、kernel 或其他事实所有者发布的机器可读声明 | 可以，但仍需检查适用版本、上下文和 coverage |
| `verified` | 已由项目维护者依据官方资料或可复现实测复核 | 可以在明确适用范围内使用 |
| `observed` | 某次精确模型与环境组合的实际观测 | 只能证明该次观测范围，不能外推成完整支持矩阵 |
| `provisional` | 占位或待确认信息 | 不能单独产生 capability PASS 或 FAIL |

表中的 authority 是生产者声明。`official` / `verified` 还必须有 issuer、适用性
statement、可审计 source 和当前有效的 lifecycle，才会成为规则使用的 effective
authority。未生效或已过期的 manifest，以及只有内部说明而无法定位原始 evidence
的自声明，均按 UNKNOWN 处理。签名引用可以为空；首期不宣称执行了密码学验证。

正向声明与负向推断不对称：

- 精确 profile 中的正向命中，在来源可信且上下文完整时可以支持 PASS；
- “列表中没有这个值”只有在列表 coverage 为 `exhaustive`，且来源为 `official` 或 `verified` 时才可支持 FAIL；
- `partial` 或 `unknown` 列表中的未命中必须是 UNKNOWN；
- 明确的 `unsupported` 声明可以支持 FAIL，但仍须满足规则的数据来源要求；
- `provisional` 中的值只能用于展示和调试，不能作为阻断依据。

## 3. 规则级判定

每条适用规则必须产生 PASS、FAIL 或 UNKNOWN 之一。

规则执行顺序：

1. 判断规则是否适用于当前模型。例如 GPTQ 专属规则不适用于 AWQ。
2. 收集 `input_fields`。
3. 检查 `data_source_requirements`。
4. 先识别证据冲突，再判断确定性 FAIL。
5. 没有 FAIL 时判断是否满足 PASS 的完整证据要求。
6. 其余情况返回 UNKNOWN，并给出具体 `reason_code`。

不适用的规则不生成 finding，也不使用额外的 `SKIP` 状态。阶段汇总只考虑本次适用的规则。

每个 finding 至少包含：

- 稳定 `rule_id`；
- PASS / FAIL / UNKNOWN；
- 人类可读说明；
- 实际使用的输入摘要；
- evidence 引用；
- capability/source 引用；
- 可操作修复建议。

## 4. 内部阶段与公开评估

内部阶段仍按以下方式聚合：

- 任一适用规则为确定性 FAIL，则阶段 FAIL；
- 没有 FAIL，且所有必需规则均 PASS，则阶段 PASS；
- 其他情况为 UNKNOWN。

公开报告的 `assessment` 使用：

| 字段 | 状态 |
| --- | --- |
| `static_model`、`environment_match` | `PASS / FAIL / UNKNOWN` |
| `capability_match` | `SUPPORTED / UNSUPPORTED / UNDECLARED` |
| `runtime_smoke_eager`、`runtime_default_path` | `PASS / FAIL / UNKNOWN / NOT_RUN` |

`UNDECLARED` 表示可信能力数据没有声明该精确组合；不是支持，也不是不支持。`NOT_RUN`
只表示没有执行该 runtime 路径，不能复用另一条路径的结果。

当前 eager smoke 包含：

- 初始化；
- 最小权重加载；
- 一次 prefill；
- 一次 decode。

四步、worker cleanup 和干净进程退出全部成立才是 runtime PASS。证据不完整、超时或
失败无法可靠分类时保持 UNKNOWN。只有已归入受支持错误类别且证据完整的失败才是 FAIL。

默认执行路径在实现并真实运行前固定为 `NOT_RUN`，不得复制 eager 结果。

## 5. 最终判定

`decision.final_decision` 使用：

| 状态 | 含义 |
| --- | --- |
| `BLOCKED` | 存在确定且可复核的阻断 |
| `UNKNOWN` | 证据缺失、冲突、未分类或不可信 |
| `NO_KNOWN_BLOCKER` | 已执行检查未发现确定阻断，但未证明可运行 |
| `OBSERVED_RUNTIME_PASS` | 精确记录的组合完成了限定 runtime |

强证据冲突优先得到 UNKNOWN。静态、环境、能力或可靠 runtime 阻断得到 BLOCKED。
只有模型身份、C500 环境和完整 runtime 生命周期闭环时才得到
OBSERVED_RUNTIME_PASS；它不能外推为同类模型支持或生产部署认证。

`decision.status` 仅保留为旧客户端兼容投影。`decision.deployable=false` 只用于
BLOCKED；其他结论为 `null`，不再用 `true` 表达生产可部署。

## 6. 证据冲突

出现以下情况时不能静默选择其中一方：

- 静态规则判定 layout 不可能运行，但相同模型/环境指纹的完整 runtime 成功；
- capability 声明支持，但实际 inventory 证明 kernel 不存在；
- 两份同等级且适用范围相同的 capability 给出相反结论；
- 报告中的 revision、文件摘要和 runtime 实际加载路径不一致。

处理方式：

- 最终状态为 UNKNOWN；
- 保存双方 evidence；
- 产生 `evidence.conflict` 原因；
- 交由规则或 capability 维护者复核；
- 不把冲突案例计为正确 FAIL。

## 7. 报告有效性不是部署状态

报告有效性单独使用：

- `VALID`：报告的 staleness inputs 与当前比较对象一致；
- `STALE`：模型、硬件、软件栈、capability、规则集或工具发生了相关变化；
- `UNKNOWN`：无法获得足够信息判断报告是否仍有效。

VALID 不代表部署 PASS；它只说明报告仍描述当前比较对象。相同地，STALE 不会改写旧报告当时的判定，但旧结论不能继续用于当前环境。

使用以下命令重新比较持久化报告：

```bash
metax-model-preflight check-report /path/to/evidence/report.json
```

复核会先校验公开 report schema，再核对同目录 `manifest.json` 中所有证据文件的 size
与 SHA-256。schema 非法、manifest 缺失、文件丢失或摘要不一致时，报告有效性为
`UNKNOWN`；这不是环境变化导致的 `STALE`，而是证据完整性不足。

退出码固定为：VALID `0`、STALE `2`、UNKNOWN `3`。公开 `1.0.0` 报告比较
`validity.staleness_inputs`；早期报告继续读取 legacy `validity.keys`。模型路径优先使用
公开 `model.source`，也兼容 `extensions.internal.model.source.root`；能力清单优先使用
公开 `capability.snapshot_artifact`。路径发生移动时使用 `--model` 和 `--capabilities`
显式覆盖。

硬件探测保持显式授权：若原报告的 `request.options.probe_hardware=true`，复核命令未传
`--probe-hardware` 时不会调用 `mx-smi`。此时当前 `hardware_fingerprint` 不可验证，
有效性返回 `UNKNOWN`；只有再次显式探测并取得可比指纹后，才可能判为 `VALID` 或因确实
发生变化判为 `STALE`。模型、能力清单等其他已取得的确定性变化仍可独立触发 `STALE`。

至少比较：

- 模型 revision 和结构指纹；
- GPU/硬件指纹；
- 驱动、MACA、mcoplib、vLLM-MetaX、PyTorch；
- capability digest；
- ruleset version；
- tool version。

## 8. 验收指标中的 UNKNOWN

建议按以下方式统计：

- 历史失败提前识别率只把正确的 FAIL 计入分子；
- 已知可运行模型错误阻断率只把错误 FAIL 计入分子；
- UNKNOWN 单独报告，不混入 FAIL；
- 若外部发布流程把 UNKNOWN 当作阻断，应另报“流程阻断率”，不能把它称作错误 FAIL 率。
