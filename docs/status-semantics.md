# PASS / FAIL / UNKNOWN 判定语义

本文定义 MetaX Model Preflight 首期的三态判定契约。它同时适用于单条规则、检查阶段和最终部署结论。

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

## 4. 阶段级判定

报告固定记录四个阶段：

1. `static_model`
2. `environment`
3. `capability_match`
4. `runtime`

通常按以下方式聚合：

- 任一适用规则为确定性 FAIL，则阶段 FAIL；
- 没有 FAIL，且所有必需规则均 PASS，则阶段 PASS；
- 其他情况为 UNKNOWN。

runtime 阶段包含：

- 初始化；
- 最小权重加载；
- 一次 prefill；
- 一次 decode。

四步全部成功才是 runtime PASS。任一步没有执行、证据没有落盘或失败无法可靠分类，runtime 都是 UNKNOWN。只有已归入受支持错误类别且证据完整的失败才是 runtime FAIL。

CPU 或 `static-only` 模式下，runtime 必须记录为：

```text
status = UNKNOWN
reason_code = runtime.not_run
```

不得把“未要求 GPU”写成 runtime PASS。

## 5. 最终判定

基础聚合规则：

1. 发现互相冲突的强证据时，最终状态为 UNKNOWN，`reason_code=evidence.conflict`。
2. 否则，任一必需阶段存在确定性 FAIL，最终状态为 FAIL。
3. 没有 FAIL，但仍缺少证明部署所需的必需证据，最终状态为 UNKNOWN。
4. 只有当前精确模型与环境组合的证据闭环时，最终状态为 PASS。

默认完整模式下，PASS 至少要求：

- 模型身份和结构指纹完整；
- 静态检查没有 UNKNOWN 或 FAIL 的关键项；
- 当前硬件、驱动、MACA、mcoplib、vLLM-MetaX 和 PyTorch 被成功识别；
- capability 匹配有可信正向证据，或完整 runtime 为同一精确组合提供了直接证据；
- 初始化、加载、prefill 和 decode 全部成功；
- 报告证据可定位到本次执行。

完整 runtime PASS 可以证明“该精确模型指纹在该精确环境指纹上完成了最小运行”，即使通用 capability 清单仍是 provisional；它不能被外推为“同类 GPTQ/AWQ 模型均受支持”。

仅静态检查通过时，最终状态必须为 UNKNOWN，而不是 PASS。

最终 `decision.deployable` 与状态保持一致：

| status | deployable |
|---|---|
| PASS | `true` |
| FAIL | `false` |
| UNKNOWN | `null` |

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
vllm-metax check-report /path/to/evidence/report.json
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
