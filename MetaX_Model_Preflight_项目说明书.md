# MetaX 模型部署预检工具项目说明书

> 文档定位：Route B `v0.1.0` 的正式产品范围与验收基线。`v0.1.0` 已于
> 2026-07-27 从提交 `52fd04c0cf2db4ff6dc7b28e99ca81217f27dff7` 创建 tag 和
> GitHub Release。本文不构成 MetaX、vLLM-MetaX、mcoplib 或 kernel 团队的兼容性
> 声明。历史实测事实见
> [价值验证基线](docs/价值验证基线-20260726.md)，规则边界见
> [Route B 规则目录](docs/rule-catalog.md)。

## 1. 项目名称与入口

**MetaX Model Preflight**

主产品入口：

```bash
metax-model-preflight lint <model> \
  --tensor-parallel-size <N> \
  --target-vllm-version <X.Y.Z>
```

高级证据流保留为 `doctor`；从既有报告生成脱敏支持材料使用
`export-support`。静态 `lint` 是默认产品路径，不探测 GPU、不导入 vLLM，也不运行模型。

## 2. 初始愿景及路线调整

项目最初设想是在模型完整部署前，综合 checkpoint、MetaX 软件栈、kernel 能力和 C500
最小运行结果，给出较通用的“是否可部署”判断，并用历史案例量化提前识别率和误阻断率。

2026-07-26 的止损审计确认了以下边界：

| 原始目标 | 当前结论 | 依据 |
| --- | --- | --- |
| 通用“模型是否可部署”自动判断 | 停止作为产品承诺 | 缺少独立 holdout 和完整、可信的能力矩阵 |
| 独立维护 MetaX 兼容性数据库 | 停止建设 | 未取得上游能力维护责任和机器可读官方数据 |
| 当前样本支持总体识别率、误阻断率和 GPU 成本结论 | `UNKNOWN` | 止损审计时只有 1 个独立真实失败组合；后续 release-candidate 矩阵增加 AWQ 精确组合后，样本仍不足以外推 |
| 确定性 checkpoint 结构 lint | 保留 | 一个 GPTQ TP2 真实故障组合完成过两轮换序 A/B |
| 环境快照、限定 runtime 和证据整理 | 保留为辅助能力 | 结论只适用于报告记录的精确组合 |

因此当前采用 **Route B：部署前静态契约检查 + 可复核证据**。这不是对初始愿景的换名
延续，而是缩小了产品问题：只对有一手来源、可由 checkpoint 事实确定的约束作硬判定；
其余情况保持 `UNKNOWN` 或交给实际 runtime。

## 3. 当前产品目标

给定本地 checkpoint 或已存在于 Hugging Face 缓存中的 snapshot，工具用于：

1. 读取配置、index、shard 列表和 safetensors header，不物化权重 payload；
2. 检查量化 tensor 集合、packed shape、配置与实际权重的一致性；
3. 根据显式目标 TP 和受版本管理的 vLLM 契约检查已覆盖的分区约束；
4. 以稳定 rule ID 输出文本或 JSON finding；
5. 严格区分 `PASS / FAIL / UNKNOWN`；
6. 从高级证据报告导出较小的脱敏支持材料。

默认只解析本地目录或已有缓存。下载缺失 snapshot 必须由使用者显式允许；工具不修改
checkpoint。

## 4. 稳定范围

Route B 当前稳定静态面仅包含：

| Rule ID | 检查对象 |
| --- | --- |
| `MXPF-WEIGHT-001` | GPTQ/AWQ tensor 精确命名、必需成员和七投影分组 |
| `MXPF-WEIGHT-002` | packed tensor shape 及目标 TP 输入、输出与 head 拓扑 |
| `MXPF-WEIGHT-003` | config、量化格式、index、shard 与实际权重的一致性 |

首个版本化 TP 契约限定为 GPTQ/AWQ、Qwen2、vLLM `0.17.0`—`0.20.0` 中列出的精确
稳定版本，contract ID 为 `qwen2-linear-input-partition-v1`。TP1 检查每层七个量化
投影的 full-input group 与 packed output；TP>1 检查 row/column input、packed output、
attention-head 以及 KV partition/replication。扩展版本、架构、量化布局或约束前，
必须补充对应的一手源码依据和正、负、缺证据测试。

格式正向范围为：GPTQ bits `2/4/8` 且 `desc_act` 为 bool；AWQ bits `4` 且
`zero_point` 为 bool，AWQ `version` 不参与稳定契约；二者的 `.qweight/.qzeros` 为
I32，`.scales` 为 F16/BF16/F32。tensor 后缀必须为精确小写
`.qweight/.qzeros/.scales`，别名或大小写变体保持 `UNKNOWN`。

GPTQ 的非空 `dynamic`、`modules_in_block_to_quantize`、`lm_head`，以及 AWQ 的非空
`modules_to_not_convert` 尚未被检查器建模，因此保持 `UNKNOWN`。工具识别的
`checkpoint_format` 拼写不被描述为 upstream vLLM 或 MetaX 的穷尽官方枚举。

七投影覆盖只指 `q_proj/k_proj/v_proj/o_proj/gate_proj/up_proj/down_proj` 的量化
tensor，不检查 `embed_tokens`、norm、`lm_head` 等非量化权重完整性。

官方源码审计确认 vLLM-MetaX 是复用同版本 upstream vLLM 量化实现的 adapter 插件，
不是完整 fork；GPTQ/AWQ 的 `from_config`、`get_config_filenames` 和
`create_weights` 沿用同版本 upstream 实现。`0.17.0`—`0.20.0` 表示静态源码契约的
审阅范围，不表示四个版本都完成了 C500 runtime 验证；现有历史远端 runtime 记录使用的
是 vLLM `0.17.0`。

稳定 rule ID 表示规则含义和证据门槛受版本管理，不表示所有输入都能得到确定结论。
TP1 和 TP>1 都必须取得受覆盖的精确目标版本；目标版本缺失或未覆盖、格式未知、tensor
不完整、维度不可核验时均为 `UNKNOWN`。
静态 `PASS` 只证明该规则覆盖的 checkpoint 契约成立，不证明 C500 runtime 或生产部署
可用。

## 5. 辅助范围

`doctor` 可组合以下高级能力：

- MetaX GPU、驱动、MACA、PyTorch、vLLM-MetaX 和 mcoplib 的环境快照；
- 带来源与权威等级的 capability preview；
- 显式门禁下的 C500 bounded runtime smoke；
- 模型、环境、规则、参数和结果的证据包；
- 既有报告的完整性与失效检查。

这些能力不扩大静态 lint 的稳定判定面。当前 runtime 的 `LLM(...)` 只能记录
“初始化与权重加载”组合阶段，`generate(...)` 只能记录“prefill 与 decode”组合阶段；
没有引擎内部 instrumentation 时，不分别声称四个阶段的独立耗时或边界。

`export-support` 从既有报告或证据目录生成派生副本，默认移除内部扩展、主机与用户身份、
绝对路径、原始 stdout/stderr/traceback，只保留支持沟通所需的结论、稳定事实和摘要。

## 6. 状态与退出语义

规则结论固定为：

- `PASS`：完整证据满足该规则覆盖的具体契约；
- `FAIL`：存在该规则覆盖范围内的确定性矛盾；
- `UNKNOWN`：证据、来源或适用范围不足。

`lint` 退出码约定为 `PASS=0`、`FAIL=1`、命令行用法错误 `=2`、`UNKNOWN=3`。调用方
可以在 CI 中阻断 `UNKNOWN`，但不能将其改写为成功或确定性失败。文本与 JSON 必须来自
同一 finding 数据。

## 7. 明确不做

本项目不建设：

- 通用“模型是否可部署”认证或生产性能保证；
- 独立、长期维护的 MetaX capability/兼容性数据库；
- 模型下载和缓存系统；
- safetensors 底层解析器或通用量化格式框架；
- 模型转换、重新量化或自动修复；
- GPU 调度平台或独立 Web 管理平台；
- 没有一手契约或真实证据支撑的经验规则。

模型执行仍由 vLLM-MetaX 和 MetaX runtime 完成；本工具只提供部署前检查和证据整理。

## 8. 已有证据与未证实事项

早期 Qwen2.5 0.5B GPTQ Int4、TP2 故障完成过两轮换序 A/B：静态检查均报告
`MXPF-WEIGHT-002` 阻断，直接 vLLM 均在量化权重 shape 与 TP 对齐处失败。两轮是同一个
独立失败组合，不能据此估计总体识别率。

`v0.1.0` 发布前的 C500 复核在源码 revision
`c026bcb349fdeb23980fa319d301954a5b32f726` 上完成。在记录的 C500、vLLM `0.17.0`
软件栈和精确 Qwen2.5 0.5B snapshot 下，GPTQ TP1 与 AWQ TP1 的静态 lint 均为
`PASS`，相应 bounded direct runtime 均完成；同一 GPTQ/AWQ snapshot 的 TP2 静态
lint 均为确定性 `FAIL`，相应 bounded direct runtime 也失败。模型 revision、环境、
参数、命令和 digest 保存在远端新证据目录。该 revision 是最终 tag 的祖先；最终 tag
发布后已在同一软件栈和 checkpoint 上再次执行完整六轮 A/B，并额外生成 GPTQ/AWQ
两份 TP1 `doctor` 证据。两份报告的
`tool.build_revision=52fd04c0cf2db4ff6dc7b28e99ca81217f27dff7`，
final decision 均为 `OBSERVED_RUNTIME_PASS`，报告复核均为 `VALID`。TP2 四轮仍是
静态 `MXPF-WEIGHT-002 / FAIL` 与 direct `CONFIGURATION / FAIL` 的对应关系。详细
事实和 digest 见
[`v0.1.0` 最终标签 C500 复验](<docs/v0.1.0最终标签C500复验-20260727.md>)。

这组结果提供两个 family、两个 TP 设置下的四个精确对应关系，只适用于记录的组合。
它不能推导其他模型、revision、TP、量化布局、vLLM 版本或生产负载可用，也不能形成
GPTQ/AWQ 的通用支持矩阵。

目前仍未证实：

- 未见过的真实故障中，稳定 lint 可提前识别的总体比例；
- known-good 模型的总体误阻断率；
- GPTQ/AWQ 之外或 Qwen2 之外的规则泛化；
- 未列入版本化契约的软件版本；
- 官方 kernel 支持矩阵和 capability 的长期维护路径；
- bounded runtime 与生产稳定性、吞吐或时延之间的关系。

上述事项在取得独立证据前均保持 `UNKNOWN`。

## 9. Route B 验收基线

首个 Route B 发布至少应满足：

1. 三条稳定规则均有 `PASS / FAIL / UNKNOWN` 的自动化测试；
2. 规则集随安装包发布，并能追溯同版本 upstream revision、URI、可核验摘要以及
   vLLM-MetaX adapter 的版本对应来源；
3. `lint` 在不安装 GPU runtime 的环境中可运行，文本与 JSON 结果一致；
4. clean、确定性不兼容和证据不足的合成 fixture 可重复生成，但不计作真实 C500 价值
   证据；
5. support export 不包含凭据、身份、绝对路径和原始内部日志；
6. wheel 安装、CLI smoke 和完整 CPU 检查在远端完成；
7. C500 实测固定模型、软件、硬件、参数、源码 revision、退出码和证据摘要，并保存在
   新证据目录；
8. 文档不得把静态 `PASS`、一次 runtime `PASS` 或小样本指标描述为生产认证。

未完成的验收项必须作为未完成事实记录，不能用规划值代替实测值。

截至 2026-07-27，tag 提交的 GitHub Actions 门禁在 Python 3.10、3.11、3.12 上通过，
每组 CPU 结果为 `241 passed`，并完成 wheel/sdist 构建和安装后 wheel smoke。最终
wheel 与 sdist 已随 GitHub Release 发布并记录 SHA-256。发布后工作流又从公开 Release
下载制品、核验摘要，并在干净远端 runner 完成安装、`pip check`、console/module CLI、
包内规则集、四份 JSON Schema 和合成 checkpoint lint。上述 GPTQ/AWQ TP1、TP2 精确
C500 对应实验及最终 tag 发布后复验也已完成，适用关系按第 8 节限定。

## 10. 维护与扩展条件

长期维护以小而可审计为原则。规则变更需要稳定 ID、版本化契约、来源、测试和变更记录；
无法公开的原始 GPU 证据留在受控远端，仓库只提交脱敏 case、摘要和 digest。

只有同时获得新的预先封存独立案例池、direct ground truth、有效 runtime 边界测量以及
明确的 capability 维护或上游接收路径，才重新评估广义部署判断路线。在这些条件未满足
时，Route B 的范围保持不变。
