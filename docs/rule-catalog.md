# Route B 规则目录

## 生命周期

Route B 对外稳定的静态规则只有三条：

| Rule ID | 检查内容 | 硬判定来源 |
|---|---|---|
| `MXPF-WEIGHT-001` | GPTQ/AWQ tensor 精确命名、必需成员和七投影分组 | config、index、safetensors header |
| `MXPF-WEIGHT-002` | packed tensor shape 及目标 TP 输入、输出和 head 拓扑 | 格式不变量和版本化 TP 契约 |
| `MXPF-WEIGHT-003` | config、量化格式、index、shard 和实际权重一致性 | checkpoint 内可交叉核验的事实 |

`stable` 表示 rule ID、适用范围和证据门槛受版本管理，不表示每个输入都能得到 PASS 或
FAIL。解析器不认识的格式、缺失字段和契约未覆盖的组合仍为 `UNKNOWN`。

`data/rules/catalog.json` 保留规则对象契约；Route B 的目标版本数据随 Python 包发布在：

```text
src/metax_model_preflight/data/route_b_ruleset.v1.json
```

该规则集同时保存 Qwen2 量化投影层覆盖契约。每个
`model.layers.<N>` 必须能核对 `q_proj`、`k_proj`、`v_proj`、`o_proj`、
`gate_proj`、`up_proj` 和 `down_proj` 七组量化投影；层数来自
`num_hidden_layers`。缺少层数、整层或完整投影组时不能得到静态 `PASS`，当前按证据不足
返回 `UNKNOWN`。这一布局契约引用固定 revision 的 Transformers Qwen2 实现并记录源码
SHA-256。

当前命名契约只接受精确小写 suffix `.qweight`、`.qzeros`、`.scales`。大小写变体和
`qzero/zeros/scale/packed_weight` 等别名没有被证明等价，不能自动归一化为稳定格式，
相关结论为 `UNKNOWN`。七投影覆盖不等于整个 checkpoint 完整性：`embed_tokens`、norm、
`lm_head` 等非量化权重不在本规则的完整性检查范围内。

## GPTQ/AWQ 格式契约

稳定 lint 的正向格式范围为：

| family | 配置契约 | tensor dtype |
|---|---|---|
| GPTQ | `bits=2/4/8`、正 `group_size`、`desc_act` 为 boolean | `qweight/qzeros` 为 I32；`scales` 为 F16/BF16/F32 |
| AWQ | `bits=4`、正 `group_size`、`zero_point` 为 boolean；不要求 `version` | `qweight/qzeros` 为 I32；`scales` 为 F16/BF16/F32 |

缺失稳定契约要求的 canonical 字段或 tensor 可以构成已覆盖格式内的 `FAIL`；字段类型、
显式 packing、per-module override、bits、dtype 或值落在未审阅变体时为 `UNKNOWN`，不会
借用相近格式得出 `PASS`。

GPTQ 的 `dynamic`、`modules_in_block_to_quantize`、`lm_head`，以及 AWQ 的
`modules_to_not_convert` 在非空时超出当前稳定子集，结果为 `UNKNOWN`。规则集中记录的
`checkpoint_format` 识别值只是本工具的版本化 lint 边界，不表示上游提供了同名的官方
枚举，也不构成 MetaX runtime 支持声明。

## Capability preview

下列规则保留在高级 `doctor` 报告中，但当前生命周期为 preview：

| Rule ID | 内容 |
|---|---|
| `MXPF-MODEL-001/002` | 量化算法、模型架构能力匹配 |
| `MXPF-QUANT-001..007` | bits、group size、packing、dtype、zero-point、desc_act |
| `MXPF-ENV-001` | 软件版本组合 |
| `MXPF-KERNEL-001` | 当前环境 kernel inventory |
| `MXPF-RESOURCE-001` | 运行资源估算 |

preview capability 不能替代三条稳定静态规则。provisional 数据不能独立产生支持或拒绝；
非 exhaustive 列表未命中为 `UNKNOWN`。这些规则需要单独的证据审阅和生命周期提升，
才能进入稳定 lint 面。

`MXPF-000-RESOLUTION` 和 `MXPF-016-RUNTIME` 是流程 finding，不属于稳定静态规则。

## `MXPF-WEIGHT-002` 的目标 TP 契约

规则集 `metax-route-b-static/1.0.0` 当前包含一个目标 TP 契约：

| 字段 | 覆盖范围 |
|---|---|
| contract ID | `qwen2-linear-input-partition-v1` |
| 量化 family | GPTQ、AWQ |
| 架构 | `Qwen2ForCausalLM` 且 `model_type=qwen2` |
| 目标 vLLM | `0.17.0`、`0.18.0`、`0.19.0`、`0.20.0` |
| row-parallel | 每层 `self_attn.o_proj`、`mlp.down_proj` |
| column-parallel | 每层 `self_attn.q_proj/k_proj/v_proj`、`mlp.gate_proj/up_proj` |
| input group | TP1 为全部七投影 full input；TP>1 按 row/column input partition |
| packed output | 按 `32 / bits` 检查各目标 output partition |
| head topology | attention heads 对 TP 的整除，以及 KV head partition/replication |

版本只接受稳定 `X.Y.Z`，可带 `+local` 后缀；选择时使用规范化后的精确版本，不按范围
猜测。无论 TP1 还是 TP>1，稳定 lint 要得到 `PASS` 都必须通过显式参数或已安装
distribution metadata 取得精确且受覆盖的目标版本。

得到确定结论前必须同时满足：

1. 通过显式参数或已安装 distribution metadata 取得版本，并精确命中上述 family 和
   目标 vLLM 版本；
2. config 明确声明 Qwen2 架构和层数；
3. 所有层的七组量化投影完整且 canonical tensor 名称、格式和 dtype 在稳定范围内；
4. packed shape 与 config 的 input/output 维度可以核验；
5. 正 group size、bits、attention heads、KV heads 和 head dimension 足以应用契约。

TP1 检查七个投影的 full-input group 与 packed output。TP>1 检查 row/column input
partition、各投影 output packing、attention-head 整除及 KV head 的分区或复制。任一
已覆盖约束出现确定性矛盾时为 `FAIL`；全部约束成立才可支持 `WEIGHT-002 PASS`。目标
版本缺失或未覆盖、架构不适用、层覆盖不完整或维度不可核验均为 `UNKNOWN`。

该规则的 PASS 只证明 checkpoint 满足被检查的静态 shape 契约，不证明 C500 runtime
可用。扩展 vLLM 版本、模型架构、命名布局或约束种类前，必须审阅对应源码、增加正负及
缺证据案例，并提升 ruleset version。

## 固定源码证据链

规则集对每个目标版本分别记录 vLLM-MetaX `0.17.0` 至 `0.20.0` tag 的完整 commit、
GPTQ/AWQ adapter URI 和整文件 SHA-256；同时记录相应 vLLM release 的
`base_config.py`、GPTQ/AWQ 实现、`weight_utils.py`、`config/model.py`、
`linear.py` 与 `qwen2.py` 的固定 commit、URI 和整文件 SHA-256。

这些记录证明的关系是：MetaX adapter 继承同版本上游的
`GPTQConfig/AWQConfig` 与 `GPTQLinearMethod/AWQLinearMethod`，且没有定义
`from_config`、`get_config_filenames` 或 `create_weights`，因此本规则使用上游的配置
读取和初始 checkpoint shape 契约。MetaX adapter 另行覆盖量化方法选择、加载后处理或
`apply` 等运行路径；规则集不声称 MetaX 插件与上游核心文件字节一致，也不从这条继承
关系推导 runtime 可用性。静态 `PASS` 仍不能提升为部署认证。

## 三态边界

稳定规则遵循以下顺序：

1. 判断输入是否落在已审阅格式范围；
2. 收集 config、index 和 safetensors header 事实；
3. 检查事实是否完整、相互一致；
4. 只有直接结构矛盾才 `FAIL`；
5. 满足完整正向契约才 `PASS`；
6. 其余情况为 `UNKNOWN`。

`UNKNOWN` 不能改写成 PASS，也不应为了减少 UNKNOWN 填入推测值。静态 lint 未执行
runtime，因此其结论不能升级为 `OBSERVED_RUNTIME_PASS`。

## Finding 与版本演进

一次 `lint` 对每个稳定 rule ID 只输出一个 finding；复合规则的细项保存在该 finding 的
`evidence.subchecks` 中，并按 `FAIL > UNKNOWN > PASS` 聚合。每个 finding 至少包含稳定
`rule_id`、三态结论、事实说明、使用的输入或 evidence、来源及可执行建议。文本与 JSON
必须来自同一 finding 对象。

变更规则时：

- 修复同一含义的实现缺陷可以保留 ID；
- 改变适用范围、判定含义或来源门槛必须提升 ruleset；
- 新问题使用新 ID；
- 废弃 ID 只标记 deprecated，不重新分配；
- 每项稳定变更增加 PASS、FAIL、UNKNOWN 测试；
- synthetic fixture 只验证解析和边界，不能代替真实故障或已知可运行案例。
