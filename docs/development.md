# 开发指南

## 产品路径

Route B 的开发优先级固定为：

1. `lint`：稳定、CPU-safe 的 checkpoint 静态检查；
2. `export-support`：从既有证据生成可分享的脱敏材料；
3. `doctor`：环境、capability preview 和显式 C500 runtime 证据。

稳定 CLI：

```bash
metax-model-preflight lint MODEL \
  --tensor-parallel-size N \
  --target-vllm-version X \
  --format text
```

`--format json` 使用同一结果对象。高级命令为：

```bash
metax-model-preflight doctor MODEL --output-dir DIR
metax-model-preflight export-support SOURCE --output-dir DIR
```

公开 console script 是 `metax-model-preflight`；模块入口
`python -m metax_model_preflight` 保持等价。会联网、探测 GPU、加载模型或写出目录的
新行为必须显式 opt-in。

## 代码地图

```text
src/metax_model_preflight/
├── cli.py                  lint / doctor / export-support
├── models.py               三态、finding、stage 和聚合
├── model/                  config、index、shard、safetensors metadata
├── checks/
│   ├── rules.py            GPTQ/AWQ 静态规则和 preview 规则
│   └── tp_contracts.py     版本化目标 TP 契约加载与选择
├── data/
│   └── route_b_ruleset.v1.json
├── metax/                  环境事实和 capability preview
├── reporting/              text、JSON、证据和 support export
└── runtime/                doctor 的隔离 GPU worker
```

依赖方向见 [架构说明](architecture.md)。静态模块不得反向导入 runtime。

## 开发环境

```bash
./scripts/bootstrap_cpu.sh
source .venv/bin/activate
./scripts/check_cpu.sh
```

`constraints/cpu.txt` 是依赖边界，不是完整 lockfile。官方 MetaX torch、vLLM、triton 和
mcoplib 由远端基础环境管理，不加入 CPU 默认依赖，也不由本项目自动替换。

本地 CPU 检查不得运行 `mx-smi` 或 vLLM。真实 C500 实验只在显式远端维护窗口执行，
原始权重和日志留在远端。

## 稳定规则开发

稳定静态面只有 `MXPF-WEIGHT-001/002/003`。修改时：

1. 写清适用范围和所需 checkpoint 事实；
2. 分别定义 `PASS / FAIL / UNKNOWN` 的充分条件；
3. 为三种结论增加测试；
4. 目标版本逻辑写入 packaged ruleset，不写临时版本分支；
5. 记录上游源码 revision、URI 和可核验摘要；MetaX release 映射没有完整 provenance
   时只能作为待核验来源，不能写成官方支持结论；
6. 增加 synthetic 边界案例，并在有 GPU 时补真实失败/已知可运行案例；
7. 改变语义或覆盖范围时提升 ruleset version；
8. 同步规则目录和用户示例。

TP1 和 TP>1 的契约选择都优先使用用户给出的目标 vLLM 版本；参数缺失时可读取已安装
distribution metadata，但不能导入 vLLM。两种来源都没有 `0.17.0`、`0.18.0`、
`0.19.0` 或 `0.20.0` 中的精确稳定版本时，稳定 lint 不能得到 `PASS`。family/架构
不适用、层覆盖不全或维度不可核验同样返回 `UNKNOWN`。

首个稳定范围只接受 Qwen2 每层七个量化投影的精确小写
`.qweight/.qzeros/.scales` 命名。GPTQ 正向格式为 dense、`desc_act=false`、bits
`2/4/8`；AWQ 为 GEMM、`zero_point=true`、bits `4`；二者 `qweight/qzeros` 为 I32，
`scales` 为 F16/BF16/F32。TP 契约 ID 为 `qwen2-linear-input-partition-v1`：TP1 核对
全部投影的 full-input group，TP>1 还核对 row/column input、output packing、
attention-head 和 KV partition/replication。当前不检查 embed、norm、`lm_head` 等
非量化权重的完整性。

capability、环境、kernel 和资源规则保持 preview，除非完成独立的来源、coverage、
负向判定和生命周期审阅。provisional 数据不得产生硬支持或硬拒绝。

## 测试分层

```text
tests/              纯函数、CLI、Schema 和小型 safetensors fixture
tests/gpu/          显式解锁的 C500 测试
cases/              脱敏回归案例描述，不含权重
```

CPU 路径应覆盖：

- 包内 ruleset 可加载、来源引用完整且摘要稳定；
- lint 的 text/JSON 一致；
- TP1 与 TP>1 的覆盖版本、缺失/未知版本和不适用架构；
- canonical suffix 与别名/大小写变体，GPTQ/AWQ 格式字段、packed dtype 和 scales dtype；
- row/column input、output packing、attention-head 与 KV partition/replication；
- 三条稳定规则的 PASS、FAIL、UNKNOWN；
- support export 不覆盖既有目录并执行默认脱敏；
- GPU 包缺失时 CLI import 和 test collection 安全。

GPU 测试标记 `@pytest.mark.gpu`，collection 阶段不得无条件导入 torch/vLLM。历史案例
遵循 `schemas/regression-case.schema.json`；synthetic fixture 不计作真实部署证据。

## Runtime 证据

GPU runtime 同时要求：

```bash
METAX_PREFLIGHT_ENABLE_GPU=1 \
  metax-model-preflight doctor MODEL \
  --probe-hardware --run-runtime --output-dir DIR
```

worker 调用高层 `LLM()` 和 `generate()`。它只能报告两个组合边界：

- `init_and_load`；
- `prefill_and_decode`。

不得从这两个调用声称独立引擎内部初始化、权重加载、prefill 或 decode 耗时。需要更细
边界时，先增加明确 instrumentation 和对应证据字段。一次 runtime PASS 不能扩展为某类
模型或软件版本的普遍支持。

## Support export

`export-support` 接受 report JSON 或包含 `report.json` 的证据目录。输出目录必须不存在；
导出实现不得修改源证据。默认策略和复核要求见 [支持材料导出](support-export.md)。

新增保留字段时要同时测试：

- `extensions.internal` 仍被删除；
- host/user/executable identity 不泄露；
- absolute path 和 credential-like value 被脱敏；
- stdout、stderr、traceback 原文不进入导出；
- rule ID、状态、稳定技术事实和来源报告 SHA-256 仍可复核。

## 提交前检查

- [ ] `scripts/check_cpu.sh` 通过；
- [ ] 三态边界、CLI 和 ruleset contract 有测试，包括 TP1 的目标版本门槛；
- [ ] 文档命令与 `--help` 一致；
- [ ] GPU 模块在 CPU import/collection 下安全；
- [ ] runtime 文案没有越过高层 API 的观测边界；
- [ ] support fixture 不含真实凭据、主机名、绝对私有路径或 raw logs；
- [ ] 未提交模型权重、venv、cache、生成证据或远端原始日志；
- [ ] GPU 变更已在远端记录模型、环境、参数和源码 revision。
