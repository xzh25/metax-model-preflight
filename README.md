# MetaX Model Preflight

> **Experimental and unofficial.** Results apply only to the exact model,
> software stack, hardware, and parameters recorded in the report. A successful
> smoke test is not a production deployment guarantee.

MetaX Model Preflight 是面向 MetaX C500 的模型部署预检工具。它在完整部署之前检查
模型结构、量化参数、软件栈、硬件环境和机器可读的 kernel 能力，并把检查过程保存为
可复现的证据报告。

这是实验性工具，不是 MetaX、vLLM-MetaX、mcoplib 或 kernel 团队发布的官方兼容性
认证。默认命令只走 CPU 安全路径：不会探测 GPU、不会初始化 vLLM，也不会因为缺少 GPU
而把结果误判为成功。

当前公开命令是 `metax-model-preflight`。`vllm-metax doctor` 仅是可能与上游讨论的
集成入口名称，不是 vLLM-MetaX 已提供的官方命令。

## 分层结论

规则和内部阶段继续使用严格的 `PASS / FAIL / UNKNOWN`。公开报告另外给出：

| 字段 | 状态 |
| --- | --- |
| `static_model`、`environment_match` | `PASS / FAIL / UNKNOWN` |
| `capability_match` | `SUPPORTED / UNSUPPORTED / UNDECLARED` |
| `runtime_smoke_eager`、`runtime_default_path` | `PASS / FAIL / UNKNOWN / NOT_RUN` |
| `final_decision` | `BLOCKED / UNKNOWN / NO_KNOWN_BLOCKER / OBSERVED_RUNTIME_PASS` |

`NO_KNOWN_BLOCKER` 只表示已执行检查没有发现确定阻断；`OBSERVED_RUNTIME_PASS` 只表示
报告记录的精确组合完成了限定 runtime。两者都不是生产部署认证。缺失、冲突、未分类或
不可信的证据保持 `UNKNOWN`。

## 快速开始：CPU 阶段

要求 Python 3.10 或更高版本：

```bash
./scripts/bootstrap_cpu.sh
source .venv/bin/activate
metax-model-preflight doctor /path/to/model \
  --output-dir artifacts/cpu/example
```

也可以不用 console script：

```bash
python -m metax_model_preflight doctor /path/to/model \
  --output-dir artifacts/cpu/example
```

指定能力清单：

```bash
metax-model-preflight doctor /path/to/model \
  --capabilities data/capabilities/c500-provisional.json \
  --output-dir artifacts/cpu/example-with-capabilities
```

`c500-provisional.json` 是 schema-valid 的占位材料，不是 MetaX、mcoplib 或 kernel 团队的
官方能力声明。未知字段仍然产生 `UNKNOWN`。

`data/capabilities/c500-observed-20260725.json` 则由两次真实 C500 runtime PASS
派生，只记录固定 revision 的 Qwen2.5 0.5B GPTQ/AWQ、4 bit、group 128、TP1 和当时的
精确软件环境。它的 authority 是 `observed`，coverage 均为 `partial/unknown`，不是官方
或通用支持矩阵；其他模型、revision、TP、dtype、packing 或软件版本仍为 `UNKNOWN`。
对应的可提交观测索引见 [cases/README.md](cases/README.md)。

默认模型输入应是本地目录或已存在于 Hugging Face 缓存中的快照。项目不建设模型下载
系统，也不会在没有显式选择的情况下下载大模型。

CPU 阶段的停止点是：

1. 开发依赖安装完成；
2. lint、CPU 测试和 CLI smoke 通过；
3. 模型静态扫描能够生成证据目录；
4. 未执行的 runtime 路径明确记录为 `NOT_RUN`；
5. 停止操作，等待 C500 GPU 被显式启动。

详细步骤见 [CPU 工作流](docs/cpu-workflow.md)。

## 复核已保存报告

证据目录可以在之后重新检查：

```bash
metax-model-preflight check-report artifacts/cpu/example/report.json
```

工具会从公开报告的 `model.source`、`capability.snapshot_artifact` 和保留的内部来源定位原
模型与能力清单，并重新采集当前环境；同时校验公开 report schema 和同目录
`manifest.json` 中每个证据文件的大小与 SHA-256。路径已经移动时可显式覆盖：

```bash
metax-model-preflight check-report artifacts/cpu/example/report.json \
  --model /new/path/to/model \
  --capabilities /new/path/to/capability.json
```

报告有效性状态与 CLI 退出码为：

| 状态 | 退出码 | 含义 |
| --- | ---: | --- |
| `VALID` | 0 | 所有可比 staleness inputs 与当前对象一致 |
| `STALE` | 2 | 至少一项已有的模型、环境、能力、规则或工具指纹发生变化 |
| `UNKNOWN` | 3 | 报告或当前对象缺少可比较证据 |

报告有效性和 `final_decision` 是两套不同状态：`VALID` 的报告仍然可以记录
`BLOCKED` 或 `UNKNOWN`。schema 非法、manifest 缺失或证据摘要不一致时固定返回
`UNKNOWN`，不会把被改写的报告标成有效。

若原报告使用了 `--probe-hardware`，复核时也必须显式传入该选项：

```bash
metax-model-preflight check-report artifacts/gpu/example/report.json --probe-hardware
```

省略时工具不会调用 `mx-smi`，当前硬件指纹因缺少可比证据返回 `UNKNOWN`，不会把“未探测”
误报为硬件已经变化的 `STALE`。

## 回归案例验收切片

历史失败可直接回放当前最小 runtime 分类器；known-good 指标必须同时提供仓库外保留的
完整证据目录，不能只相信 case 中预填的 PASS：

```bash
metax-model-preflight evaluate-cases \
  --cases-dir cases \
  --artifacts-dir artifacts
```

命令会校验 case schema、artifact SHA-256、公开 report schema、完整 bundle manifest、
四段 runtime PASS、模型 revision/结构指纹、环境和 Git build revision，再输出逐案例
JSON、runtime failure recall、known-good false-block rate 及更严格的流程阻断率。未提供
外部证据时 known-good 阈值固定不通过。该指标只覆盖已提交且带来源的案例切片，不代表
未收集生产故障或其他模型家族的总体覆盖率。

## GPU 阶段

只有在 C500 已经启动、模型和运行时均准备完成后，才运行：

```bash
METAX_PREFLIGHT_ENABLE_GPU=1 \
  ./scripts/run_gpu_validation.sh /path/to/model \
  --capabilities /path/to/reviewed-capability.json
```

包装器会自动追加 `--probe-hardware --run-runtime`。没有
`METAX_PREFLIGHT_ENABLE_GPU=1` 时，它会在任何硬件探测和 Python 导入之前拒绝执行。
本仓库的常规 CPU 检查不会调用这个脚本。

详见 [C500 GPU 验证](docs/gpu-validation.md)。

## 检查内容

- 解析本地模型目录或 Hugging Face 快照 revision；
- 读取 `config.json` 和量化配置；
- 仅读取 safetensors header，提取 tensor 名称、shape 和 dtype；
- 核对 index、shard、量化声明与权重布局；
- 采集驱动、MACA、PyTorch、vLLM-MetaX、mcoplib 等环境信息；
- 根据带来源与权威等级的能力清单匹配 GPTQ/AWQ 参数；
- 在显式解锁后进行最小初始化、prefill 和 decode；
- 输出文本摘要、JSON 报告、指纹和复现命令。

## 明确不做

- 不实现模型下载或缓存系统；
- 不转换、重新量化或修复模型；
- 不替代 safetensors、Hugging Face Hub、vLLM-MetaX 或 GPU 调度平台；
- 不把经验性猜测包装为 MetaX kernel 官方支持结论；
- 不在 CPU 默认路径导入或初始化 GPU 运行时。

## 根目录功能索引

顶层按“实现、契约、验证、操作、依据”分区，借鉴参考工作区容易追溯实验材料的优点，
但本仓库保持为一个独立软件项目：

| 路径 | 职责 | 边界 |
| --- | --- | --- |
| `src/` | 可安装的 `metax_model_preflight` Python 包，包括 CLI、分层评估、静态扫描、MetaX 环境、规则、runtime 和报告 | 不保存一次性实验脚本、模型权重或远端凭据 |
| `tests/` | CPU 单元、schema contract、小型集成、历史回归和显式 C500 GPU 测试 | GPU 测试必须有 marker 和门禁；大模型不作为 fixture 提交 |
| `data/` | 工具读取的版本化 capability manifest，包括 provisional 占位和 exact observed 观测 | observed 也不是官方或穷举支持矩阵，未覆盖组合保持 `UNKNOWN` |
| `schemas/` | capability、evidence report 和 regression case 的 JSON Schema | 是公开数据契约；不兼容修改必须升级版本 |
| `docs/` | 架构、CPU/GPU 流程、开发、数据契约和远端 runbook | 长期有效的说明放这里，不堆叠原始终端日志 |
| `scripts/` | 仓库内的高层入口：CPU 环境搭建、CPU 检查、显式 GPU 验证和远端 A/B 基线 | 默认本机、窄范围且可重复；GPU 脚本必须显式解锁 |
| `tools/` | 面向维护者的辅助工具，目前 `tools/remote/` 负责默认 dry-run 的 SSH/传输编排 | 不绕过 SSH host-key，不内置密码、主机或 root 登录信息 |
| `constraints/` | CPU 开发和官方 MetaX runtime 的 pip 兼容边界 | 不是 lockfile；不接管官方 torch、vLLM、triton、mcoplib |
| `cases/` | 历史失败与 observed known-good 的脱敏 manifest、期望 finding、证据 digest 和来源索引 | 不提交受限数据、完整权重、原始私信或不可复核的传闻 |
| `examples/` | 可由标准库生成的小型合成 fixture 和脱敏示例报告 | 不包含第三方模型权重或私有环境信息 |
| `.github/` | CPU CI、Issue 表单和仓库协作配置 | 不保存本机配置、凭据或运行产物 |
| `MetaX_Model_Preflight_项目说明书.md` | 项目成立依据、首期范围、验收条件和停止投入条件 | 保留为原始需求基线；实现细节以代码、schema 和版本化文档为准 |
| `pyproject.toml` | 包元数据、依赖、console entry point、pytest marker 和 ruff 配置 | 新的运行依赖与入口必须先在这里声明 |
| `README.md` | 首次进入仓库的起点和操作地图 | 保持简洁；细节链接到对应 runbook |

常用入口：

- 面向评委的项目亮点与事实说明：[docs/项目亮点与技术说明.md](docs/项目亮点与技术说明.md)
- 架构边界：[docs/architecture.md](docs/architecture.md)
- CPU 前期搭建：[docs/cpu-workflow.md](docs/cpu-workflow.md)
- C500 实测：[docs/gpu-validation.md](docs/gpu-validation.md)
- 官方环境采集适配：[docs/environment-collector-adapter.md](docs/environment-collector-adapter.md)
- Preflight / 直接 vLLM A/B 基线：[docs/ab-benchmark.md](docs/ab-benchmark.md)
- 2026-07-26 价值验证基线：[docs/价值验证基线-20260726.md](docs/价值验证基线-20260726.md)
- 2026-07-25 实测矩阵：[docs/validation-results-20260725.md](docs/validation-results-20260725.md)
- 开发与测试：[docs/development.md](docs/development.md)
- 贡献指南：[CONTRIBUTING.md](CONTRIBUTING.md)
- 安全报告：[SECURITY.md](SECURITY.md)
- CPU 合成样例：[examples/README.md](examples/README.md)
- 远端同步与默认 dry-run：`docs/remote-workflow.md`
- 回归案例与观测索引：[cases/README.md](cases/README.md)
- 2026-07-25 exact C500 观测能力：`data/capabilities/c500-observed-20260725.json`

本项目工作区使用“源码、执行记录、轻量日志和远端恢复索引”分区：

- 不在仓库内嵌套 vLLM-MetaX 或其他上游 Git 仓库，开发时使用仓库外的独立 checkout /
  git worktree；
- 不提交 `artifacts/`、`evidence/`、`logs/` 等生成物；
- 不提交虚拟环境、模型权重、远端源码压缩包或大体积系统快照；
- 需要长期保留的结果转成脱敏 case manifest、小型 fixture、指纹和可复现命令；
- 需要临时保留的完整日志和大证据包放在受控外部存储，并在 case 中记录引用。

## 安全与可复现性

- 配置、报告和命令行不得包含密码、token 或 cookie；
- 远端连接使用受管 SSH 参数和 host-key 校验，secret 文件位于仓库外；
- GPU、网络下载和远端写入均要求显式解锁；
- 每次 GPU 运行使用新的输出目录，避免覆盖旧证据；
- 模型、软件、硬件和能力清单都进入指纹，环境变化后旧报告应被标记为失效；
- `artifacts/`、`evidence/`、日志和本地 secret 已由 `.gitignore` 排除。

## License

Apache License 2.0，见 [LICENSE](LICENSE)。
