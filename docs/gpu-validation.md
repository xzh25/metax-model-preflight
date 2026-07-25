# C500 GPU 验证

GPU 验证只在用户明确启动 MetaX C500、CPU 阶段已完成且官方运行环境可用后执行。
2026-07-25 的首期实测结果见 [validation-results-20260725.md](validation-results-20260725.md)。

## 前置检查

- CPU 工作流和静态模型检查已经完成；
- 模型权重完整，revision、index 和 shard 已固定；
- 使用 MetaX 官方或经确认的 MACA、torch、vLLM-MetaX、mcoplib 环境；
- 若镜像 backend 依赖 `MACA_PATH`、`LD_LIBRARY_PATH` 等变量，先按镜像说明完整设置；
- `mx-smi` 可用，设备数量与计划一致；
- 模型路径位于远端本地磁盘，本轮不需要下载；
- 有足够磁盘、内存和显存；
- 没有其他未知推理进程占用目标设备；
- 已准备 reviewed 的 capability manifest，或接受 capability 结果为 `UNKNOWN`。

不要使用公共 PyPI torch、triton 或通用 vLLM 覆盖官方 MetaX 运行时。

## 显式门禁

标准入口：

```bash
METAX_PREFLIGHT_ENABLE_GPU=1 \
  ./scripts/run_gpu_validation.sh /path/to/model \
  --capabilities /path/to/reviewed-capability.json
```

可选 pytest 冒烟测试复用同一门禁和包装器，默认跳过。只有同时提供解锁值和已准备好的
本地模型路径（或本地缓存中的模型 ID）才会执行：

```bash
METAX_PREFLIGHT_ENABLE_GPU=1 \
METAX_PREFLIGHT_GPU_MODEL=/path/to/model \
METAX_PREFLIGHT_GPU_CAPABILITIES=/path/to/reviewed-capability.json \
  python -m pytest -m gpu tests/gpu
```

`METAX_PREFLIGHT_GPU_TP_SIZE` 默认是 `1`，`METAX_PREFLIGHT_GPU_TIMEOUT` 默认是
`1800` 秒。测试要求 `decision.final_decision` 为 `OBSERVED_RUNTIME_PASS`，并且
initialization、weight load、prefill、decode 四个 runtime phase 都为 `PASS`。

缺少或错误设置门禁时，脚本以非零状态退出，并且不会：

- 创建输出目录；
- 运行 `mx-smi`；
- 导入项目或 GPU Python 包；
- 初始化 vLLM；
- 加载模型。

包装器固定调用：

```text
metax-model-preflight doctor MODEL --output-dir DIR --probe-hardware --run-runtime
```

用户提供的额外 doctor 参数会继续传递，但包装器拒绝重复指定它管理的
`--output-dir`、`--probe-hardware` 和 `--run-runtime`。为避免把稀缺 GPU 时间用于网络
传输，它也拒绝下载型参数。

## 输出目录

默认目录：

```text
artifacts/gpu/<UTC timestamp>-<pid>/
```

可显式指定：

```bash
METAX_PREFLIGHT_ENABLE_GPU=1 \
METAX_PREFLIGHT_OUTPUT_DIR=/data/metax-preflight-runs/case-001 \
  ./scripts/run_gpu_validation.sh /path/to/model
```

如果目标路径已经存在，脚本会停止而不覆盖。也可以使用安全的 run ID：

```bash
METAX_PREFLIGHT_ENABLE_GPU=1 \
METAX_PREFLIGHT_RUN_ID=case-001 \
  ./scripts/run_gpu_validation.sh /path/to/model
```

选择项目 Python：

```bash
METAX_PREFLIGHT_ENABLE_GPU=1 \
METAX_PREFLIGHT_PYTHON=/data/envs/metax/bin/python \
  ./scripts/run_gpu_validation.sh /path/to/model
```

## 最小 runtime 阶段

运行适配器应依次记录：

1. hardware probe：设备型号、数量、显存、驱动和 MACA；
2. backend 初始化；
3. 模型配置和最小权重加载；
4. 单请求 prefill；
5. 至少一个 decode token；
6. 正常释放资源。

公开报告把初始化、权重加载、prefill、decode 分成四个 phase check。当前 vLLM 高层 API
在构造 `LLM` 时合并初始化/加载，在一次 `generate(max_tokens=2)` 中合并
prefill/decode，因此工具保存四步状态和两组真实组合耗时；不会虚构无法独立测得的
单步耗时。runtime 只有在四步均为 `PASS`、worker 已记录 workload 完成和清理完成、父
进程观察到 worker 以零退出码正常结束时才可为 `PASS`；保存的 token 数还必须证明至少
发生一次 decode iteration。worker 会在退出前释放其 Python 引用并执行 finalizer；子
进程退出是隔离资源的硬边界，之后仍应由只读 `mx-smi` 核对显存回落。超时、异常、缺阶段、
缺清理记录或没有观察到正常退出均不得提升为 `PASS`。错误分类至少包含：

- 配置或架构不支持；
- quantization/kernel 不支持；
- custom op 缺失；
- 权重 layout/packing 不匹配；
- 软件版本不兼容；
- 显存不足；
- 设备或分布式初始化失败；
- runtime 超时；
- 未分类异常。

适配器尚未实现某一步时，该步和 runtime 阶段必须是 `UNKNOWN`，不能因为进程退出码为
0 就判为 `PASS`。

## 结果判读

- `OBSERVED_RUNTIME_PASS` 要求模型身份、关键静态事实、当前环境和完整 runtime
  形成闭环；它只证明同一精确模型、环境和参数完成了本次最小运行；
- 明确的模型损坏或权威不支持项可以在加载前产生 `FAIL`；
- provisional capability 不足以独立产生 `SUPPORTED` 或
  `OBSERVED_RUNTIME_PASS`；
- OOM 可能是当前设备数量、显存或运行参数问题，报告应说明范围，不能自动推断模型
  在所有 C500 环境均不支持；
- 单次吞吐仅作为本次证据，不作为普遍性能结论。

## 证据检查

运行后核对输出目录中的 JSON、文本摘要和复现信息：

- model revision 和结构指纹；
- 每个 shard 的路径、大小及可用 digest；
- GPU、driver、MACA 和软件组件；
- capability ID、authority、digest 和来源；
- 脱敏后的有效参数；
- runtime 四步状态、可取得的组合耗时和异常；
- 最终 decision 及导致该结论的 finding；
- 报告有效性条件。

证据中不得出现 SSH 密码、Hugging Face token、cookie、Authorization header 或完整私有
环境变量。

## 运行后

确认 doctor 已正常退出，并用平台提供的只读工具检查没有残留 worker。脚本不会自动
kill 进程、删除缓存或清理模型；发生异常时应先保留证据，再按平台 runbook 处理。

远端 GPU phase 的解锁和 dry-run 预览见 `docs/remote-workflow.md`。旧报告在模型、
driver、MACA、vLLM-MetaX、mcoplib、能力清单或工具 revision 变化后应被视为失效并重跑。
