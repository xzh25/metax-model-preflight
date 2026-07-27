# Preflight 与直接 vLLM A/B 基线

`scripts/run_ab_benchmark.py` 对同一模型和 TP 顺序执行静态预检与有界 runtime：

- `preflight`：Route B 主入口 `lint --format json`，只读取模型静态元数据，
  不收集环境或能力信息、不探测 GPU，也不创建 vLLM engine；
- `direct_vllm`：直接调用现有隔离 worker 的
  `vLLM.LLM(..., enforce_eager=True)`，不经过静态预检。

这是一条价值验证基线，不是吞吐 benchmark，也不表示生产部署认证。
`max_model_len` 是 direct runtime 的有界运行参数，静态 lint 不使用该参数。

## 安全门禁

默认命令仅打印 dry-run 计划，不创建目录、不运行 `mx-smi` 或 vLLM：

```bash
python3 scripts/run_ab_benchmark.py \
  --case-id CASE-001 \
  --model /remote/models/example \
  --output /remote/evidence/CASE-001.json
```

远端 GPU 维护窗口内，必须同时提供 `--execute` 和已有环境门禁：

```bash
METAX_PREFLIGHT_ENABLE_GPU=1 \
python3 scripts/run_ab_benchmark.py \
  --case-id CASE-001 \
  --model /remote/models/example \
  --tensor-parallel-size 2 \
  --target-vllm-version 0.20.0 \
  --max-model-len 512 \
  --output /remote/evidence/CASE-001.json \
  --execute
```

`--timeout` 和 `--sampler-interval` 必须是正的有限数字；`NaN` 与正负无穷在创建任何
artifact 前即被拒绝。

`--target-vllm-version` 可选，并传给静态 lint，同时绑定到 direct arm 供结果核对。
正式实验应填写 direct arm 实际安装的 vLLM 版本；未填写时 lint 只通过 Python
distribution metadata 观察版本，不会导入 vLLM。版本既未显式提供、又无法观察时，
lint 结果为 `UNKNOWN`。Route B 稳定静态结论在 TP1 和 TP>1 下都要求
目标版本精确落在已审阅范围内。

输出路径和相邻的 `CASE-001-artifacts/` 应位于远端实验盘。JSON、原始输出尾部及
preflight/runtime artifact 可能含远端路径，不应未经脱敏提交仓库。

执行报告的 `configuration` 会记录模型、TP、direct arm 的 `max_model_len`、
`target_vllm_version` 以及两个实际执行路径。执行前，harness 要求两个 arm 的
artifact 目录和最终报告均不存在；旧目录或同名报告会被拒绝，不会覆盖或复用。

preflight stdout 按固定大小的二进制块直接写入 `lint.json` 同目录的唯一临时文件，
不会把完整 stdout 留在内存中。stdout 与 stderr 只共同保留最后 32 KB 供报告诊断；
进程结束后仍等待两个流各自到达 EOF，才解析临时文件。

临时文件必须是单个 UTF-8 JSON 文档，并通过正式
`schemas/lint-report.schema.json` 的 Draft 2020-12 校验。harness 还会重新统计
`findings` 中的 `PASS / FAIL / UNKNOWN`，按 `FAIL > UNKNOWN > PASS` 聚合后核对
顶层 `status` 和 `statistics.finding_counts`，再核对退出码
`PASS=0 / FAIL=1 / UNKNOWN=3`。只有全部一致的 JSON 才以 no-clobber 原子方式发布为
`CASE-001-artifacts/preflight/lint.json`。

JSON 损坏、Schema 不一致、自报统计不一致、状态/退出码不一致或 timeout 均记录为
`UNKNOWN + PROTOCOL_ERROR`，且不发布 `lint.json`。lint arm 的首次可操作诊断计时只取
最终 JSON 协议校验完成时刻；普通 stderr 文本和 runtime 正则不会提前该时间点。最终
benchmark 报告也使用唯一临时文件和 no-clobber 原子发布。

direct worker 会把 `importlib.metadata` 观察到的 `vllm` 版本写入
`runtime_versions`；找不到时同时记录 `vllm-metax` distribution metadata。harness
只接受单个 UTF-8 JSON 文档，并检查四个 runtime phase、worker workload/completion/
cleanup 生命周期、`runtime_evidence_passes(..., require_runner=False)` 以及进程退出码：

- 完整 `PASS` 必须满足四阶段和 worker 生命周期，并以退出码 0 结束；
- `UNKNOWN` 必须使用非零退出码；
- artifact 缺失、JSON 损坏、阶段或生命周期不完整、状态与退出码矛盾均为
  `UNKNOWN + PROTOCOL_ERROR`，不会根据进程退出码或普通输出回退为 `PASS`。

当命令绑定了目标版本时，报告会将目标版本和 direct worker 实际版本分别标准化为
`X.Y.Z` 后核对。版本缺失、无法标准化或不一致时，direct arm 自身的实际 runtime
观察仍保留，但 A/B `comparison` 为 `UNKNOWN`。

## 可选资源采样器

不配置采样器时，峰值显存和 GPU-seconds 明确为 `UNKNOWN`。可通过
`--sampler-command-json` 传入无 shell 的 argv 数组。采样器每次调用需在最后一行输出：

```json
{
  "memory_used_mib": [1024, 980],
  "gpu_utilization_fraction": [0.5, 0.4]
}
```

也可使用 `gpu_utilization_percent` 的 `0—100` 数值。`NaN`、`Infinity` 以及溢出为
无穷值的采样数字都会被拒绝。峰值显存来自周期观测；GPU-seconds 是各设备利用率的
采样积分估计，不是硬件计数器。

仓库提供了只解析 `mx-smi` summary 的内置采样器。它继承同一个 GPU 门禁，命令失败或
无法成对识别每卡 `used / total MiB` 与利用率时会非零退出：

```bash
METAX_PREFLIGHT_ENABLE_GPU=1 \
python3 scripts/run_ab_benchmark.py \
  --case-id CASE-001 \
  --model /remote/models/example \
  --output /remote/evidence/CASE-001.json \
  --sampler-command-json \
    '["python3", "scripts/sample_mx_smi_json.py"]' \
  --execute
```

采样器的 stdout 只包含约定 JSON，不复制原始 `mx-smi` stdout/stderr。harness 在 arm
计时开始前和结束后各执行一次同步采样，后台再周期采样。显存峰值只使用
`[started, finished]` 窗口内的样本；GPU-seconds 使用窗口左右两侧实际观测到的
bracketing sample，并把相邻样本的 left-hold 积分裁剪到窗口边界，不使用未观测值外推。
每个 arm 的 `sampler.coverage` 记录窗口时长、覆盖时长、覆盖比例、区间数以及首尾边界
是否被观测。只有左右边界和至少一个窗口内利用率样本都存在、覆盖比例为 1 时，
`complete=true`；否则 `comparison.gpu_seconds_saved` 保持 `UNKNOWN`。完整覆盖时，
GPU-seconds 及其差值仍标记为 `ESTIMATED`，不是硬件计数器的直接观测。

采样范围由 `mx-smi` 决定，并非进程级归因；正式比较应使用空闲的独占实验节点。

## 结果边界

每个 arm 记录 wall time、首次被 harness 识别的可操作诊断、退出码、timeout、错误分类、
峰值显存和 GPU-seconds。`failure_before_engine_creation` 与
`failure_before_full_weight_load` 使用 `YES / NO / UNKNOWN`：

- 静态 lint 的确定性 `FAIL` 为 `YES`；
- 静态 lint 的 `PASS` 或 `UNKNOWN` 没有发生可定位的运行时失败，两个
  “是否在……前失败”字段均为 `UNKNOWN`；
- harness 仍能解释历史 doctor 报告中的 `NO_KNOWN_BLOCKER`，并保持
  `UNKNOWN`，不提升为 `PASS`；
- direct worker 的 phase `PASS` 只能证明对应项目为 `NO`；当前 marker 粒度不足以证明
  `YES`；
- timeout、缺失 phase 或无法定位故障点时保持 `UNKNOWN`。

两次运行是顺序执行，报告会保存实际顺序。正式统计应交换顺序或重复运行，以控制缓存和
机器负载带来的偏差。
