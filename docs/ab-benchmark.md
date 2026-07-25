# Preflight 与直接 vLLM A/B 基线

`scripts/run_ab_benchmark.py` 在同一模型、TP 和 `max_model_len` 配置下顺序执行：

- `preflight`：静态 `doctor` 与显式硬件探测，不创建 vLLM engine；
- `direct_vllm`：直接调用现有隔离 worker 的
  `vLLM.LLM(..., enforce_eager=True)`，不经过静态预检。

这是一条价值验证基线，不是吞吐 benchmark，也不表示生产部署认证。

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
  --max-model-len 512 \
  --output /remote/evidence/CASE-001.json \
  --execute
```

输出路径和相邻的 `CASE-001-artifacts/` 应位于远端实验盘。JSON、原始输出尾部及
preflight/runtime artifact 可能含远端路径，不应未经脱敏提交仓库。

## 可选资源采样器

不配置采样器时，峰值显存和 GPU-seconds 明确为 `UNKNOWN`。可通过
`--sampler-command-json` 传入无 shell 的 argv 数组。采样器每次调用需在最后一行输出：

```json
{
  "memory_used_mib": [1024, 980],
  "gpu_utilization_fraction": [0.5, 0.4]
}
```

也可使用 `gpu_utilization_percent` 的 `0—100` 数值。峰值显存来自周期观测；
GPU-seconds 是各设备利用率的采样积分估计，不是硬件计数器。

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

采样器的 stdout 只包含约定 JSON，不复制原始 `mx-smi` stdout/stderr。采样范围由
`mx-smi` 决定，并非进程级归因；正式比较应使用空闲的独占实验节点。

## 结果边界

每个 arm 记录 wall time、首次被 harness 识别的可操作诊断、退出码、timeout、错误分类、
峰值显存和 GPU-seconds。`failure_before_engine_creation` 与
`failure_before_full_weight_load` 使用 `YES / NO / UNKNOWN`：

- 静态 preflight 的确定阻断为 `YES`；
- 静态 preflight 的 `NO_KNOWN_BLOCKER` 保留原值，不提升为 `PASS`；由于没有发生失败，
  两个“是否在……前失败”字段均为 `UNKNOWN`；
- direct worker 的 phase `PASS` 只能证明对应项目为 `NO`；当前 marker 粒度不足以证明
  `YES`；
- timeout、缺失 phase 或无法定位故障点时保持 `UNKNOWN`。

两次运行是顺序执行，报告会保存实际顺序。正式统计应交换顺序或重复运行，以控制缓存和
机器负载带来的偏差。
