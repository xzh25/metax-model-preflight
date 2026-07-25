# C500 验证结果（2026-07-25）

首期交付曾在两张 64 GiB MetaX C500 上完成一次限定验证。下列 GPU 报告均由 Git
build revision `fdb53d25196c558cb59cc5bc244919819388ab87` 生成；完整证据只保存在 GPU
远端 `/data/metax-model-preflight/artifacts/final-20260725/`，不进入版本控制或本机
轻量工作台。

## 环境

| 组件 | 实测值 |
| --- | --- |
| GPU | 2 × MetaX C500，单卡 65536 MiB |
| Driver / MACA | 3.8.30 / 3.5.3.20 |
| Python | 3.10.10 |
| PyTorch | 2.8.0+metax3.5.3.9 |
| vLLM / vLLM-MetaX | 0.17.0 / 0.17.0+gd10261.d20260409.maca3.5.3.20.torch2.8 |
| mcoplib | 0.4.2+maca3.5.3.20.torch2.8 |
| transformers / safetensors / huggingface_hub | 4.57.6 / 0.7.0 / 0.36.2 |

该镜像的 Triton MetaX backend 要求显式提供 `MACA_PATH=/opt/maca`。缺少此变量的探索
运行被工具保守记为 `UNKNOWN / UNCLASSIFIED_RUNTIME`，没有误判为模型不兼容；最终矩阵
均在完整官方环境变量下重跑。

## 历史实测矩阵

| 模型与参数 | 原始静态 / Runtime | 原报告 legacy status | 当前语义投影 | Report ID | Runtime 耗时 |
| --- | --- | --- | --- | --- | ---: |
| Qwen2.5 0.5B GPTQ Int4，revision `c34a4a9…`，TP1 | PASS / 四阶段 PASS | PASS | `OBSERVED_RUNTIME_PASS` | `20260725T140140Z-5aa15842db` | 52.406 s |
| Qwen2.5 0.5B AWQ，revision `db09cd2…`，TP1 | PASS / 四阶段 PASS | PASS | `OBSERVED_RUNTIME_PASS` | `20260725T140246Z-e2157b4570` | 52.139 s |
| 本地 Qwen3 0.6B，TP2 | 非量化范围 UNKNOWN / 四阶段 PASS | PASS | `OBSERVED_RUNTIME_PASS` | `20260725T140351Z-149a28b3e6` | 71.053 s |
| 同一 GPTQ revision，TP2 | PASS / CONFIGURATION FAIL | FAIL | `BLOCKED` | `20260725T140527Z-c258b1c829` | 73.995 s |

原报告生成时尚无当前的 `assessment` 和 `final_decision` 字段。表中的 legacy status 是
原始报告事实；“当前语义投影”依据已保存阶段证据重新解释，不伪称旧报告已有新字段，
也不改写原 evidence。四条记录当时只运行 eager smoke，未运行当前定义的默认执行路径，
因此 `runtime_default_path=NOT_RUN`。

GPTQ TP2 的根因被窄规则命中：

```text
input size is not aligned with the quantized weight shape
... too large tensor parallel size
```

同一节点上的 Qwen3 TP2 完成四阶段运行；GPTQ TP2 的精确 checkpoint 则被归为 TP shape
配置失败。两条 TP1 known-good 均生成两个 token，并记录 initialization、weight load、
prefill、decode 四阶段 PASS、worker cleanup 完成和父进程零码退出。按当前语义，这些
runtime PASS 只支持固定组合的 `OBSERVED_RUNTIME_PASS`，不产生生产可部署结论。

## 历史样本指标

运行：

```bash
metax-model-preflight evaluate-cases \
  --cases-dir cases \
  --artifacts-dir /data/metax-model-preflight/artifacts \
  --build-revision fdb53d25196c558cb59cc5bc244919819388ab87
```

2026-07-25 保存的样本结果：

| 指标 | 样本结果 | 当时计算阈值 | 样本内比较 |
| --- | ---: | ---: | --- |
| 历史失败最小预检识别率 | 5 / 7 = 71.4% | ≥ 60% | 高于阈值 |
| known-good 错误阻断率 | 0 / 2 = 0% | < 5% | 低于阈值 |
| known-good 流程阻断率（含 UNKNOWN/证据缺失） | 0 / 2 = 0% | 单独报告 | 无阻断 |

known-good 的两条分母不是读取 case 中的自报状态：评估器实际校验外部 artifact SHA-256、
公开 report schema、bundle manifest 内所有文件、固定模型 revision/结构指纹、环境、四阶段
runtime 与 build revision。历史指标执行当前 runtime classifier 并核对
`required_findings`；没有保留模型 fixture 的静态期望不声称已回放。

以上是 7 条历史失败和 2 条 known-good 的样本内结果，不能外推为总体错误阻断率、总体
故障识别率或项目已达到产品门槛。完整评估文件保留在 GPU 远端
`/data/metax-model-preflight/artifacts/final-20260725/evaluation.json`。

## 证据有效性与资源回落

- 对 GPTQ TP1 报告执行带 `--probe-hardware` 的 `check-report`，结果为 `VALID`，schema 与
  manifest integrity error 均为空；
- 对同一 GPU 报告省略 `--probe-hardware`，结果为 `UNKNOWN`，唯一不可验证项是
  `hardware_fingerprint`，不会把“当前未探测”误报为环境已变化；
- 最终运行后 `mx-smi` 显示两卡利用率均为 0%、显存均回落到 826 MiB，且
  `no process found`。

## 结论边界

当前语义投影中的 `OBSERVED_RUNTIME_PASS` 只描述固定模型 revision、结构指纹、
软件/硬件环境和 runtime 参数的精确组合。仓库中的 `c500-observed-20260725.json` 是由
两条 TP1 观测派生的 partial/observed 清单，不是 MetaX、mcoplib 或 kernel 团队的官方
通用支持矩阵。未覆盖的架构、packing、dtype、TP 或软件版本仍为 `UNKNOWN`；若要把
capability 匹配提升为 `SUPPORTED`，仍需上游提供带可审计来源、有效生命周期和完整
coverage 的机器可读清单。

用于无 GPU 复核报告格式的[脱敏 sample-report](../examples/README.md)不包含模型 payload
或本机路径；其默认 runtime 字段为 `NOT_RUN`。环境采集已增加
[官方 `vllm_collect_env` 隔离适配](environment-collector-adapter.md)，只有显式硬件探测
与 GPU 门禁同时存在时才启动，原始 stdout/stderr 不写入公开报告。这两项是当前源码
入口，不属于 2026-07-25 旧报告原生字段。
