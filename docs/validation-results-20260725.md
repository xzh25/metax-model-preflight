# C500 验证结果（2026-07-25）

首期交付已在两张 64 GiB MetaX C500 上完成最终验证。下列 GPU 报告均由 Git build
revision `fdb53d25196c558cb59cc5bc244919819388ab87` 生成；证据目录保存在仓库外的
`artifacts/final-20260725/`，不进入版本控制。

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

## 最终矩阵

| 模型与参数 | 静态结构 | Runtime | 最终结论 | Report ID | Runtime 耗时 |
| --- | --- | --- | --- | --- | ---: |
| Qwen2.5 0.5B GPTQ Int4，revision `c34a4a9…`，TP1 | PASS | 四阶段 PASS | PASS | `20260725T140140Z-5aa15842db` | 52.406 s |
| Qwen2.5 0.5B AWQ，revision `db09cd2…`，TP1 | PASS | 四阶段 PASS | PASS | `20260725T140246Z-e2157b4570` | 52.139 s |
| 本地 Qwen3 0.6B，TP2 | 非量化范围为 UNKNOWN | 四阶段 PASS | PASS | `20260725T140351Z-149a28b3e6` | 71.053 s |
| 同一 GPTQ revision，TP2 | PASS | CONFIGURATION / FAIL | FAIL | `20260725T140527Z-c258b1c829` | 73.995 s |

GPTQ TP2 的根因被窄规则命中：

```text
input size is not aligned with the quantized weight shape
... too large tensor parallel size
```

这证明双卡通信与 runtime 本身可用（Qwen3 TP2 PASS），同时能把 checkpoint 的 TP shape
限制归到配置失败，而不是笼统平台故障。两条 TP1 known-good 均生成两个 token，并记录
initialization、weight load、prefill、decode 四阶段 PASS、worker cleanup 完成和父进程
零码退出。

## 验收指标

运行：

```bash
vllm-metax evaluate-cases \
  --cases-dir cases \
  --artifacts-dir artifacts \
  --build-revision fdb53d25196c558cb59cc5bc244919819388ab87
```

结果：

| 指标 | 结果 | 门槛 | 结论 |
| --- | ---: | ---: | --- |
| 历史失败最小预检识别率 | 5 / 7 = 71.4% | ≥ 60% | 通过 |
| known-good 错误阻断率 | 0 / 2 = 0% | < 5% | 通过 |
| known-good 流程阻断率（含 UNKNOWN/证据缺失） | 0 / 2 = 0% | 单独报告 | 无阻断 |

known-good 的两条分母不是读取 case 中的自报状态：评估器实际校验外部 artifact SHA-256、
公开 report schema、bundle manifest 内所有文件、固定模型 revision/结构指纹、环境、四阶段
runtime 与 build revision。历史指标执行当前 runtime classifier 并核对
`required_findings`；没有保留模型 fixture 的静态期望不声称已回放。

## 证据有效性与资源回落

- 对 GPTQ TP1 报告执行带 `--probe-hardware` 的 `check-report`，结果为 `VALID`，schema 与
  manifest integrity error 均为空；
- 对同一 GPU 报告省略 `--probe-hardware`，结果为 `UNKNOWN`，唯一不可验证项是
  `hardware_fingerprint`，不会把“当前未探测”误报为环境已变化；
- 最终运行后 `mx-smi` 显示两卡利用率均为 0%、显存均回落到 826 MiB，且
  `no process found`。

## 结论边界

上述 PASS 只证明固定模型 revision、结构指纹、软件/硬件环境和 runtime 参数的精确组合。
仓库中的 `c500-observed-20260725.json` 是由这两条 TP1 观测派生的 partial/observed
清单，不是 MetaX、mcoplib 或 kernel 团队的官方通用支持矩阵。未覆盖的架构、packing、
dtype、TP 或软件版本仍为 `UNKNOWN`；若要把静态 capability 阶段提升为权威 PASS，仍需
上游提供带可审计来源、有效生命周期和完整 coverage 的机器可读清单。
