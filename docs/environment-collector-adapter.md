# vLLM-MetaX 环境采集适配说明

项目保留默认的 CPU 安全采集器，并增加了官方 `vllm_collect_env` 的隔离适配层。

## 调用边界

| 条件 | 本项目行为 |
| --- | --- |
| 未传 `--probe-hardware` | 只读取系统信息和 Python 包元数据，不启动官方 collector |
| 传入 `--probe-hardware`，但未设置 GPU 门禁 | 保持原有显式 `mx-smi` 探测，不启动官方 collector |
| `--probe-hardware` 且 `METAX_PREFLIGHT_ENABLE_GPU=1` | 在独立子进程中启动官方 collector |

项目本身不猜测当前主机是否为远端。设置 GPU 门禁表示操作者已经按远端工作流确认了
MetaX 运行环境；该命令不应在本机开发机上使用。

## 两类采集结果的差异

- 默认采集器不导入 torch、vLLM 或 mcoplib，输出结构化包版本和基础系统事实。
- 官方 collector 会导入 MetaX 运行栈，并调用 `torch.cuda`、`mx-smi` 和 GPU 拓扑命令。
- 官方输出是面向工单的人类可读文本，当前版本不提供完整的结构化显存字段。
- 因此适配层把它作为补充来源，不用一次 collector 成功替代兼容性判断，也不覆盖现有
  `PASS / FAIL / UNKNOWN` 结论。

collector 成功时，适配层会交叉核验 torch、vLLM、vLLM-MetaX、driver、MACA 和 GPU
型号：

- 本地结构化值缺失时，可以由官方输出补全，并把字段来源标记为
  `vllm_collect_env`；
- 两个来源都有值时必须一致，已有本地值不会被覆盖；
- 来源不一致时记录 `MISMATCH`，现有 `MXPF-ENV-001` 保持 `UNKNOWN`。

`vllm-metax` 的包元数据可能在 release 与 Git SHA 后继续附加 MACA、PyTorch 构建标签，
而官方 collector 把同一 Git SHA 写在括号中。该字段在 release 与 Git SHA 同时一致时
记为 `MATCH`；MACA 与 PyTorch 版本仍由各自字段独立核验。release 或 Git SHA 不同仍为
`MISMATCH`。

公开报告的 `environment.software_components` 会增加一个 `vllm_collect_env` 观测组件。
其 `source` 包含执行状态及 stdout/可执行文件摘要。该组件的 probe 状态仅说明环境材料
是否成功取得，不参与把最终结论提升为兼容 `PASS`。

适配层不会把官方 collector 的原始 stdout/stderr 写入报告，只保留：

- 可执行文件路径及 SHA-256；
- 退出状态、耗时和输出字节数；
- stdout/stderr SHA-256；
- OS、软件版本、MetaX driver、MACA 版本和 GPU 型号等稳定字段。

需要完整原始输出时，应仅在 GPU 远端的新 evidence 目录中保留，并在公开前单独脱敏。
