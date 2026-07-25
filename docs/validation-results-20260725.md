# C500 验证结果（2026-07-25）

本页记录首期交付在两张 64 GiB MetaX C500 上的可复核验证矩阵。最终结论只引用由
当前 Git build revision 生成、通过公开 report schema 与 evidence manifest 完整性校验的
证据；早期探索运行不计入最终验收指标。

## 验证口径

- CPU 门禁：`scripts/check_cpu.sh`；
- GPU 门禁：`METAX_PREFLIGHT_ENABLE_GPU=1`；
- 最小 workload：模型初始化、权重加载、一次 prefill、至少一次 decode；
- runtime PASS：四阶段均为 PASS、至少生成两个 token、worker 完成清理且父进程确认正常退出；
- known-good：固定 Hugging Face revision、模型结构指纹、软件/硬件环境、TP 和
  `max_model_len`；
- 证据：校验 case 中的 SHA-256、公开 report schema、bundle manifest 内全部文件及
  report build revision。

## 当前矩阵

当前源码已完成 CPU 门禁与历史探索实测。提交后的最终 C500 重跑、report ID、Git build
revision、耗时和验收指标将在同日验证完成后写入本页；在此之前，仓库内旧 GPU 证据只作
诊断输入，不作为当前版本 known-good 验收结论。

结果中的 `UNKNOWN` 表示证据尚未闭环，不等于不支持；预期失败用例只有在窄分类规则与
完整证据同时成立时才记为 `FAIL`。
