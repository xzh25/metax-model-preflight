# CPU 工作流

这份流程用于本地开发机和远端尚未启动 GPU 的 CPU 形态。目标是把代码、依赖、静态
模型检查和证据契约准备好，然后明确停下来等待 GPU。

## 前置条件

- Linux 或兼容的开发环境；
- Python 3.10、3.11 或 3.12；
- 能创建虚拟环境；
- 如需检查真实模型，模型目录已经存在，或 Hugging Face snapshot 已在本地缓存；
- CPU 阶段不要求安装 vLLM、vLLM-MetaX、torch、mcoplib 或 MACA。

## 1. 创建开发环境

在仓库根目录运行：

```bash
./scripts/bootstrap_cpu.sh
```

脚本默认：

- 在 `.venv` 创建或复用虚拟环境；
- 按 `constraints/cpu.txt` 安装当前项目和 `dev` 依赖；
- 不安装 MetaX GPU runtime；
- 安装后运行 `scripts/check_cpu.sh`；
- 重复执行时复用同一环境，不删除用户文件。

可选设置：

```bash
METAX_PREFLIGHT_PYTHON=/usr/bin/python3.11 ./scripts/bootstrap_cpu.sh
METAX_PREFLIGHT_VENV=/tmp/metax-preflight-venv ./scripts/bootstrap_cpu.sh
METAX_PREFLIGHT_SKIP_CHECK=1 ./scripts/bootstrap_cpu.sh
```

自定义 venv 路径如果已经存在但不是有效虚拟环境，脚本会停止，不会覆盖。

## 2. 运行 CPU 质量检查

```bash
./scripts/check_cpu.sh
```

它会强制把 `METAX_PREFLIGHT_ENABLE_GPU` 设为 `0`，然后运行：

- `ruff check`；
- 非 GPU pytest；
- `python -m metax_model_preflight --help`；
- `python -m metax_model_preflight doctor --help`。

即使机器上碰巧存在 GPU，CPU 检查也不会调用 GPU wrapper。pytest 同时排除
`tests/gpu/`，避免测试收集阶段意外导入 accelerator runtime。

## 3. 运行静态预检

```bash
source .venv/bin/activate
metax-model-preflight doctor /path/to/model \
  --output-dir artifacts/cpu/my-model
```

使用能力材料时：

```bash
metax-model-preflight doctor /path/to/model \
  --capabilities data/capabilities/c500-provisional.json \
  --output-dir artifacts/cpu/my-model-provisional
```

每次运行使用新的输出目录，以保留旧证据。模型目录不会被修改。

CPU 默认行为：

- 不运行 `mx-smi`；
- 不导入或初始化 vLLM；
- 不加载模型权重到设备；
- 不执行 prefill/decode；
- 不自动下载未缓存的大模型；
- `runtime_smoke_eager` 和 `runtime_default_path` 均为 `NOT_RUN`。

静态模型阶段可以识别 config 缺失、index 指向缺失 shard、损坏 header，以及 GPTQ/AWQ
声明和 tensor layout 的明显不一致。缺少权威 MetaX 能力信息时，兼容性仍为
`UNKNOWN`，这是预期结果。

## 4. 检查 CPU 证据

至少确认：

- 模型输入和 revision 正确；
- config、index 和 shard 清单符合预期；
- tensor 扫描没有未解释的错误；
- GPTQ/AWQ 的 bits、group size、packing、scale/compute dtype 被如实记录；
- capability authority 没有被误写为 official/verified；
- environment 中没有 token、密码或私有 header；
- reproduction command 是脱敏后的 argv 数组；
- runtime 明确显示未执行，而不是伪造为 `PASS`。

`data/capabilities/c500-provisional.json` 只用于验证数据契约和流程。它的未知字段不能当作
“支持所有组合”，其结果不能作为上线许可。

## 5. 远端 CPU 形态

远端同步和命令执行使用 `tools/remote/`，具体见 `docs/remote-workflow.md`。远端工具默认
dry-run，CPU phase 会拒绝包含 `mx-smi`、`torch.cuda` 或 vLLM 加载的命令。

推荐远端 CPU 阶段只做：

1. 同步源码；
2. 创建项目独立 venv；
3. 安装 CPU 项目依赖；
4. 运行 `scripts/check_cpu.sh`；
5. 确认模型路径、磁盘空间和已有官方 MetaX runtime 信息；
6. 生成一次 static-only 证据；
7. 保存输出目录路径和待运行的 GPU 命令。

不要在 CPU 阶段为了“提前验证”安装公共 PyPI torch/vLLM 覆盖官方 MetaX 包。

## CPU 停止点

完成以下清单后停止：

- [ ] `scripts/check_cpu.sh` 通过；
- [ ] CLI 静态扫描能够生成报告；
- [ ] 能力材料的 authority 和来源已核对；
- [ ] 模型、revision、shard 和可用磁盘已确认；
- [ ] GPU runtime 所需官方镜像/环境未被 CPU pip 修改；
- [ ] GPU 命令尚未执行；
- [ ] `METAX_PREFLIGHT_ENABLE_GPU` 未设置为 `1`；
- [ ] 等待用户明确通知 C500 已启动。

## 常见问题

### 没有完整 cached snapshot

先在 CPU 阶段使用 Hugging Face 官方工具准备模型并核对磁盘空间。本项目不承担模型
下载和缓存职责，也不建议占用 GPU 时间下载权重。

### safetensors 扫描为 UNKNOWN

确认开发环境安装了 `safetensors`，文件不是 Git LFS pointer，并检查 shard 是否完整。
LFS pointer 只能证明 OID 和预期大小，不能提供 tensor header。

### 最终结果是 UNKNOWN

如果 runtime 未跑、能力清单缺失或只使用 provisional 材料，这是正确结果。不要通过
修改聚合规则把它变成 `PASS`。
