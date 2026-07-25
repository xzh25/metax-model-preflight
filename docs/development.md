# 开发指南

## 本地环境

```bash
./scripts/bootstrap_cpu.sh
source .venv/bin/activate
```

日常检查：

```bash
./scripts/check_cpu.sh
```

`constraints/cpu.txt` 是开发依赖的兼容边界，不是完整 lockfile。生产或比赛环境需要在
此基础上记录实际解析版本。`constraints/metax-runtime.txt` 只约束本项目拥有的纯 Python
依赖；官方 MetaX torch、vLLM、triton、mcoplib 由基础镜像管理。

## 代码地图

```text
src/metax_model_preflight/
├── models.py        三态、finding、stage 和聚合规则
├── errors.py        可转换成 finding 的预期异常
├── util.py          指纹、JSON、脱敏和安全输出目录
├── model/           模型引用解析与 safetensors 静态扫描
├── metax/           环境事实和 capability manifest
├── checks/          GPTQ/AWQ、环境和能力匹配规则
├── runtime/         显式 GPU runtime 适配器
├── reporting/       JSON、文本和证据目录
└── cli.py           `metax-model-preflight doctor`
```

部分目录会随首期实现逐步补齐，但依赖方向以 `docs/architecture.md` 为准。

## 基本原则

- CPU 默认路径不得初始化 GPU；
- GPU 相关 import 必须延迟到显式 runtime 分支；
- 缺证据返回 `UNKNOWN`；
- target-specific 支持信息放入 capability manifest，不硬编码在通用规则中；
- 不执行模型仓库代码，不默认启用 `trust_remote_code`；
- 不修改模型、虚拟环境中的 MetaX runtime 或系统配置；
- 报告先形成一个领域对象，再由 JSON/文本 renderer 输出；
- 所有公开 finding 使用稳定 rule ID；
- 错误消息说明事实、影响和可执行建议。

## 测试分层

推荐目录：

```text
tests/unit/          纯函数和单模块测试
tests/contract/      JSON Schema、报告与 capability 契约
tests/integration/   小型真实 safetensors fixture
tests/regression/    历史故障 case
tests/gpu/           显式解锁的 C500 测试
```

CPU 检查：

```bash
python -m pytest -m "not gpu" --ignore=tests/gpu
```

GPU 测试必须标记 `@pytest.mark.gpu`，测试模块在 collection 阶段也不能无条件导入
torch/vLLM。大型模型权重不进入 Git；fixture 应是最小、可生成、许可清晰的真实
safetensors 文件，不能只放 LFS pointer。

历史案例应符合 `schemas/regression-case.schema.json`，包含输入指纹、期望 finding、
环境要求和来源，但不包含凭据或不可分发权重。

## 添加规则

1. 先定义要证明的事实以及 `FAIL` 与 `UNKNOWN` 的边界；
2. 为 rule ID 编写 CPU 单测；
3. 需要 target 支持数据时扩展 capability schema/实例；
4. provisional 数据不得产生硬拒绝；
5. 增加正例、反例和缺失数据测试；
6. 确认 finding 的 evidence 足以复核；
7. 更新相关文档和历史案例。

规则不能用 tuned kernel 配置文件的存在推断普遍支持。调优配置与 capability contract 是
不同概念。

## 修改数据契约

- schema 保持 Draft 2020-12；
- 新增字段优先保持向后兼容；
- 不兼容改动提升 schema version；
- 同步更新示例、contract tests 和 renderer；
- 保留 authority、source 和 lifecycle；
- `null` 始终表示未知，不表示空集合或不支持；
- reproduction command 使用 argv 数组，避免 shell 拼接和转义歧义。

## CLI 约定

稳定入口：

```text
metax-model-preflight doctor MODEL --output-dir DIR
```

支持：

- `--capabilities PATH`；
- `--probe-hardware`；
- `--run-runtime`。

CPU 默认不加后两个选项。GPU wrapper 统一追加它们，并要求
`METAX_PREFLIGHT_ENABLE_GPU=1`。新增会产生网络、GPU 或外部写入的选项时，必须保持
显式 opt-in。

公开 console script 是 `metax-model-preflight`。`vllm-metax doctor` 仅作为可能的
上游集成名称讨论，不是当前官方入口。模块入口 `python -m metax_model_preflight`
也必须保持可用。

## 依赖

普通运行依赖保持轻量：

- `huggingface-hub`：只复用其 snapshot/cache 能力；
- `safetensors`：读取格式与 metadata。

GPU runtime 包不进入 CPU 默认依赖。远端官方环境中安装本项目时，应先核对现有
torch/vLLM-MetaX/mcoplib，再选择不改变这些包的安装方式；不要让 pip 自动解析成公共
CUDA 或 CPU wheel。

## 提交前检查

- [ ] `scripts/check_cpu.sh` 通过；
- [ ] 新代码有 CPU 单测；
- [ ] GPU 模块在 CPU collection/import 下安全；
- [ ] PASS/FAIL/UNKNOWN 边界有测试；
- [ ] schema 与示例一致；
- [ ] 没有绝对主机路径、凭据或私有日志；
- [ ] 没有模型权重、venv、生成报告或二进制快照；
- [ ] 文档命令与 `doctor --help` 一致；
- [ ] 若涉及 GPU，已记录环境指纹和显式解锁过程。
