# 架构说明

## 设计目标

MetaX Model Preflight 是部署前的薄检查层，不是推理框架。它把模型静态事实、MetaX
环境事实、kernel 能力声明和最小运行结果组合成可审计的分层结论：

```text
模型解析
  ↓
静态结构指纹
  ↓
环境采集 + 能力匹配
  ↓
可选 C500 最小运行
  ↓
分层 assessment + final_decision + 证据包
```

默认路径必须能在没有 MetaX GPU、vLLM 和 mcoplib 的 CPU 环境中运行。硬件探测和
runtime 验证属于显式选择的边界操作。

## 核心语义

### 分层状态

规则和内部阶段继续使用严格的 `PASS / FAIL / UNKNOWN`。公开 assessment 分别表达
静态模型、环境匹配、能力匹配、eager smoke 和默认执行路径；最终只使用
`BLOCKED / UNKNOWN / NO_KNOWN_BLOCKER / OBSERVED_RUNTIME_PASS`。

聚合规则不能把“没有发现错误”解释为已可部署。特别是：

- static-only 报告的公开 runtime 字段为 `NOT_RUN`；
- 没有能力清单时 capability 阶段为 `UNKNOWN`；
- provisional 能力材料不能独立产生 `SUPPORTED` 或 `UNSUPPORTED`；
- 无法读取某项事实时，除非已经证明输入损坏，否则应保守地返回 `UNKNOWN`。

完整定义见 [分层状态与最终判定语义](status-semantics.md)。

### 阶段

兼容层固定保留四个阶段：

1. `static_model`：模型解析、config、index、shard 和 tensor metadata；
2. `environment`：主机、软件栈及可选硬件探测；
3. `capability_match`：模型事实与机器可读能力声明的匹配；
4. `runtime`：显式解锁后的初始化、prefill 和 decode。

公开 assessment 将 runtime 拆为 `runtime_smoke_eager` 与
`runtime_default_path`，当前后者未执行时为 `NOT_RUN`。

代码内部还可以使用 resolution、model、capability、environment、runtime、evidence 等
更细的 stage，但报告适配层必须稳定映射到公开 schema。

## 模块边界

### 领域模型

`src/metax_model_preflight/models.py` 定义 `Status`、`Finding`、`StageResult` 和聚合规则。
这些类型不依赖 torch、vLLM 或网络库，供所有阶段共享。

### 模型解析与静态检查

`src/metax_model_preflight/model/` 负责：

- 区分本地目录与 Hugging Face 引用；
- 默认只使用本地目录或已有缓存；
- 读取 config 与量化声明；
- 使用 safetensors metadata API 扫描 header，不物化 tensor payload；
- 核对 index 与实际 shard；
- 生成模型文件清单、结构指纹和扫描错误。

静态扫描不得执行模型仓库里的 Python 代码，也不应默认启用
`trust_remote_code`。

### MetaX 环境

`src/metax_model_preflight/metax/environment.py` 使用文件、包 metadata 和受控子进程采集
环境。CPU 默认下 `probe_hardware=False`：

- 不运行 `mx-smi`；
- 不导入 torch、vLLM 或 mcoplib；
- GPU 数量、型号等字段保持未知。

只有 CLI 同时收到显式 GPU 参数时，才允许进入硬件和 runtime 路径。

### 能力清单

`schemas/capability.schema.json` 是能力数据契约，`data/capabilities/` 存放样例或经过审阅
的实例。能力数据必须携带：

- schema version 和 capability ID；
- target 型号与拓扑；
- 量化组合、软件版本、kernel 特性和资源限制；
- 信息来源、权威等级和生命周期。

`null` 表示未知，不表示不支持。组合能力应表达为完整 profile，不能把分散的 bits、
group size、dtype 列表做未经证实的笛卡尔积。

### 检查规则

`src/metax_model_preflight/checks/` 负责把模型、环境和能力事实转换为带稳定 rule ID 的
`Finding`。规则代码不保存某一台机器的硬编码结论；目标相关允许值来自能力清单。

权威能力可以支持硬性 `PASS/FAIL`。provisional 或 observed 数据只能作为提示，不能
替代官方或 verified 结论。

### Runtime

runtime 适配器是可选依赖层。它应延迟导入 vLLM-MetaX，并依次记录：

1. 后端和设备初始化；
2. 模型或最小权重加载；
3. 一次 prefill；
4. 一次 decode；
5. 失败阶段、异常类型、耗时和资源信息。

runtime 不负责下载模型、转换权重或修改系统环境。未请求执行时公开状态为 `NOT_RUN`；
已尝试但证据不完整或无法分类时为 `UNKNOWN`。

### CLI 与报告

公开入口是：

```text
metax-model-preflight doctor MODEL --output-dir DIR
```

CPU 默认不探 GPU。GPU 路径额外要求 `--probe-hardware --run-runtime`，本仓库脚本还要求
环境变量门禁。

`schemas/report.schema.json` 是 JSON 报告的公开契约。文本报告必须从同一报告对象生成，
不能维护第二份事实源。证据包格式为 `metax-preflight-evidence/1`，至少保留：

- 脱敏后的有效参数和 argv 数组；
- 工具版本与源码 revision；
- 模型、环境和能力指纹；
- stage、finding 和最终 decision；
- 原始探测的受限摘要；
- 报告有效性和失效原因。

## 依赖方向

允许的依赖方向是：

```text
CLI / orchestration
  ├── reporting
  ├── runtime adapter（可选、延迟导入）
  ├── checks
  ├── metax facts
  └── model facts
          ↓
       domain models / util
```

底层领域模型和静态工具不能反向依赖 CLI、报告渲染或 GPU runtime。

## 数据与版本兼容

- schema 使用显式版本；不兼容变更需要新版本；
- rule ID 一旦进入公开报告，不应静默改变含义；
- capability 更新应保留 source 和 supersedes 关系；
- 报告只在模型、环境、能力和工具指纹均匹配时继续有效；
- 历史案例使用 `schemas/regression-case.schema.json`，不把大模型权重提交进仓库。

## 安全边界

- 不记录 token、密码、cookie 和 Authorization header；
- 不执行模型目录内的代码；
- 不默认下载网络资源；
- 不默认探测 GPU；
- 不修改、删除或移动模型文件；
- 不自动安装或替换官方 MetaX torch、vLLM、triton、mcoplib；
- 生成物只写入用户指定或脚本创建的窄范围输出目录。
