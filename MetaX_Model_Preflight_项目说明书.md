# MetaX 模型部署预检工具项目说明书

## 1. 项目名称

**MetaX Model Preflight**  
命令行名称暂定：`vllm-metax doctor`

## 2. 项目背景

量化模型在 MetaX C500 上部署时，常出现以下问题：

- 模型配置可识别，但实际权重布局不被 kernel 支持；
- vLLM-MetaX、MACA、mcoplib、驱动版本不匹配；
- GPTQ、AWQ 等模型的 group size、scale、zero-point 或 packing 格式不兼容；
- 部署失败只能在完整加载或推理阶段发现，排查依赖人工经验。

现有 Hugging Face、safetensors、vLLM 和 GPUStack 已覆盖模型下载、格式解析、通用兼容性检查和资源调度。本项目不重复实现这些功能，只补充 **MetaX 专属的模型—软件栈—硬件核验能力**。

## 3. 项目目标

输入一个模型目录或 Hugging Face 模型地址，自动判断其是否适合在当前 MetaX C500 环境中运行，并输出：

1. 是否可部署：`PASS / FAIL / UNKNOWN`；
2. 失败原因及修复建议；
3. 当前环境支持的量化能力；
4. 可复现的验证证据包。

核心使用方式：

```bash
vllm-metax doctor <model>
```

## 4. 建设范围

### 4.1 模型静态检查

检查：

- 模型架构和量化方式；
- safetensors tensor 名称、shape 和 dtype；
- bits、group size、packing 方式；
- scale、zero-point 等量化参数；
- 配置声明与实际权重是否一致。

### 4.2 MetaX 环境检查

采集并核对：

- GPU 型号及显存；
- 驱动和 MACA 版本；
- vLLM-MetaX、mcoplib、PyTorch 版本；
- kernel 支持的量化方式、数据类型和参数范围；
- 已知不兼容版本组合。

### 4.3 C500 最小运行验证

在可用的 C500 节点上执行：

- 模型初始化；
- 最小权重加载；
- 一次 prefill；
- 一次 decode。

对配置错误、kernel 缺失、权重布局不匹配、显存不足和运行时异常进行分类。

### 4.4 验证报告

输出 JSON 和文本报告，记录：

- 模型 revision 和文件摘要；
- 权重结构指纹；
- 软件和硬件环境；
- 检查结果；
- 实际运行结果；
- 证据是否因环境变化而失效。

## 5. 不在本项目范围内

本项目不建设：

- 模型下载和缓存系统；
- safetensors 底层解析器；
- 通用量化格式框架；
- GPU 调度平台；
- 模型转换或重新量化工具；
- 独立 Web 管理平台；
- 通用模型兼容性数据库。

上述能力优先复用 `huggingface_hub`、`safetensors`、vLLM-MetaX、GPUStack 等现有组件。

## 6. 技术方案

整体采用薄层架构：

```text
模型文件
   ↓
模型结构指纹
   ↓
MetaX kernel 能力匹配
   ↓
C500 最小运行验证
   ↓
PASS / FAIL / UNKNOWN + 证据报告
```

建议由 vLLM-MetaX 或 mcoplib 提供机器可读的能力描述，包括：

- 支持的量化算法；
- bits 和 group size；
- packing layout；
- scale dtype；
- compute dtype；
- 支持的模型架构；
- 已知限制。

预检工具只负责读取能力描述并进行匹配，避免硬编码大量兼容规则。

## 7. 首期交付物

首期周期建议 **3 周**，交付：

1. `vllm-metax doctor` 命令行工具；
2. GPTQ、AWQ 两类量化模型检查；
3. MetaX 环境和版本检查；
4. C500 最小加载及推理验证；
5. JSON 证据报告；
6. 10—15 条高频故障规则；
7. 一套历史案例回归测试集。

## 8. 验收标准

首期满足以下条件即可进入正式开发：

- 对历史部署失败案例的提前识别率不低于 60%；
- 对已知可运行模型的错误阻断率低于 5%；
- 检查结果能够明确区分 `FAIL` 和 `UNKNOWN`；
- 检查时间明显短于完整模型部署；
- 报告能够直接用于定位问题或提交支持工单；
- 更换模型、驱动或 mcoplib 后，旧报告能够自动标记为失效。

## 9. 项目依赖与风险

项目成立的必要条件：

- 能持续获得真实部署失败案例；
- 能获得 mcoplib 或 kernel 的能力信息；
- 有稳定的 C500 回归测试环境；
- vLLM-MetaX 和 kernel 团队能够配合确认兼容规则。

若只能进行模型配置读取和版本字符串比较，而无法获得真实故障案例及 kernel 能力，本项目不建议继续投入。
