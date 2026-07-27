# 维护与发布

本项目是实验性、非官方的 MetaX C500 部署预检工具。长期维护者为
[@xzh25](https://github.com/xzh25)，职责范围见
[MAINTAINERS.md](../MAINTAINERS.md)。维护采用尽力而为方式，不承诺响应或修复时限；
未回复不表示接受某项规则、能力声明或兼容性结论。

## Issue 分流

1. 涉及凭据泄露、越权执行、非预期网络/GPU 行为的内容按
   [SECURITY.md](../SECURITY.md) 私下报告。
2. 可复现的软件缺陷使用 Bug report，并给出最小脱敏复现。
3. 新规则或规则修改使用 Rule proposal，必须说明适用范围和
   `PASS / FAIL / UNKNOWN` 边界。
4. C500 实测或支持案例使用 Sanitized support evidence，只公开可分发的摘要、指纹和
   digest。
5. 功能建议需要对应一个明确的部署前决策问题，并限定输入、输出和安全边界。

维护者可以因缺少复现、超出 Route B 范围、证据不可公开或隐私风险要求补充材料或关闭
Issue。关闭不等于判定问题不存在。

## 证据接收条件

规则、能力数据和回归案例至少记录：

- 项目 Git revision，以及模型的公开 revision 或不可逆指纹；
- C500 型号/卡数、驱动、MACA、PyTorch、vLLM-MetaX、mcoplib 和关键参数；
- 可复核的 argv、退出状态、超时、到达的 runtime 阶段；
- 来源、issuer、authority、适用范围、coverage、lifecycle 和证据 digest；
- 期望结论及相应的正例、反例、缺证据案例。

只有确定、可信且适用的证据可以支持 `FAIL`。缺失、过期、冲突、无法分类或不可信证据
保持 `UNKNOWN`。`observed` 只覆盖记录的精确组合；`partial` 或 `unknown` 列表未命中
不能推出不支持。一次 runtime 成功也不能外推成生产认证或完整支持矩阵。

## 隐私与仓库边界

不得提交凭据、token、cookie、主机地址、私有模型路径、原始支持工单、受限数据、模型
权重或未经处理的私有日志。公开材料只保留：

- 必要的脱敏错误片段；
- 可分发的配置摘要和版本；
- 单向主机/模型指纹、文件大小和 SHA-256；
- 外部受控证据的引用、revision、报告 ID 和 digest。

完整 GPU evidence、模型和大日志保存在仓库外的受控位置。加入仓库的 case 或 fixture
必须可复核、许可清晰且不依赖提交者的私有绝对路径。

## 变更与评审

以下变更由维护者评审：

- verdict 聚合或 `PASS / FAIL / UNKNOWN` 语义；
- GPTQ/AWQ 规则及其 evidence requirements；
- capability、report、regression-case Schema；
- GPU、网络、远端写入等显式安全门禁；
- 对外兼容性、性能或支持范围声明。

PR 应填写证据边界、验证命令和隐私检查。新的行为应有聚焦测试；GPU 结果应引用远端新建
证据目录，不把原始产物提交到仓库。

## `v0.1.0` 发布检查

`v0.1.0` 已于 2026-07-27 发布。tag 和 GitHub Release 指向提交
`52fd04c0cf2db4ff6dc7b28e99ca81217f27dff7`；下列源码、wheel、限定 C500 与发布后
门禁均已记录。

- [x] Route B 范围与非目标保持明确：GPTQ/AWQ checkpoint lint、环境快照、受限 runtime
      验证和脱敏支持证据；
- [x] 固定 tag 的源码安装说明、CLI 帮助和四份公开 Schema 已核对；wheel 在源码树外的
      干净远端虚拟环境完成安装、`pip check`、入口点和 Schema 定位校验；
- [x] `scripts/check_cpu.sh` 在远端通过，CPU 测试结果为 `241 passed`；
- [x] GPTQ/AWQ 的精确 TP1 与 TP2 组合已在 C500 远端显式解锁验证，命令、环境、结果和
      digest 保存在仓库外的新证据目录；
- [x] 示例、case 和 capability 声明没有把 `observed` 外推为通用支持；
- [x] 已知范围外事项和 `UNKNOWN` 边界已在 release notes 中说明；
- [x] 依赖、第三方来源、许可证、隐私和 Git 跟踪文件大小已检查；
- [x] `CHANGELOG.md` 已形成带日期的 `v0.1.0` 条目；
- [x] 最终 release commit 的版本、示例报告和 wheel SHA-256 已完成一致性复核；
- [x] 包版本、Git tag 和 GitHub Release 指向同一已验证 commit；
- [x] 发布后从公开 Release 重新下载并核验制品，在干净远端 runner 完成安装与 CLI
      smoke。

若任何必需证据缺失，发布检查结果保持 `UNKNOWN`，不得用“未发现问题”替代。

发布记录：

- [GitHub Release `v0.1.0`](https://github.com/xzh25/metax-model-preflight/releases/tag/v0.1.0)
- [tag 提交 CPU CI](https://github.com/xzh25/metax-model-preflight/actions/runs/30249580048)
- [发布后制品 smoke](https://github.com/xzh25/metax-model-preflight/actions/runs/30249943561)
- [`v0.1.0` 最终标签 C500 复验](<v0.1.0最终标签C500复验-20260727.md>)
- wheel SHA-256：
  `d8bc6e77805c7673772a3b0cc1e88980a4a60d170257a061a8cada094705e6ce`
- sdist SHA-256：
  `2750e5440fa783cf7d3ffb8d0f25eb133163de0232759a0ca8222bbc74924a91`
- 最终标签脱敏 C500 汇总 SHA-256：
  `7cd0b3e8a896231922fd9d16f3cb56368f9034656225473f5cb2b14f1df90f37`
