# 支持材料导出

## 用途

`export-support` 把既有 `doctor` 报告转换为适合附在公开 Issue 或支持工单中的小型派生包。
它不重新检查模型、不探测硬件、不运行 runtime，也不替代原始证据。

```bash
metax-model-preflight export-support SOURCE --output-dir DIR
```

`SOURCE` 可以是 `report.json`，也可以是包含该文件的证据目录。`DIR` 必须不存在；命令
不会覆盖既有文件、符号链接或空目录。源报告保持不变。

发布动作在 Linux 上使用 `renameat2(RENAME_NOREPLACE)`：临时目录写完并同步后才会
原子发布，目标即使在最后一刻由另一个进程创建也不会被替换。运行平台、libc、内核或
文件系统不提供该 no-clobber 原语时，导出会安全失败并清理临时目录，不会退回到可能
覆盖目标的普通 rename。

原子 rename 成功后还会同步父目录。若这一步失败，完整目录已经发布，命令会明确报告
“已发布但持久化确认失败”；此时应检查该目录，不要用同一路径重试。

## 输出

支持包格式为 `metax-preflight-support/1`，包含：

```text
DIR/
├── report.json     脱敏后的机器可读报告
├── report.txt      从同一报告渲染的文本摘要
└── manifest.json   文件摘要、策略版本和来源关系
```

manifest 和 `extensions.support_export` 记录来源 report ID（若存在）及来源
`report.json` 的 SHA-256。该摘要用于建立派生关系，不会把原始私有文件复制进支持包。

若源文件声明项目 doctor report 的 canonical `$schema`
（`urn:metax:model-preflight:schema:report:1.0.0`），导出器会使用安装包携带的正式
`report.schema.json` 校验原文，并在脱敏完成后再次校验派生 report；任一步失败都不会
发布目录。其他项目 Schema 不是 `export-support` 的输入类型，会被明确拒绝。外部
report 的未知 `$schema` 会保留（仍受通用凭据脱敏策略约束），不会被替换成项目
Schema，也不会被宣称已经通过项目 Schema 校验。manifest 和
`extensions.support_export` 会把这两种情况分别记录为
`project_schema_validation: VALID` 或 `NOT_APPLICABLE`。

## 默认脱敏策略

导出时默认：

- 删除 `extensions.internal`；
- 删除 host、hostname、user、username、可执行文件路径等身份字段；
- 将 Unix、Windows 和 `~` 形式的绝对路径替换为占位符；
- 脱敏 token、password、secret、cookie、API key 等 credential-like 值，包括
  `accessToken`、`apiKey`、`clientSecret` 等 camelCase 字段以及
  `Authorization: Bearer ...` / `Authorization Bearer ...` 文本；
- 删除 runtime stdout、stderr 和 traceback 原文；
- 不复制源证据目录中的 raw logs 或其他附件；
- 重建公开 artifacts 列表，只描述支持包中的三个文件。

支持包继续保留：

- 工具和规则集版本；
- rule ID、`PASS / FAIL / UNKNOWN` 和修复建议；
- 模型架构、量化参数及非敏感 checkpoint 事实；
- 环境中的非身份技术信息；
- 结构指纹、文件摘要和来源报告摘要；
- 最终决定及其证据边界。

## 使用边界

默认策略面向仓库已知字段和常见敏感模式，不是通用数据防泄漏系统。自定义 extension、
自由文本和未来新增字段可能包含项目特有信息。项目 Schema 校验确认结构契约，不等同于
隐私审计；公开提交前仍应人工检查三个输出文件。

不要把 support 包当作原始证据的完整备份：raw logs、内部 pipeline 数据和本机路径已被
有意移除。需要维护者复核原始问题时，应通过受控渠道保存和传递原始证据，而不是放进
公开 Git 仓库。
