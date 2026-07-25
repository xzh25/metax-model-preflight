# 远端 CPU / GPU 分阶段工作流

本目录下的远端工具用于把“本机开发、远端验证”做成可审计的两阶段流程：

- `tools/remote/metax_remote_exec.py`：预览或执行一条远端命令；
- `tools/remote/metax_copy_to_remote.py`：预览或上传文件；
- `tools/remote/metax_copy_from_remote.py`：预览或下载文件。

三个工具默认都只输出 `DRY-RUN` 预览。只有显式添加 `--execute` 才会建立网络连接或复制文件。仓库搭建阶段先保留在默认预览模式。

## 不可跨越的阶段边界

CPU 阶段是默认阶段。在用户明确确认两张 C500 已启动前：

- 绝不调用 `mx-smi`、`mxc-smi` 或同类 GPU 管理命令；
- 绝不访问 `torch.cuda`，也不做会初始化 CUDA/MACA 上下文的探测；
- 绝不启动 `vllm serve`、`python -m vllm`，也不导入 vLLM 执行模型加载；
- 绝不加载真实模型权重，不做 prefill 或 decode。

CPU 阶段可读取操作系统、CPU、内存、磁盘和 Python 包元数据，也可上传代码、运行纯 CPU 单元测试、验证 JSON/文本报告。读取 Python 包版本时优先使用 `importlib.metadata`，避免为了拿版本号而导入 GPU 运行库。

远端执行工具会拦截常见的 GPU 命令，但这是一道防误操作护栏，不是 shell 安全边界。脚本、别名或间接命令仍需操作者遵守上述约束。

GPU 阶段只有在用户明确通知 GPU 已启动后才解锁，并且两个开关缺一不可：

```bash
python tools/remote/metax_remote_exec.py \
  --secret-file ~/.config/metax-model-preflight/remote.secret \
  --phase gpu \
  --unlock-gpu \
  --execute \
  -- mx-smi
```

省略 `--unlock-gpu` 会失败；在 CPU 阶段使用 `--unlock-gpu` 也会失败。第一次 GPU 操作仍建议先省略 `--execute` 检查预览。

## 连接与密钥

推荐在仓库外创建仅当前用户可读的 secret 文件：

```text
SSH_COMMAND=ssh -p 22 root@gpu.example
PASSWORD=replace-with-the-real-password
```

设置权限：

```bash
chmod 600 ~/.config/metax-model-preflight/remote.secret
```

不要把 secret 文件、口令、私钥或带凭据的命令提交到仓库。工具也兼容旧格式：一行 `ssh ...` 和一行口令；若旧文件同时有端口转发命令，则只选择唯一一条不含 `-L/-R/-D` 的 SSH 命令。

连接参数的优先级为：

1. 命令行 `--ssh-command`；
2. 环境变量 `METAX_PREFLIGHT_SSH_COMMAND`；
3. secret 文件中的 `SSH_COMMAND=`。

secret 文件路径优先使用 `--secret-file`，其次是 `METAX_PREFLIGHT_SECRET_FILE`。因此可以只在 secret 文件保存口令，再通过 `--ssh-command` 指定主机：

```bash
python tools/remote/metax_remote_exec.py \
  --secret-file ~/.config/metax-model-preflight/remote.secret \
  --ssh-command 'ssh -p 2222 root@gpu.example' \
  -- uname -a
```

口令不会进入进程参数、环境变量或 dry-run 输出。执行时，SSH 的 askpass 子进程会重新读取权限受限的 secret 文件；工具只把 secret 文件路径传给它。

## SSH 安全默认值

SSH 与 SCP 始终添加 `-F /dev/null`，不读取用户或系统 `ssh_config`，从而避免未知的代理、端口转发或主机别名影响结果。调用者不能通过 `--ssh-command` 覆盖以下受管选项：

- host key 数据库和 `StrictHostKeyChecking`；
- `BatchMode` 与口令提示次数；
- 连接超时与 keepalive。

默认使用：

- `StrictHostKeyChecking=accept-new`；
- `~/.ssh/known_hosts`；
- `GlobalKnownHostsFile=/dev/null`；
- 15 秒连接超时、15 秒 keepalive、最多两次 keepalive 丢失；
- 有口令时最多提示一次，无口令时使用 batch mode。

可通过 `--known-hosts-file` 或 `METAX_PREFLIGHT_KNOWN_HOSTS_FILE` 指定独立的 host key 文件。首次连接会接受新主机，但已记录主机的 key 发生变化时仍会拒绝连接。

## CPU 阶段示例

先预览，不连接：

```bash
python tools/remote/metax_remote_exec.py \
  --ssh-command 'ssh -p 22 root@gpu.example' \
  --phase cpu \
  -- uname -a
```

确认预览中的目标、端口、`-F /dev/null` 和远端命令都正确后，才添加 `--execute`：

```bash
python tools/remote/metax_remote_exec.py \
  --secret-file ~/.config/metax-model-preflight/remote.secret \
  --phase cpu \
  --execute \
  -- sh -lc 'uname -a; lscpu; free -h; df -h'
```

纯 CPU 地读取包版本：

```bash
python tools/remote/metax_remote_exec.py \
  --secret-file ~/.config/metax-model-preflight/remote.secret \
  --phase cpu \
  --execute \
  -- python3 -c 'import importlib.metadata as m; print(m.version("torch"))'
```

每条命令默认最多运行 120 秒，可用 `--timeout SECONDS` 调整。连接失败会保留 SSH 的退出码；找不到本地程序返回 `127`；整体超时返回 `124`；本地参数或安全策略错误返回 `2`。

## 文件复制

上传同样先 dry-run：

```bash
python tools/remote/metax_copy_to_remote.py \
  --ssh-command 'ssh -p 22 root@gpu.example' \
  pyproject.toml src tests \
  --recursive \
  /workspace/metax-model-preflight
```

检查后添加 `--secret-file ... --execute` 才真正上传。

下载证据包：

```bash
python tools/remote/metax_copy_from_remote.py \
  --secret-file ~/.config/metax-model-preflight/remote.secret \
  /workspace/metax-model-preflight/artifacts/run.json \
  ./artifacts/remote
```

复制默认使用现代 OpenSSH 的 SFTP transport。只有确认远端 OpenSSH 太旧时才使用 `--legacy-scp`；legacy SCP 会让远端 shell 参与路径解释，因此远端路径必须来自可信输入。目录复制需要 `--recursive`，整体复制超时默认 600 秒。

## 建议操作顺序

1. 本机完成代码、fixtures、测试和静态检查。
2. 对远端命令或复制运行默认 dry-run，人工核对目标和 argv。
3. 在 CPU 阶段仅上传代码并运行纯 CPU 检查，保存输出。
4. 停在 GPU 边界，等待用户确认 C500 已启动。
5. 使用 `--phase gpu --unlock-gpu` 再次 dry-run。
6. 添加 `--execute`，依次执行设备探测、最小加载、prefill、decode。
7. 下载证据包，记录远端软件栈和模型指纹，随后回到 CPU 阶段。
