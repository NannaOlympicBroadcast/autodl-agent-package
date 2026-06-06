# p101-autodl

Project101 接入 AutoDL 算力的**控制面 + 数据面**，并以 **SSE MCP** 与 **CLI** 两个接入面对外。

- 控制面：AutoDL 容器实例 Pro API 适配器（创建/详情/状态/列表/开机/关机/释放/保存镜像/镜像列表）。
- 数据面：通过 SSH/SFTP 在实例上执行命令、上传/下载代码、流式回传日志。
  > AutoDL Pro API **不提供**远程执行接口，只在 `snapshot` 详情里给 SSH 连接信息，因此数据面只能走 SSH —— 这是真实约束，不是设计偏好。
- 接入面 A（SSE MCP）：给 ChatGPT / Claude.ai / Gemini 等网页版 AI。
- 接入面 B（CLI + Skill）：给 Claude Code / Codex / openclaw。

底层 9 个接口、GPU 规格 ID、公共镜像 UUID 全部来自官方文档：
<https://www.autodl.com/docs/instance_pro_api/>

## 安装

```bash
pip install -e .          # 或 pip install .
cp .env.example .env      # 填入 AUTODL_TOKEN
```

Token 获取：AutoDL 控制台 → 账号 → 设置 → 开发者Token。使用 Pro API 需先完成个人实名/企业认证。

```bash
export AUTODL_TOKEN=<your-token>
```

## CLI 用法（Claude Code / Codex / openclaw）

```bash
# 查可用 GPU 规格 / 镜像（无需 token）
p101-autodl gpus

# 实例生命周期
p101-autodl instance create --gpu pro6000-p --image base-image-l2t43iu6uk --cuda 118 --name demo
p101-autodl instance ls
p101-autodl instance status pro-xxxx
p101-autodl instance on  pro-xxxx
p101-autodl instance off pro-xxxx
p101-autodl instance rm  pro-xxxx -y           # 释放(不可恢复)

# 数据面：SSH 执行 / SFTP 上传
p101-autodl exec   pro-xxxx "nvidia-smi"
p101-autodl upload pro-xxxx ./my_repo /root/workspace/my_repo

# 一站式：创建→上传→跑命令(实时日志)→收尾(默认关机止血)
p101-autodl run \
  --gpu pro6000-p --image base-image-l2t43iu6uk --cuda 118 \
  --upload-dir ./paper_repro --remote-dir /root/workspace \
  --command "cd /root/workspace && bash reproduce.sh" \
  --save-image paper-x-reproduced --on-finish power_off

# 镜像
p101-autodl image ls
p101-autodl image save pro-xxxx --name my-snapshot
```

`run` 在 CLI 下是**前台阻塞**执行（agent harness 能等待），日志实时打印。

## SSE MCP 用法（网页版 AI）

```bash
export AUTODL_TOKEN=<your-token>
export MCP_HOST=127.0.0.1 MCP_PORT=8000
p101-autodl-mcp          # SSE 端点：http://127.0.0.1:8000/sse
```

公网暴露后即可在支持 MCP 的客户端里以 SSE 形式接入。提供 16 个工具，其中长任务用异步 `submit→poll` 模型：

- `autodl_submit_run` → 立即返回 `run_id`（后台执行完整生命周期）
- `autodl_get_run` / `autodl_tail_run_logs` → 轮询状态与日志
- `autodl_cancel_run` → 取消并尽力关机止血

> 为什么 MCP 用异步而 CLI 用前台：复现/训练是长任务，塞不进一次同步聊天轮次；CLI 进程能阻塞等待，MCP 聊天轮次不能。

## 成本安全默认

- `run` 失败或被取消时，会**尽力对实例执行关机**，避免空烧 GPU。
- `on_finish` 默认 `power_off`（跑完关机停止 GPU 计费）；`release` 会彻底删除实例（先存镜像再 release）；`keep` 保留运行（持续计费，需自行关机）。

## 诚实的局限（不藏着掖着）

1. **run 记录是进程内 + 本地 JSON**（`~/.project101/autodl-runs`），后台任务活在 MCP 进程里。这对单机/开发够用，但**不是生产级队列**；多副本、进程重启续跑需换成真正的队列 + 数据库。
2. **数据面只能走 SSH**：因为官方 API 不提供远程执行能力。
3. `snapshot`/`status` 两个接口官方文档标注为 GET 但带 body，本实现忠实按文档发送（httpx 支持）。**未对线上 API 做过真实联调**（需要你的 token + 已认证账号）—— 请用自己的 token 跑通后再上生产；若线上行为与文档不符，问题会以真实报错形式暴露，不会被 mock 掩盖。
4. SSH 执行时 stdout 实时流式、stderr 在命令结束后统一返回（未做实时交错）。

## 模块结构

```
src/p101_autodl/
  config.py      配置(仅环境变量, 缺 token 即报错)
  errors.py      异常类型(带 request_id)
  models.py      GPU/镜像常量表 + RunSpec
  client.py      控制面: AutoDL Pro REST 适配器
  executor.py    数据面: paramiko SSH/SFTP
  runs.py        编排: RunManager(前台 / 后台 submit→poll)
  mcp_server.py  接入面A: SSE MCP server (16 工具)
  cli.py         接入面B: Typer CLI
```
