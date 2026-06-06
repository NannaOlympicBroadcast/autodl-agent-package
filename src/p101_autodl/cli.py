"""p101-autodl —— AutoDL 算力 CLI。

接入面之二：给 Claude Code / Codex / openclaw 以 CLI(+Skill) 形式调用。

与 MCP 不同：CLI 进程短命，run 采用**前台阻塞**执行并实时打印日志
（agent harness 能等待），而不是后台 submit（后台任务会随进程退出而中断）。
但 --detach 模式除外：nohup 后台提交后 CLI 立即退出并打印 PID。

所有命令真实调用 AutoDL / SSH，出错直接打印真实错误并以非零码退出，不 mock。
"""
from __future__ import annotations

import asyncio
import json
import sys
from typing import List, Optional

import typer

from .client import AutoDLClient
from .errors import AutoDLError
from .models import GPU_SPECS, DATA_CENTERS, PUBLIC_BASE_IMAGES, RunSpec
from .runs import RunManager
from .ssh_registry import SshRegistry, parse_ssh_target, resolve_detail

app = typer.Typer(add_completion=False, help="AutoDL 算力控制面 + 数据面 CLI")
instance_app = typer.Typer(help="实例生命周期")
image_app = typer.Typer(help="镜像")
ssh_app = typer.Typer(help="自定义 SSH 实例管理")
pid_app = typer.Typer(help="远端进程（PID）管理")
app.add_typer(instance_app, name="instance")
app.add_typer(image_app, name="image")
app.add_typer(ssh_app, name="ssh")
app.add_typer(pid_app, name="pid")


def _run(coro):
    try:
        return asyncio.run(coro)
    except AutoDLError as e:
        typer.secho(json.dumps({
            "code": e.code, "msg": e.msg, "request_id": e.request_id, "endpoint": e.endpoint,
        }, ensure_ascii=False), fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)
    except Exception as e:  # noqa: BLE001
        typer.secho(f"{type(e).__name__}: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)


def _print(data) -> None:
    typer.echo(json.dumps(data, ensure_ascii=False, indent=2))


# ──────────────────────────────────────────
# 静态信息
# ──────────────────────────────────────────

@app.command("gpus")
def gpus() -> None:
    """列出可用 GPU 规格 ID / 数据中心 / 常用公共镜像。"""
    _print({"gpu_specs": GPU_SPECS, "data_centers": DATA_CENTERS,
            "public_base_images": PUBLIC_BASE_IMAGES})


# ──────────────────────────────────────────
# 控制面：实例
# ──────────────────────────────────────────

@instance_app.command("create")
def instance_create(
    gpu: str = typer.Option(..., "--gpu", help="算力规格 ID，如 pro6000-p"),
    image: str = typer.Option(..., "--image", help="镜像 UUID"),
    cuda: int = typer.Option(..., "--cuda", help="CUDA 版本下限，118=cuda>=11.8"),
    gpu_amount: int = typer.Option(1, "--gpu-amount", min=1, max=4),
    disk: int = typer.Option(0, "--disk", min=0, max=500, help="系统盘扩容 GB"),
    region: Optional[List[str]] = typer.Option(None, "--region", help="地区，可多次传"),
    name: Optional[str] = typer.Option(None, "--name", help="实例备注名"),
    start_command: Optional[str] = typer.Option(None, "--start-command"),
) -> None:
    """创建 GPU 实例（按量计费，立即开始计费）。"""
    async def go():
        async with AutoDLClient() as c:
            return await c.create_instance(
                gpu_spec_uuid=gpu, image_uuid=image, cuda_v_from=cuda,
                req_gpu_amount=gpu_amount, expand_system_disk_by_gb=disk,
                data_center_list=list(region) if region else None,
                instance_name=name, start_command=start_command,
            )
    _print({"instance_uuid": _run(go())})


@instance_app.command("ls")
def instance_ls(page: int = typer.Option(1, "--page", min=1),
                size: int = typer.Option(10, "--size", min=1, max=100)) -> None:
    """列出实例。"""
    async def go():
        async with AutoDLClient() as c:
            return await c.list_instances(page, size)
    _print(_run(go()))


@instance_app.command("status")
def instance_status(uuid: str = typer.Argument(..., help="实例 ID")) -> None:
    """查询实例状态。"""
    async def go():
        async with AutoDLClient() as c:
            return await c.get_instance_status(uuid)
    _print({"status": _run(go())})


@instance_app.command("detail")
def instance_detail(uuid: str = typer.Argument(..., help="实例 ID")) -> None:
    """获取实例详情（含 SSH 信息，谨慎处理 root_password）。"""
    async def go():
        async with AutoDLClient() as c:
            return await c.get_instance_detail(uuid)
    _print(_run(go()))


@instance_app.command("on")
def instance_on(uuid: str = typer.Argument(...),
                start_command: Optional[str] = typer.Option(None, "--start-command")) -> None:
    """有卡开机。"""
    async def go():
        async with AutoDLClient() as c:
            return await c.power_on(uuid, "gpu", start_command)
    _run(go())
    _print({"instance_uuid": uuid, "action": "power_on"})


@instance_app.command("off")
def instance_off(uuid: str = typer.Argument(...)) -> None:
    """关机（停止 GPU 计费）。"""
    async def go():
        async with AutoDLClient() as c:
            return await c.power_off(uuid)
    _run(go())
    _print({"instance_uuid": uuid, "action": "power_off"})


@instance_app.command("rm")
def instance_rm(uuid: str = typer.Argument(...),
                yes: bool = typer.Option(False, "--yes", "-y", help="跳过确认")) -> None:
    """释放实例（彻底删除，不可恢复；请先关机）。"""
    if not yes:
        typer.confirm(f"确认释放实例 {uuid}？此操作不可恢复", abort=True)
    async def go():
        async with AutoDLClient() as c:
            return await c.release(uuid)
    _run(go())
    _print({"instance_uuid": uuid, "action": "release"})


# ──────────────────────────────────────────
# 镜像
# ──────────────────────────────────────────

@image_app.command("save")
def image_save(uuid: str = typer.Argument(..., help="实例 ID"),
               name: str = typer.Option(..., "--name", help="镜像名称")) -> None:
    """保存实例为私有镜像。"""
    async def go():
        async with AutoDLClient() as c:
            return await c.save_image(uuid, name)
    _print(_run(go()))


@image_app.command("ls")
def image_ls(page: int = typer.Option(1, "--page", min=1),
             size: int = typer.Option(10, "--size", min=1, max=100)) -> None:
    """列出私有镜像。"""
    async def go():
        async with AutoDLClient() as c:
            return await c.list_images(page, size)
    _print(_run(go()))


# ──────────────────────────────────────────
# 自定义 SSH 实例注册
# ──────────────────────────────────────────

@ssh_app.command("register")
def ssh_register(
    target: str = typer.Argument(
        ...,
        help="SSH 目标，支持 user@host:port / host:port / host / ssh://user@host:port",
    ),
    password: Optional[str] = typer.Option(None, "--password", "-p", help="SSH 密码"),
    key_file: Optional[str] = typer.Option(None, "--key-file", "-i", help="SSH 私钥文件路径"),
    label: Optional[str] = typer.Option(None, "--label", help="别名，默认用 user@host:port"),
) -> None:
    """把任意可 SSH 的机器注册为虚拟实例（ssh-xxx UUID）。

    注册后可用该 UUID 代替 AutoDL instance_uuid 传给 exec / upload / run 等命令。
    """
    host, port, username = parse_ssh_target(target)
    reg = SshRegistry()
    inst = reg.register(host=host, port=port, username=username,
                        password=password, key_filename=key_file, label=label)
    _print(inst.to_info())


@ssh_app.command("ls")
def ssh_ls() -> None:
    """列出所有已注册的自定义 SSH 实例。"""
    reg = SshRegistry()
    _print([i.to_info() for i in reg.list_all()])


@ssh_app.command("remove")
def ssh_remove(uuid: str = typer.Argument(..., help="ssh-xxx UUID")) -> None:
    """注销一个自定义 SSH 实例。"""
    reg = SshRegistry()
    removed = reg.remove(uuid)
    _print({"uuid": uuid, "removed": removed})


# ──────────────────────────────────────────
# 数据面：exec / upload（支持 AutoDL + 自定义 SSH）
# ──────────────────────────────────────────

@app.command("exec")
def exec_cmd(
    uuid: str = typer.Argument(..., help="实例 ID（须 running）或 ssh-xxx UUID"),
    command: str = typer.Argument(..., help="要执行的命令"),
    workdir: Optional[str] = typer.Option(None, "--workdir"),
    detach: bool = typer.Option(False, "--detach", "-d",
                                help="后台运行（nohup），立即返回 PID"),
    log_dir: str = typer.Option("/tmp/p101_logs", "--log-dir",
                                help="detach 模式的远端日志目录"),
) -> None:
    """SSH 在实例上执行命令。默认阻塞并实时打印 stdout；--detach 则后台提交返回 PID。

    支持 AutoDL 实例 UUID 和 ssh register 注册的 ssh-xxx UUID。
    """
    from . import executor
    import uuid as _uuid_mod

    if detach:
        async def go_detach():
            detail = await resolve_detail(uuid)
            await executor.exec_command(detail, f"mkdir -p '{log_dir}'")
            log_path = f"{log_dir}/p101_{_uuid_mod.uuid4().hex[:8]}.log"
            return await executor.exec_detach(detail, command, log_path, workdir=workdir)

        pid, log_path = _run(go_detach())
        _print({"pid": pid, "log_path": log_path, "instance_uuid": uuid})
    else:
        async def go():
            detail = await resolve_detail(uuid)
            return await executor.exec_command(
                detail, command, on_line=lambda l: typer.echo(l), workdir=workdir
            )

        code, _out, err = _run(go())
        if err.strip():
            typer.secho(err.strip(), fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(code=code)


@app.command("upload")
def upload_cmd(
    uuid: str = typer.Argument(..., help="实例 ID（须 running）或 ssh-xxx UUID"),
    local: str = typer.Argument(..., help="本地文件/目录"),
    remote: str = typer.Argument(..., help="实例上目标路径"),
) -> None:
    """SFTP 上传文件/目录到实例（递归）。支持 AutoDL UUID 和 ssh-xxx UUID。"""
    from . import executor

    async def go():
        detail = await resolve_detail(uuid)
        await executor.upload(detail, local, remote)

    _run(go())
    _print({"uploaded": local, "to": remote})


# ──────────────────────────────────────────
# 远端 PID 管理
# ──────────────────────────────────────────

@pid_app.command("check")
def pid_check(
    uuid: str = typer.Argument(..., help="实例 ID 或 ssh-xxx UUID"),
    pid: int = typer.Argument(..., help="远端进程 PID"),
) -> None:
    """检查远端进程是否仍在运行。"""
    from . import executor

    async def go():
        detail = await resolve_detail(uuid)
        return await executor.check_pid(detail, pid)

    running = _run(go())
    _print({"pid": pid, "running": running})


@pid_app.command("tail")
def pid_tail(
    uuid: str = typer.Argument(..., help="实例 ID 或 ssh-xxx UUID"),
    log_path: str = typer.Argument(..., help="远端日志文件路径"),
    lines: int = typer.Option(100, "--lines", "-n", min=1, help="显示末尾行数"),
) -> None:
    """查看远端日志文件末尾 N 行（适合查看 detach 任务的实时输出）。"""
    from . import executor

    async def go():
        detail = await resolve_detail(uuid)
        return await executor.tail_remote_file(detail, log_path, lines)

    content = _run(go())
    typer.echo(content, nl=False)


@pid_app.command("kill")
def pid_kill(
    uuid: str = typer.Argument(..., help="实例 ID 或 ssh-xxx UUID"),
    pid: int = typer.Argument(..., help="远端进程 PID"),
    signal: int = typer.Option(15, "--signal", "-s", help="信号编号，15=SIGTERM，9=SIGKILL"),
) -> None:
    """向远端进程发送信号（默认 SIGTERM）。"""
    from . import executor

    async def go():
        detail = await resolve_detail(uuid)
        return await executor.kill_pid(detail, pid, signal)

    ok = _run(go())
    _print({"pid": pid, "signal": signal, "success": ok})


# ──────────────────────────────────────────
# 一站式 run
# ──────────────────────────────────────────

@app.command("run")
def run_cmd(
    command: str = typer.Option(..., "--command", "-c", help="在 GPU 上执行的命令"),
    # 新建实例（target_instance 为空时必填）
    gpu: Optional[str] = typer.Option(None, "--gpu", help="算力规格 ID（新建实例时必填）"),
    image: Optional[str] = typer.Option(None, "--image", help="镜像 UUID（新建实例时必填）"),
    cuda: Optional[int] = typer.Option(None, "--cuda", help="CUDA 版本下限（新建实例时必填）"),
    gpu_amount: int = typer.Option(1, "--gpu-amount", min=1, max=4),
    disk: int = typer.Option(0, "--disk", min=0, max=500),
    region: Optional[List[str]] = typer.Option(None, "--region"),
    name: Optional[str] = typer.Option(None, "--name"),
    # 已有实例
    target_instance: Optional[str] = typer.Option(
        None, "--target-instance",
        help="使用已有实例 UUID（AutoDL UUID 须处于 running，或 ssh-xxx 自定义 SSH UUID）",
    ),
    # 数据面
    upload_dir: Optional[str] = typer.Option(None, "--upload-dir", help="运行前上传的本地目录"),
    remote_dir: str = typer.Option("/root/workspace", "--remote-dir"),
    workdir: Optional[str] = typer.Option(None, "--workdir"),
    # 收尾
    save_image: Optional[str] = typer.Option(None, "--save-image", help="运行后保存镜像名（仅 AutoDL）"),
    on_finish: str = typer.Option("power_off", "--on-finish", help="keep|power_off|release"),
    timeout: float = typer.Option(600.0, "--wait-timeout", help="等待开机超时(秒)"),
    # 非阻塞
    detach: bool = typer.Option(False, "--detach", "-d",
                                help="nohup 后台提交，立即返回 PID（不等待命令结束）"),
    log_dir: str = typer.Option("/tmp/p101_logs", "--log-dir",
                                help="detach 模式的远端日志目录"),
) -> None:
    """一站式：(创建实例→) (上传→) 跑命令 (→保存镜像→收尾)。

    默认前台阻塞并实时打印日志；--detach 则 nohup 后台提交，立即返回 PID。
    --target-instance 指定已有实例时，--gpu/--image/--cuda 可省略。
    """
    if not target_instance:
        missing = [n for n, v in [("--gpu", gpu), ("--image", image), ("--cuda", cuda)]
                   if v is None]
        if missing:
            typer.secho(
                f"未指定 --target-instance 时，{', '.join(missing)} 为必填项",
                fg=typer.colors.RED, err=True,
            )
            raise typer.Exit(code=1)

    spec = RunSpec(
        command=command,
        gpu_spec_uuid=gpu or "",
        image_uuid=image or "",
        cuda_v_from=cuda or 0,
        req_gpu_amount=gpu_amount,
        expand_system_disk_by_gb=disk,
        data_center_list=list(region) if region else None,
        instance_name=name,
        upload_dir=upload_dir,
        remote_dir=remote_dir,
        workdir=workdir,
        save_image_name=save_image,
        on_finish=on_finish,
        wait_running_timeout=timeout,
        target_instance_uuid=target_instance,
        detach=detach,
        remote_log_dir=log_dir,
    )
    mgr = RunManager()

    async def go():
        return await mgr.run_foreground(spec, on_line=lambda l: typer.echo(l))

    rec = _run(go())

    if detach:
        _print({
            "run_id": rec.run_id,
            "state": rec.state,
            "instance_uuid": rec.instance_uuid,
            "remote_pid": rec.remote_pid,
            "remote_log_path": rec.remote_log_path,
        })
        raise typer.Exit(code=0)

    _print({
        "run_id": rec.run_id, "state": rec.state,
        "instance_uuid": rec.instance_uuid,
        "exit_code": rec.exit_code, "error": rec.error,
        "image_uuid": rec.image_uuid,
    })
    raise typer.Exit(code=0 if rec.state == "succeeded" else 1)


if __name__ == "__main__":
    app()
