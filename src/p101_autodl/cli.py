"""p101-autodl —— AutoDL 算力 CLI。

接入面之二：给 Claude Code / Codex / openclaw 以 CLI(+Skill) 形式调用。

与 MCP 不同：CLI 进程短命，run 采用**前台阻塞**执行并实时打印日志
（agent harness 能等待），而不是后台 submit（后台任务会随进程退出而中断）。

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

app = typer.Typer(add_completion=False, help="AutoDL 算力控制面 + 数据面 CLI")
instance_app = typer.Typer(help="实例生命周期")
image_app = typer.Typer(help="镜像")
app.add_typer(instance_app, name="instance")
app.add_typer(image_app, name="image")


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


# ---------------- 静态信息 ----------------

@app.command("gpus")
def gpus() -> None:
    """列出可用 GPU 规格 ID / 数据中心 / 常用公共镜像。"""
    _print({"gpu_specs": GPU_SPECS, "data_centers": DATA_CENTERS,
            "public_base_images": PUBLIC_BASE_IMAGES})


# ---------------- 控制面：实例 ----------------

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


# ---------------- 镜像 ----------------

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


# ---------------- 数据面 ----------------

@app.command("exec")
def exec_cmd(uuid: str = typer.Argument(..., help="实例 ID（须 running）"),
             command: str = typer.Argument(..., help="要执行的命令"),
             workdir: Optional[str] = typer.Option(None, "--workdir")) -> None:
    """SSH 在实例上执行一条命令，实时打印 stdout。"""
    from . import executor
    async def go():
        async with AutoDLClient() as c:
            detail = await c.get_instance_detail(uuid)
        return await executor.exec_command(
            detail, command, on_line=lambda l: typer.echo(l), workdir=workdir
        )
    code, _out, err = _run(go())
    if err.strip():
        typer.secho(err.strip(), fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(code=code)


@app.command("upload")
def upload_cmd(uuid: str = typer.Argument(..., help="实例 ID（须 running）"),
               local: str = typer.Argument(..., help="本地文件/目录"),
               remote: str = typer.Argument(..., help="实例上目标路径")) -> None:
    """SFTP 上传文件/目录到实例（递归）。"""
    from . import executor
    async def go():
        async with AutoDLClient() as c:
            detail = await c.get_instance_detail(uuid)
        await executor.upload(detail, local, remote)
    _run(go())
    _print({"uploaded": local, "to": remote})


# ---------------- 一站式 run（前台流式） ----------------

@app.command("run")
def run_cmd(
    gpu: str = typer.Option(..., "--gpu", help="算力规格 ID"),
    image: str = typer.Option(..., "--image", help="镜像 UUID"),
    cuda: int = typer.Option(..., "--cuda", help="CUDA 版本下限"),
    command: str = typer.Option(..., "--command", "-c", help="在 GPU 上执行的命令"),
    gpu_amount: int = typer.Option(1, "--gpu-amount", min=1, max=4),
    disk: int = typer.Option(0, "--disk", min=0, max=500),
    region: Optional[List[str]] = typer.Option(None, "--region"),
    name: Optional[str] = typer.Option(None, "--name"),
    upload_dir: Optional[str] = typer.Option(None, "--upload-dir", help="运行前上传的本地目录"),
    remote_dir: str = typer.Option("/root/workspace", "--remote-dir"),
    workdir: Optional[str] = typer.Option(None, "--workdir"),
    save_image: Optional[str] = typer.Option(None, "--save-image", help="运行后保存镜像名"),
    on_finish: str = typer.Option("power_off", "--on-finish", help="keep|power_off|release"),
    timeout: float = typer.Option(600.0, "--wait-timeout", help="等待开机超时(秒)"),
) -> None:
    """一站式：创建实例 → (上传) → 跑命令(实时日志) → (保存镜像) → 收尾。前台阻塞。"""
    spec = RunSpec(
        gpu_spec_uuid=gpu, image_uuid=image, cuda_v_from=cuda, command=command,
        req_gpu_amount=gpu_amount, expand_system_disk_by_gb=disk,
        data_center_list=list(region) if region else None, instance_name=name,
        upload_dir=upload_dir, remote_dir=remote_dir, workdir=workdir,
        save_image_name=save_image, on_finish=on_finish, wait_running_timeout=timeout,
    )
    mgr = RunManager()

    async def go():
        return await mgr.run_foreground(spec, on_line=lambda l: typer.echo(l))

    rec = _run(go())
    _print({"run_id": rec.run_id, "state": rec.state, "instance_uuid": rec.instance_uuid,
            "exit_code": rec.exit_code, "error": rec.error, "image_uuid": rec.image_uuid})
    raise typer.Exit(code=0 if rec.state == "succeeded" else 1)


if __name__ == "__main__":
    app()
