"""数据面：通过 SSH/SFTP 在实例上真实执行命令、传输代码。

AutoDL Pro API 不提供「远程执行命令」接口，只在 snapshot 详情里给出
proxy_host / ssh_port / root_password。因此「上 GPU 跑代码」只能走 SSH —— 这是真实约束。
本模块全部走真实 paramiko 连接，连接/执行失败一律抛 ExecutionError，不伪造结果。
paramiko 是阻塞库，统一用 asyncio.to_thread 包成异步。

detail 字典来源有两种：
  - AutoDL 实例：含 proxy_host / ssh_port / root_password（来自 client.get_instance_detail）
  - 自定义 SSH 实例：含 _source="custom_ssh" / host / port / username / password? / key_filename?
    （来自 ssh_registry.SshInstance.to_detail）
"""
from __future__ import annotations

import asyncio
import os
import posixpath
import stat
import uuid as _uuid_mod
from typing import Callable, Optional, Tuple

try:
    import paramiko
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "数据面需要 paramiko，请先安装：pip install paramiko"
    ) from exc

from .config import Settings, load_settings
from .errors import ExecutionError

LineCallback = Callable[[str], None]


def ssh_params_from_detail(detail: dict, settings: Optional[Settings] = None) -> dict:
    """从 instance detail 中提取 paramiko.SSHClient.connect 所需参数。

    兼容两种 detail 格式：
      - AutoDL 格式：proxy_host / ssh_port / root_password
      - 自定义 SSH 格式：_source="custom_ssh" / host / port / username / password? / key_filename?
    """
    settings = settings or load_settings()

    if detail.get("_source") == "custom_ssh":
        host = detail.get("host")
        port = detail.get("port")
        username = detail.get("username", "root")
        if not (host and port):
            raise ExecutionError("自定义 SSH 实例 detail 缺少 host 或 port")
        params: dict = {
            "hostname": host,
            "port": int(port),
            "username": username,
            "timeout": settings.ssh_connect_timeout,
        }
        if detail.get("password"):
            params["password"] = detail["password"]
        if detail.get("key_filename"):
            params["key_filename"] = detail["key_filename"]
        return params

    # AutoDL 格式
    host = detail.get("proxy_host")
    port = detail.get("ssh_port")
    password = detail.get("root_password")
    if not (host and port and password):
        raise ExecutionError(
            "实例详情中缺少 SSH 连接信息（proxy_host / ssh_port / root_password），"
            "实例可能尚未开机或仍在初始化。请先确认状态为 running 后重试。"
        )
    return {
        "hostname": host,
        "port": int(port),
        "username": settings.ssh_username,
        "password": password,
        "timeout": settings.ssh_connect_timeout,
    }


def _connect(params: dict) -> "paramiko.SSHClient":
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(look_for_keys=False, allow_agent=False, **params)
    except Exception as exc:
        raise ExecutionError(
            f"SSH 连接失败 {params.get('hostname')}:{params.get('port')} —— {type(exc).__name__}: {exc}"
        ) from exc
    return client


def _build_command(command: str, workdir: Optional[str], env: Optional[dict]) -> str:
    parts: list[str] = ["set -e"]
    if env:
        for k, v in env.items():
            parts.append(f"export {k}={_shquote(str(v))}")
    if workdir:
        parts.append(f"cd {_shquote(workdir)}")
    parts.append(command)
    return " && ".join(parts)


def _shquote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


# ──────────────────────────────────────────
# 阻塞执行（同步，在 to_thread 中运行）
# ──────────────────────────────────────────

def _exec_blocking(
    params: dict,
    command: str,
    on_line: Optional[LineCallback],
    env: Optional[dict],
    workdir: Optional[str],
) -> Tuple[int, str, str]:
    client = _connect(params)
    try:
        full = _build_command(command, workdir, env)
        # get_pty=False 以保持 stdout/stderr 分离；stdout 逐行流式回传。
        _stdin, stdout, stderr = client.exec_command(full, get_pty=False)
        collected: list[str] = []
        for raw in iter(stdout.readline, ""):
            line = raw.rstrip("\n")
            collected.append(line)
            if on_line:
                on_line(line)
        exit_code = stdout.channel.recv_exit_status()
        err = stderr.read().decode("utf-8", errors="replace")
        return exit_code, "\n".join(collected), err
    finally:
        client.close()


async def exec_command(
    detail: dict,
    command: str,
    *,
    on_line: Optional[LineCallback] = None,
    env: Optional[dict] = None,
    workdir: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> Tuple[int, str, str]:
    """在实例上阻塞执行命令，stdout 逐行回调 on_line。返回 (exit_code, stdout, stderr)。"""
    params = ssh_params_from_detail(detail, settings)
    return await asyncio.to_thread(_exec_blocking, params, command, on_line, env, workdir)


# ──────────────────────────────────────────
# 非阻塞提交（nohup 后台，立即返回 PID）
# ──────────────────────────────────────────

def _exec_detach_blocking(
    params: dict,
    command: str,
    log_path: str,
    env: Optional[dict],
    workdir: Optional[str],
) -> Tuple[int, str]:
    """用 nohup 后台提交命令，SSH 断开后进程继续运行。返回 (pid, log_path)。"""
    client = _connect(params)
    try:
        full = _build_command(command, workdir, env)
        # 将整个命令包成一个 bash -c 字符串，nohup 后台运行，stdout/stderr 重定向到 log_path
        detach_cmd = (
            f"nohup bash -c {_shquote(full)} "
            f"> {_shquote(log_path)} 2>&1 & echo $!"
        )
        _stdin, stdout, stderr = client.exec_command(detach_cmd, get_pty=False)
        pid_str = stdout.read().decode("utf-8", errors="replace").strip()
        exit_code = stdout.channel.recv_exit_status()
        if exit_code != 0 or not pid_str.isdigit():
            err = stderr.read().decode("utf-8", errors="replace").strip()
            raise ExecutionError(
                f"后台提交失败 (exit={exit_code}): {err or pid_str!r}"
            )
        return int(pid_str), log_path
    finally:
        client.close()


async def exec_detach(
    detail: dict,
    command: str,
    log_path: str,
    *,
    env: Optional[dict] = None,
    workdir: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> Tuple[int, str]:
    """在实例上非阻塞提交命令（nohup），SSH 拿到 PID 后立即断开。

    Returns:
        (pid, log_path) — pid 为远端进程 PID，log_path 为远端日志文件路径。
    """
    params = ssh_params_from_detail(detail, settings)
    return await asyncio.to_thread(
        _exec_detach_blocking, params, command, log_path, env, workdir
    )


# ──────────────────────────────────────────
# PID 管理
# ──────────────────────────────────────────

def _check_pid_blocking(params: dict, pid: int) -> bool:
    client = _connect(params)
    try:
        cmd = f"kill -0 {pid} 2>/dev/null && echo running || echo gone"
        _stdin, stdout, _stderr = client.exec_command(cmd, get_pty=False)
        return stdout.read().decode("utf-8", errors="replace").strip() == "running"
    finally:
        client.close()


async def check_pid(
    detail: dict,
    pid: int,
    *,
    settings: Optional[Settings] = None,
) -> bool:
    """检查远端进程 PID 是否仍在运行。"""
    params = ssh_params_from_detail(detail, settings)
    return await asyncio.to_thread(_check_pid_blocking, params, pid)


def _tail_remote_file_blocking(params: dict, remote_path: str, n: int) -> str:
    client = _connect(params)
    try:
        cmd = f"tail -n {n} {_shquote(remote_path)} 2>/dev/null || true"
        _stdin, stdout, _stderr = client.exec_command(cmd, get_pty=False)
        return stdout.read().decode("utf-8", errors="replace")
    finally:
        client.close()


async def tail_remote_file(
    detail: dict,
    remote_path: str,
    n: int = 100,
    *,
    settings: Optional[Settings] = None,
) -> str:
    """读取远端文件末尾 N 行（常用于查看 detach 模式日志）。"""
    params = ssh_params_from_detail(detail, settings)
    return await asyncio.to_thread(_tail_remote_file_blocking, params, remote_path, n)


def _kill_pid_blocking(params: dict, pid: int, signal: int) -> bool:
    client = _connect(params)
    try:
        cmd = f"kill -{signal} {pid} 2>/dev/null; echo $?"
        _stdin, stdout, _stderr = client.exec_command(cmd, get_pty=False)
        return stdout.read().decode("utf-8", errors="replace").strip() == "0"
    finally:
        client.close()


async def kill_pid(
    detail: dict,
    pid: int,
    signal: int = 15,
    *,
    settings: Optional[Settings] = None,
) -> bool:
    """向远端进程发送信号（默认 SIGTERM=15）。返回 True 表示 kill 命令本身执行成功。"""
    params = ssh_params_from_detail(detail, settings)
    return await asyncio.to_thread(_kill_pid_blocking, params, pid, signal)


# ──────────────────────────────────────────
# SFTP 上传 / 下载
# ──────────────────────────────────────────

def _sftp_mkdirs(sftp: "paramiko.SFTPClient", remote_dir: str) -> None:
    if not remote_dir or remote_dir in ("/", "."):
        return
    parts = remote_dir.strip("/").split("/")
    cur = "/"
    for p in parts:
        cur = posixpath.join(cur, p)
        try:
            sftp.stat(cur)
        except IOError:
            sftp.mkdir(cur)


def _sftp_put_dir(sftp: "paramiko.SFTPClient", local_dir: str, remote_dir: str) -> None:
    _sftp_mkdirs(sftp, remote_dir)
    for entry in os.listdir(local_dir):
        lpath = os.path.join(local_dir, entry)
        rpath = posixpath.join(remote_dir, entry)
        if os.path.isdir(lpath):
            _sftp_put_dir(sftp, lpath, rpath)
        else:
            sftp.put(lpath, rpath)


def _upload_blocking(params: dict, local_path: str, remote_path: str) -> None:
    client = _connect(params)
    try:
        sftp = client.open_sftp()
        try:
            if os.path.isdir(local_path):
                _sftp_put_dir(sftp, local_path, remote_path)
            else:
                _sftp_mkdirs(sftp, posixpath.dirname(remote_path))
                sftp.put(local_path, remote_path)
        finally:
            sftp.close()
    finally:
        client.close()


async def upload(
    detail: dict,
    local_path: str,
    remote_path: str,
    *,
    settings: Optional[Settings] = None,
) -> None:
    """上传本地文件或目录到实例（递归）。"""
    if not os.path.exists(local_path):
        raise ExecutionError(f"本地路径不存在：{local_path}")
    params = ssh_params_from_detail(detail, settings)
    await asyncio.to_thread(_upload_blocking, params, local_path, remote_path)


def _download_blocking(params: dict, remote_path: str, local_path: str) -> None:
    client = _connect(params)
    try:
        sftp = client.open_sftp()
        try:
            st = sftp.stat(remote_path)
            if stat.S_ISDIR(st.st_mode):
                _sftp_get_dir(sftp, remote_path, local_path)
            else:
                os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
                sftp.get(remote_path, local_path)
        finally:
            sftp.close()
    finally:
        client.close()


def _sftp_get_dir(sftp: "paramiko.SFTPClient", remote_dir: str, local_dir: str) -> None:
    os.makedirs(local_dir, exist_ok=True)
    for attr in sftp.listdir_attr(remote_dir):
        rpath = posixpath.join(remote_dir, attr.filename)
        lpath = os.path.join(local_dir, attr.filename)
        if stat.S_ISDIR(attr.st_mode):
            _sftp_get_dir(sftp, rpath, lpath)
        else:
            sftp.get(rpath, lpath)


async def download(
    detail: dict,
    remote_path: str,
    local_path: str,
    *,
    settings: Optional[Settings] = None,
) -> None:
    """从实例下载文件或目录到本地（递归）。"""
    params = ssh_params_from_detail(detail, settings)
    await asyncio.to_thread(_download_blocking, params, remote_path, local_path)
