"""数据面：通过 SSH/SFTP 在实例上真实执行命令、传输代码。

AutoDL Pro API 不提供「远程执行命令」接口，只在 snapshot 详情里给出
proxy_host / ssh_port / root_password。因此「上 GPU 跑代码」只能走 SSH —— 这是真实约束。
本模块全部走真实 paramiko 连接，连接/执行失败一律抛 ExecutionError，不伪造结果。
paramiko 是阻塞库，统一用 asyncio.to_thread 包成异步。
"""
from __future__ import annotations

import asyncio
import os
import posixpath
import stat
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
    """从 snapshot 详情里抽取 SSH 连接参数。"""
    settings = settings or load_settings()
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
    """在实例上执行命令，stdout 逐行回调 on_line。返回 (exit_code, stdout, stderr)。"""
    params = ssh_params_from_detail(detail, settings)
    return await asyncio.to_thread(_exec_blocking, params, command, on_line, env, workdir)


# ---------------- SFTP 上传 / 下载 ----------------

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
