"""autodl_mcp —— AutoDL 算力 SSE MCP Server。

接入面之一：给 ChatGPT / Claude.ai / Gemini 等网页版 AI 以 MCP(SSE) 形式调用。

设计要点：
  - 控制面工具（create/status/detail/list/power/release/image）= 薄封装，直接映射 REST。
  - 数据面工具（exec_command/upload）= 走 SSH，注意「本地」指的是 *MCP server 所在机器* 的文件系统。
  - run 生命周期工具采用 submit→poll 异步模型：submit_run 立即返回 run_id，
    再用 get_run / tail_run_logs 轮询 —— 因为复现是长任务，塞不进一次同步聊天轮次。
  - 全部真实调用；token 缺失/网络/SSH 错误原样透传，不 mock。

运行（SSE）：
  export AUTODL_TOKEN=xxx
  export MCP_HOST=0.0.0.0 MCP_PORT=8000
  p101-autodl-mcp           # 或：python -m p101_autodl.mcp_server
SSE 端点默认在 http://<host>:<port>/sse
"""
from __future__ import annotations

import json
import os
from typing import Any, List, Optional

import httpx
from pydantic import BaseModel, ConfigDict, Field

from mcp.server.fastmcp import FastMCP

from .client import AutoDLClient
from .errors import AutoDLError, ExecutionError, RunNotFoundError
from .models import GPU_SPECS, DATA_CENTERS, PUBLIC_BASE_IMAGES, ON_FINISH_CHOICES, RunSpec
from .runs import RunManager

SERVER_NAME = "autodl_mcp"
mcp = FastMCP(
    SERVER_NAME,
    host=os.environ.get("MCP_HOST", "127.0.0.1"),
    port=int(os.environ.get("MCP_PORT", "8000")),
)

# 全局编排器（SSE server 长驻，后台任务可存活）
_run_manager = RunManager()


# ---------------- 公共工具：错误格式化 & 输出 ----------------

def _err(e: Exception) -> str:
    if isinstance(e, AutoDLError):
        return json.dumps({
            "ok": False, "error_type": "AutoDLError", "code": e.code,
            "msg": e.msg, "request_id": e.request_id, "endpoint": e.endpoint,
        }, ensure_ascii=False, indent=2)
    if isinstance(e, ExecutionError):
        return json.dumps({"ok": False, "error_type": "ExecutionError", "msg": str(e)},
                          ensure_ascii=False, indent=2)
    if isinstance(e, RunNotFoundError):
        return json.dumps({"ok": False, "error_type": "RunNotFound", "msg": str(e)},
                          ensure_ascii=False, indent=2)
    if isinstance(e, httpx.HTTPStatusError):
        return json.dumps({
            "ok": False, "error_type": "HTTPStatusError",
            "status": e.response.status_code,
            "msg": "AutoDL 返回非 2xx，请检查 token 是否有效、是否已实名认证。",
        }, ensure_ascii=False, indent=2)
    if isinstance(e, httpx.TimeoutException):
        return json.dumps({"ok": False, "error_type": "Timeout", "msg": "请求超时，请重试。"},
                          ensure_ascii=False, indent=2)
    if isinstance(e, RuntimeError):  # 多为配置缺失（无 token）
        return json.dumps({"ok": False, "error_type": "ConfigError", "msg": str(e)},
                          ensure_ascii=False, indent=2)
    return json.dumps({"ok": False, "error_type": type(e).__name__, "msg": str(e)},
                      ensure_ascii=False, indent=2)


def _ok(data: Any) -> str:
    return json.dumps({"ok": True, "data": data}, ensure_ascii=False, indent=2)


# ============================================================
# 静态信息（只读，无网络）
# ============================================================

@mcp.tool(
    name="autodl_list_gpu_specs",
    annotations={"title": "列出可用 GPU 规格 ID", "readOnlyHint": True,
                 "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
async def autodl_list_gpu_specs() -> str:
    """列出 AutoDL 可用的 GPU 算力规格 ID（gpu_spec_uuid）、数据中心、常用公共镜像 UUID。

    创建实例前用它来确定 gpu_spec_uuid / image_uuid / data_center_list 的合法取值，
    避免凭空猜测 ID。数据来自官方文档附录。

    Returns: JSON，含 gpu_specs / data_centers / public_base_images / on_finish_choices。
    """
    return _ok({
        "gpu_specs": GPU_SPECS,
        "data_centers": DATA_CENTERS,
        "public_base_images": PUBLIC_BASE_IMAGES,
        "on_finish_choices": list(ON_FINISH_CHOICES),
    })


# ============================================================
# 控制面：实例生命周期
# ============================================================

class CreateInstanceInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    gpu_spec_uuid: str = Field(..., description="算力规格 ID，如 'pro6000-p'、'h800'，用 autodl_list_gpu_specs 查询")
    image_uuid: str = Field(..., description="镜像 UUID，公共镜像如 'base-image-l2t43iu6uk'，或私有镜像 'image-xxx'")
    cuda_v_from: int = Field(..., description="主机驱动 CUDA 版本下限，113 表示 cuda>=11.3", ge=0)
    req_gpu_amount: int = Field(default=1, description="GPU 数量", ge=1, le=4)
    expand_system_disk_by_gb: int = Field(default=0, description="系统盘扩容 GB", ge=0, le=500)
    data_center_list: Optional[List[str]] = Field(default=None, description="地区，如 ['westDC3','beijingDC2']，留空自动选择")
    instance_name: Optional[str] = Field(default=None, description="实例备注名")
    start_command: Optional[str] = Field(default=None, description="开机后执行命令，失败不影响开机")


@mcp.tool(
    name="autodl_create_instance",
    annotations={"title": "创建 GPU 实例", "readOnlyHint": False,
                 "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def autodl_create_instance(params: CreateInstanceInput) -> str:
    """创建一个按量计费的 GPU 实例。会开始计费，请在用完后 power_off/release。

    Returns: JSON，data 为实例 ID（如 'pro-76419909953e'）。
    """
    try:
        async with AutoDLClient() as c:
            uuid_ = await c.create_instance(**params.model_dump(exclude_none=True))
        return _ok({"instance_uuid": uuid_})
    except Exception as e:  # noqa: BLE001
        return _err(e)


class InstanceUUIDInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    instance_uuid: str = Field(..., description="实例 ID，如 'pro-76576c61fdf1'", min_length=1)


@mcp.tool(
    name="autodl_get_instance_status",
    annotations={"title": "查询实例状态", "readOnlyHint": True,
                 "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def autodl_get_instance_status(params: InstanceUUIDInput) -> str:
    """查询实例状态字符串（如 'running'）。Returns: JSON，data 为状态字符串。"""
    try:
        async with AutoDLClient() as c:
            return _ok({"status": await c.get_instance_status(params.instance_uuid)})
    except Exception as e:  # noqa: BLE001
        return _err(e)


@mcp.tool(
    name="autodl_get_instance_detail",
    annotations={"title": "获取实例详情(含SSH)", "readOnlyHint": True,
                 "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def autodl_get_instance_detail(params: InstanceUUIDInput) -> str:
    """获取实例详情：SSH 连接信息、jupyter token、各服务端口域名、资源使用率等。

    ⚠️ 返回内容含 root_password 等敏感信息，请勿外泄。Returns: JSON 详情。
    """
    try:
        async with AutoDLClient() as c:
            return _ok(await c.get_instance_detail(params.instance_uuid))
    except Exception as e:  # noqa: BLE001
        return _err(e)


class ListInstancesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    page_index: int = Field(default=1, description="页码", ge=1)
    page_size: int = Field(default=10, description="每页数量", ge=1, le=100)


@mcp.tool(
    name="autodl_list_instances",
    annotations={"title": "列出实例", "readOnlyHint": True,
                 "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def autodl_list_instances(params: ListInstancesInput) -> str:
    """分页列出实例。Returns: JSON，含 list / max_page / result_total。"""
    try:
        async with AutoDLClient() as c:
            return _ok(await c.list_instances(params.page_index, params.page_size))
    except Exception as e:  # noqa: BLE001
        return _err(e)


class PowerOnInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    instance_uuid: str = Field(..., description="实例 ID", min_length=1)
    start_command: Optional[str] = Field(default=None, description="开机后执行命令")


@mcp.tool(
    name="autodl_power_on",
    annotations={"title": "开机(有卡)", "readOnlyHint": False,
                 "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def autodl_power_on(params: PowerOnInput) -> str:
    """有卡开机（payload=gpu）。API 暂不支持无卡模式开机。Returns: JSON。"""
    try:
        async with AutoDLClient() as c:
            await c.power_on(params.instance_uuid, "gpu", params.start_command)
        return _ok({"instance_uuid": params.instance_uuid, "action": "power_on"})
    except Exception as e:  # noqa: BLE001
        return _err(e)


@mcp.tool(
    name="autodl_power_off",
    annotations={"title": "关机", "readOnlyHint": False,
                 "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def autodl_power_off(params: InstanceUUIDInput) -> str:
    """关机（停止 GPU 计费）。Returns: JSON。"""
    try:
        async with AutoDLClient() as c:
            await c.power_off(params.instance_uuid)
        return _ok({"instance_uuid": params.instance_uuid, "action": "power_off"})
    except Exception as e:  # noqa: BLE001
        return _err(e)


@mcp.tool(
    name="autodl_release_instance",
    annotations={"title": "释放实例(不可恢复)", "readOnlyHint": False,
                 "destructiveHint": True, "idempotentHint": False, "openWorldHint": True},
)
async def autodl_release_instance(params: InstanceUUIDInput) -> str:
    """释放实例（彻底删除，不可恢复）。释放前请先关机，否则可能失败。Returns: JSON。"""
    try:
        async with AutoDLClient() as c:
            await c.release(params.instance_uuid)
        return _ok({"instance_uuid": params.instance_uuid, "action": "release"})
    except Exception as e:  # noqa: BLE001
        return _err(e)


# ============================================================
# 镜像
# ============================================================

class SaveImageInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    instance_uuid: str = Field(..., description="实例 ID", min_length=1)
    image_name: str = Field(..., description="镜像名称", min_length=1)


@mcp.tool(
    name="autodl_save_image",
    annotations={"title": "保存镜像", "readOnlyHint": False,
                 "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def autodl_save_image(params: SaveImageInput) -> str:
    """把当前实例保存为私有镜像。Returns: JSON，data.image_uuid 为镜像 ID。"""
    try:
        async with AutoDLClient() as c:
            return _ok(await c.save_image(params.instance_uuid, params.image_name))
    except Exception as e:  # noqa: BLE001
        return _err(e)


@mcp.tool(
    name="autodl_list_images",
    annotations={"title": "列出私有镜像", "readOnlyHint": True,
                 "destructiveHint": False, "idempotentHint": True, "openWorldHint": True},
)
async def autodl_list_images(params: ListInstancesInput) -> str:
    """分页列出私有镜像（可据此确认保存状态 status=finished）。Returns: JSON。"""
    try:
        async with AutoDLClient() as c:
            return _ok(await c.list_images(params.page_index, params.page_size))
    except Exception as e:  # noqa: BLE001
        return _err(e)


# ============================================================
# 数据面：SSH 执行 / 上传
# ============================================================

class ExecInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    instance_uuid: str = Field(..., description="实例 ID（须处于 running）", min_length=1)
    command: str = Field(..., description="在实例上执行的 shell 命令", min_length=1)
    workdir: Optional[str] = Field(default=None, description="工作目录")
    env: Optional[dict] = Field(default=None, description="注入的环境变量")


@mcp.tool(
    name="autodl_exec_command",
    annotations={"title": "SSH 执行命令", "readOnlyHint": False,
                 "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def autodl_exec_command(params: ExecInput) -> str:
    """通过 SSH 在实例上同步执行一条命令并返回结果（适合短命令）。

    长任务（训练/复现）请用 autodl_submit_run。Returns: JSON，含 exit_code/stdout/stderr。
    """
    try:
        from . import executor
        async with AutoDLClient() as c:
            detail = await c.get_instance_detail(params.instance_uuid)
        code, out, err = await executor.exec_command(
            detail, params.command, env=params.env, workdir=params.workdir
        )
        return _ok({"exit_code": code, "stdout": out, "stderr": err})
    except Exception as e:  # noqa: BLE001
        return _err(e)


class UploadInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    instance_uuid: str = Field(..., description="实例 ID（须处于 running）", min_length=1)
    local_path: str = Field(..., description="MCP server 所在机器上的本地文件/目录路径", min_length=1)
    remote_path: str = Field(..., description="实例上的目标路径", min_length=1)


@mcp.tool(
    name="autodl_upload",
    annotations={"title": "SFTP 上传到实例", "readOnlyHint": False,
                 "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def autodl_upload(params: UploadInput) -> str:
    """把 MCP server 本地的文件/目录上传到实例（递归）。Returns: JSON。"""
    try:
        from . import executor
        async with AutoDLClient() as c:
            detail = await c.get_instance_detail(params.instance_uuid)
        await executor.upload(detail, params.local_path, params.remote_path)
        return _ok({"uploaded": params.local_path, "to": params.remote_path})
    except Exception as e:  # noqa: BLE001
        return _err(e)


# ============================================================
# Run 生命周期（异步 submit → poll）
# ============================================================

class SubmitRunInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    gpu_spec_uuid: str = Field(..., description="算力规格 ID")
    image_uuid: str = Field(..., description="镜像 UUID")
    cuda_v_from: int = Field(..., description="CUDA 版本下限，如 118 表示 >=11.8", ge=0)
    command: str = Field(..., description="在 GPU 实例上执行的命令", min_length=1)
    req_gpu_amount: int = Field(default=1, ge=1, le=4, description="GPU 数量")
    expand_system_disk_by_gb: int = Field(default=0, ge=0, le=500, description="系统盘扩容 GB")
    data_center_list: Optional[List[str]] = Field(default=None, description="地区列表")
    instance_name: Optional[str] = Field(default=None, description="实例备注名")
    upload_dir: Optional[str] = Field(default=None, description="运行前上传的本地目录(MCP server 上)")
    remote_dir: str = Field(default="/root/workspace", description="上传目标&默认工作目录")
    workdir: Optional[str] = Field(default=None, description="命令工作目录")
    env: Optional[dict] = Field(default=None, description="环境变量")
    save_image_name: Optional[str] = Field(default=None, description="非空则运行后保存镜像")
    on_finish: str = Field(default="power_off", description="收尾动作：keep|power_off|release")
    wait_running_timeout: float = Field(default=600.0, description="等待开机超时(秒)", gt=0)


@mcp.tool(
    name="autodl_submit_run",
    annotations={"title": "提交一次 GPU 运行(异步)", "readOnlyHint": False,
                 "destructiveHint": False, "idempotentHint": False, "openWorldHint": True},
)
async def autodl_submit_run(params: SubmitRunInput) -> str:
    """提交一次完整的「创建实例→上传→跑命令→收尾」运行，**立即返回 run_id**（后台执行）。

    随后用 autodl_get_run 查询状态、autodl_tail_run_logs 看日志、autodl_cancel_run 取消。
    默认 on_finish=power_off：跑完自动关机止血。Returns: JSON，data.run_id。
    """
    try:
        spec = RunSpec(**params.model_dump())
        spec.validate()
        run_id = _run_manager.submit(spec)
        return _ok({"run_id": run_id, "state": "pending"})
    except Exception as e:  # noqa: BLE001
        return _err(e)


class RunIdInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    run_id: str = Field(..., description="autodl_submit_run 返回的 run_id", min_length=1)


@mcp.tool(
    name="autodl_get_run",
    annotations={"title": "查询运行状态", "readOnlyHint": True,
                 "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
async def autodl_get_run(params: RunIdInput) -> str:
    """查询某次运行的状态/退出码/错误/实例ID/镜像ID。Returns: JSON 运行记录。"""
    try:
        rec = _run_manager.get(params.run_id)
        return _ok({
            "run_id": rec.run_id, "state": rec.state, "instance_uuid": rec.instance_uuid,
            "exit_code": rec.exit_code, "error": rec.error, "image_uuid": rec.image_uuid,
            "created_at": rec.created_at, "updated_at": rec.updated_at,
        })
    except Exception as e:  # noqa: BLE001
        return _err(e)


class TailLogsInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    run_id: str = Field(..., description="run_id", min_length=1)
    lines: int = Field(default=100, description="返回末尾多少行日志", ge=1, le=2000)


@mcp.tool(
    name="autodl_tail_run_logs",
    annotations={"title": "查看运行日志(末尾N行)", "readOnlyHint": True,
                 "destructiveHint": False, "idempotentHint": True, "openWorldHint": False},
)
async def autodl_tail_run_logs(params: TailLogsInput) -> str:
    """返回某次运行的末尾 N 行日志（含 create/wait/exec/stderr 等阶段）。Returns: JSON。"""
    try:
        return _ok({"run_id": params.run_id, "logs": _run_manager.tail_logs(params.run_id, params.lines)})
    except Exception as e:  # noqa: BLE001
        return _err(e)


@mcp.tool(
    name="autodl_cancel_run",
    annotations={"title": "取消运行", "readOnlyHint": False,
                 "destructiveHint": True, "idempotentHint": True, "openWorldHint": True},
)
async def autodl_cancel_run(params: RunIdInput) -> str:
    """取消一次运行，并尽力对其实例关机止血。Returns: JSON 最新运行记录。"""
    try:
        rec = await _run_manager.cancel(params.run_id)
        return _ok({"run_id": rec.run_id, "state": rec.state, "instance_uuid": rec.instance_uuid})
    except Exception as e:  # noqa: BLE001
        return _err(e)


def main() -> None:
    """以 SSE transport 启动。端点：http://<MCP_HOST>:<MCP_PORT>/sse"""
    mcp.run(transport="sse")


if __name__ == "__main__":
    main()
