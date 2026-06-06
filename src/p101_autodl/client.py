"""控制面：AutoDL 容器实例 Pro API 适配器。

逐一对应官方文档的 9 个接口，全部真实 httpx 调用，无任何 mock。
统一在 _call 里校验返回信封 {"code": "Success", "data": ..., "msg": "", "request_id": ...}，
非 Success 一律抛 AutoDLError 并带上 request_id。

注意：文档中「获取实例详情(snapshot)」「获取实例状态(status)」标注为 GET 但带 body，
这里忠实按文档用 GET + json body 发送（httpx 的 request() 支持），不擅自改成 POST。
"""
from __future__ import annotations

import asyncio
from typing import Any, Callable, List, Optional

import httpx

from .config import Settings, load_settings
from .errors import AutoDLError

# --- 接口路径常量 ---
EP_CREATE = "/api/v1/dev/instance/pro/create"
EP_SNAPSHOT = "/api/v1/dev/instance/pro/snapshot"
EP_STATUS = "/api/v1/dev/instance/pro/status"
EP_LIST = "/api/v1/dev/instance/pro/list"
EP_POWER_ON = "/api/v1/dev/instance/pro/power_on"
EP_POWER_OFF = "/api/v1/dev/instance/pro/power_off"
EP_RELEASE = "/api/v1/dev/instance/pro/release"
EP_IMAGE_SAVE = "/api/v1/dev/instance/pro/image/save"
EP_IMAGE_LIST = "/api/v1/dev/instance/pro/image/private/list"


class AutoDLClient:
    """异步 AutoDL Pro API 客户端。需在 `async with` 上下文中使用。"""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        http: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self.settings = settings or load_settings()
        self._http = http
        self._owns_http = http is None

    async def __aenter__(self) -> "AutoDLClient":
        if self._http is None:
            self._http = httpx.AsyncClient(
                base_url=self.settings.base_url,
                headers={"Authorization": self.settings.token},
                timeout=self.settings.request_timeout,
            )
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self._owns_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _call(self, method: str, path: str, body: Optional[dict] = None) -> Any:
        if self._http is None:
            raise RuntimeError("AutoDLClient 必须在 `async with AutoDLClient() as c:` 中使用")
        # 实测：AutoDL 线上 API 的 GET 端点（status/snapshot）不接受 JSON body，
        # 文档标注 GET+body 是误导，实际需要走 query params（?instance_uuid=xxx）。
        # POST 端点继续用 JSON body。
        if method.upper() == "GET":
            resp = await self._http.request(method, path, params=body or {})
        else:
            resp = await self._http.request(method, path, json=body or {})
        resp.raise_for_status()  # 网络/HTTP 层错误直接抛 httpx.HTTPStatusError
        payload = resp.json()
        if payload.get("code") != "Success":
            raise AutoDLError(
                payload.get("code"),
                payload.get("msg"),
                payload.get("request_id"),
                endpoint=path,
            )
        return payload.get("data")

    # ---------------- 实例生命周期 ----------------

    async def create_instance(
        self,
        *,
        gpu_spec_uuid: str,
        image_uuid: str,
        cuda_v_from: int,
        req_gpu_amount: int = 1,
        expand_system_disk_by_gb: int = 0,
        data_center_list: Optional[List[str]] = None,
        instance_name: Optional[str] = None,
        start_command: Optional[str] = None,
    ) -> str:
        """创建实例（默认按量计费）。返回实例 ID，如 'pro-76419909953e'。"""
        body: dict[str, Any] = {
            "req_gpu_amount": req_gpu_amount,
            "expand_system_disk_by_gb": expand_system_disk_by_gb,
            "gpu_spec_uuid": gpu_spec_uuid,
            "image_uuid": image_uuid,
            "cuda_v_from": cuda_v_from,
        }
        if data_center_list:
            body["data_center_list"] = data_center_list
        if instance_name:
            body["instance_name"] = instance_name
        if start_command:
            body["start_command"] = start_command
        return await self._call("POST", EP_CREATE, body)

    async def get_instance_detail(self, instance_uuid: str) -> dict:
        """获取实例详情（含 SSH 连接信息、jupyter、各服务端口域名、资源使用率）。"""
        return await self._call("GET", EP_SNAPSHOT, {"instance_uuid": instance_uuid})

    async def get_instance_status(self, instance_uuid: str) -> str:
        """获取实例状态字符串，如 'running' / 'shutdown' 等。"""
        return await self._call("GET", EP_STATUS, {"instance_uuid": instance_uuid})

    async def list_instances(self, page_index: int = 1, page_size: int = 10) -> dict:
        """分页列出实例。返回含 list / max_page / result_total 的 dict。"""
        return await self._call(
            "POST", EP_LIST, {"page_index": page_index, "page_size": page_size}
        )

    async def power_on(
        self,
        instance_uuid: str,
        payload: str = "gpu",
        start_command: Optional[str] = None,
    ) -> Any:
        """开机。payload 目前仅支持 'gpu'（有卡开机），API 暂不支持无卡模式开机。"""
        body: dict[str, Any] = {"instance_uuid": instance_uuid, "payload": payload}
        if start_command:
            body["start_command"] = start_command
        return await self._call("POST", EP_POWER_ON, body)

    async def power_off(self, instance_uuid: str) -> Any:
        """关机（停止 GPU 计费）。"""
        return await self._call("POST", EP_POWER_OFF, {"instance_uuid": instance_uuid})

    async def release(self, instance_uuid: str) -> Any:
        """释放实例（彻底删除，不可恢复）。释放前需先关机。"""
        return await self._call("POST", EP_RELEASE, {"instance_uuid": instance_uuid})

    # ---------------- 镜像 ----------------

    async def save_image(self, instance_uuid: str, image_name: str) -> dict:
        """保存当前实例为私有镜像。返回 {'image_uuid': ...}，用列表接口确认保存状态。"""
        return await self._call(
            "POST", EP_IMAGE_SAVE,
            {"instance_uuid": instance_uuid, "image_name": image_name},
        )

    async def list_images(self, page_index: int = 1, page_size: int = 10) -> dict:
        """分页列出私有镜像。"""
        return await self._call(
            "POST", EP_IMAGE_LIST, {"page_index": page_index, "page_size": page_size}
        )

    # ---------------- 编排辅助 ----------------

    async def wait_until_running(
        self,
        instance_uuid: str,
        *,
        timeout: float = 600.0,
        interval: float = 5.0,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> str:
        """轮询状态直到 'running'，超时抛 TimeoutError。返回最终状态。"""
        loop = asyncio.get_event_loop()
        deadline = loop.time() + timeout
        last = ""
        while True:
            status = await self.get_instance_status(instance_uuid)
            if status != last and on_status:
                on_status(status)
            last = status
            if status == "running":
                return status
            if loop.time() >= deadline:
                raise TimeoutError(
                    f"等待实例 {instance_uuid} 进入 running 超时（{timeout}s），"
                    f"最后状态：{status!r}"
                )
            await asyncio.sleep(interval)
