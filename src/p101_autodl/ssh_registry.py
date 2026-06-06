"""自定义 SSH 实例注册表。

允许用户把任意可 SSH 的机器注册为虚拟实例（uuid 形如 ssh-xxxxxxxxxxxx），
与 AutoDL 实例统一用于 exec / upload / run 等命令。
注册信息持久化到本地 JSON（~/.project101/ssh-instances.json）。
UUID 由 user@host:port 哈希确定，重复注册同一目标只会更新凭据。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

REGISTRY_PATH = Path(
    os.environ.get("P101_SSH_REGISTRY",
                   str(Path.home() / ".project101" / "ssh-instances.json"))
)


@dataclass
class SshInstance:
    uuid: str               # "ssh-<12 hex>"，由 user@host:port 哈希确定
    host: str
    port: int
    username: str
    password: Optional[str] = None
    key_filename: Optional[str] = None  # SSH 私钥路径
    label: Optional[str] = None
    registered_at: float = field(default_factory=time.time)

    def to_detail(self) -> dict:
        """返回 executor.ssh_params_from_detail 可识别的 detail 字典。"""
        return {
            "_source": "custom_ssh",
            "host": self.host,
            "port": self.port,
            "username": self.username,
            "password": self.password,
            "key_filename": self.key_filename,
        }

    def to_info(self) -> dict:
        """摘要信息（不含密码明文）。"""
        return {
            "uuid": self.uuid,
            "label": self.label,
            "host": self.host,
            "port": self.port,
            "username": self.username,
            "auth": "key" if self.key_filename else ("password" if self.password else "none"),
            "key_filename": self.key_filename,
            "registered_at": self.registered_at,
        }


def parse_ssh_target(target: str, default_user: str = "root",
                     default_port: int = 22) -> tuple[str, int, str]:
    """解析 SSH 目标字符串，返回 (host, port, username)。

    支持格式：
      - user@host:port
      - user@host
      - host:port
      - host
      - ssh://user@host:port
    """
    s = target.strip()
    if s.startswith("ssh://"):
        s = s[6:]

    username = default_user
    if "@" in s:
        username, s = s.rsplit("@", 1)

    host, port = s, default_port
    if ":" in s:
        host, port_str = s.rsplit(":", 1)
        if not port_str.isdigit():
            raise ValueError(f"端口号无效：{port_str!r}，目标字符串：{target!r}")
        port = int(port_str)

    if not host:
        raise ValueError(f"主机名不能为空，目标字符串：{target!r}")

    return host, port, username


class SshRegistry:
    """自定义 SSH 实例注册表，持久化至本地 JSON。

    MCP server 使用全局单例；CLI 每次调用时新建实例（从磁盘加载）。
    """

    def __init__(self) -> None:
        REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._instances: Dict[str, SshInstance] = {}
        self._load()

    def _load(self) -> None:
        if not REGISTRY_PATH.exists():
            return
        try:
            data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            for d in data:
                inst = SshInstance(**d)
                self._instances[inst.uuid] = inst
        except Exception:  # noqa: BLE001
            pass  # 损坏的注册表从空白开始

    def _save(self) -> None:
        REGISTRY_PATH.write_text(
            json.dumps([asdict(i) for i in self._instances.values()],
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _make_uuid(username: str, host: str, port: int) -> str:
        key = f"{username}@{host}:{port}"
        return "ssh-" + hashlib.sha256(key.encode()).hexdigest()[:12]

    def register(
        self,
        host: str,
        port: int = 22,
        username: str = "root",
        password: Optional[str] = None,
        key_filename: Optional[str] = None,
        label: Optional[str] = None,
    ) -> SshInstance:
        """注册（或更新凭据）一个自定义 SSH 实例，返回 SshInstance。"""
        uuid = self._make_uuid(username, host, port)
        inst = SshInstance(
            uuid=uuid,
            host=host,
            port=port,
            username=username,
            password=password,
            key_filename=key_filename,
            label=label or f"{username}@{host}:{port}",
            registered_at=time.time(),
        )
        self._instances[uuid] = inst
        self._save()
        return inst

    def get(self, uuid: str) -> Optional[SshInstance]:
        return self._instances.get(uuid)

    def get_detail(self, uuid: str) -> Optional[dict]:
        """返回 executor.ssh_params_from_detail 可识别的 detail；未找到返回 None。"""
        inst = self.get(uuid)
        return inst.to_detail() if inst else None

    def remove(self, uuid: str) -> bool:
        if uuid not in self._instances:
            return False
        del self._instances[uuid]
        self._save()
        return True

    def list_all(self) -> List[SshInstance]:
        return list(self._instances.values())

    @staticmethod
    def is_custom_uuid(uuid: str) -> bool:
        return uuid.startswith("ssh-")


async def resolve_detail(instance_uuid: str) -> dict:
    """解析任意实例 UUID（AutoDL 或自定义 SSH）→ SSH detail 字典。

    供 mcp_server / cli 的 exec / upload 命令共用，避免重复逻辑。
    """
    if SshRegistry.is_custom_uuid(instance_uuid):
        detail = SshRegistry().get_detail(instance_uuid)
        if detail is None:
            from .errors import ExecutionError
            raise ExecutionError(f"未找到已注册的 SSH 实例：{instance_uuid}")
        return detail
    else:
        from .client import AutoDLClient
        async with AutoDLClient() as client:
            return await client.get_instance_detail(instance_uuid)
