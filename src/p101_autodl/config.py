"""运行时配置。

所有敏感信息（开发者 Token）只从环境变量读取，绝不写死、绝不内置默认 token。
缺失时直接抛错并给出可执行的修复指引，而不是静默 fallback。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_BASE_URL = "https://api.autodl.com"


@dataclass(frozen=True)
class Settings:
    token: str
    base_url: str = DEFAULT_BASE_URL
    request_timeout: float = 30.0
    # SSH（数据面）相关
    ssh_username: str = "root"
    ssh_connect_timeout: float = 30.0


def load_settings() -> Settings:
    """从环境变量加载配置。

    环境变量：
      AUTODL_TOKEN     [必填] 开发者 Token，控制台 → 账号 → 设置 → 开发者Token
      AUTODL_BASE_URL  [选填] 默认 https://api.autodl.com
      AUTODL_TIMEOUT   [选填] HTTP 超时秒数，默认 30
      AUTODL_SSH_TIMEOUT [选填] SSH 连接超时秒数，默认 30
    """
    token = os.environ.get("AUTODL_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "AUTODL_TOKEN 未设置。请在 AutoDL 控制台 → 账号 → 设置 → 开发者Token "
            "(https://www.autodl.com/console/center/settings/token) 获取后设置：\n"
            "  export AUTODL_TOKEN=<your-token>\n"
            "注意：使用 Pro API 需先完成个人实名认证或企业认证。"
        )
    base_url = os.environ.get("AUTODL_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    try:
        timeout = float(os.environ.get("AUTODL_TIMEOUT", "30"))
        ssh_timeout = float(os.environ.get("AUTODL_SSH_TIMEOUT", "30"))
    except ValueError as exc:  # pragma: no cover - 配置错误直接暴露
        raise RuntimeError(f"超时配置不是合法数字：{exc}") from exc

    return Settings(
        token=token,
        base_url=base_url,
        request_timeout=timeout,
        ssh_connect_timeout=ssh_timeout,
    )
