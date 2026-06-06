"""异常类型。

所有错误都尽量携带可定位信息（code / msg / request_id / endpoint），
方便把 AutoDL 的真实报错原样透传给上层（MCP / CLI），不做吞掉或伪造。
"""
from __future__ import annotations

from typing import Optional


class AutoDLError(Exception):
    """AutoDL API 返回 code != 'Success' 时抛出。"""

    def __init__(
        self,
        code: Optional[str],
        msg: Optional[str],
        request_id: Optional[str] = None,
        endpoint: Optional[str] = None,
    ) -> None:
        self.code = code
        self.msg = msg
        self.request_id = request_id
        self.endpoint = endpoint
        super().__init__(
            f"AutoDL API 调用失败 [endpoint={endpoint}] code={code!r} "
            f"msg={msg!r} request_id={request_id!r}"
        )


class ExecutionError(Exception):
    """数据面（SSH/SFTP）执行失败。"""


class RunNotFoundError(Exception):
    """查询了一个不存在的 run_id。"""
