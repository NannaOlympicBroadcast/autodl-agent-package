"""Project101 · AutoDL 算力接入：控制面 + 数据面 + (MCP/CLI) 双接入面。"""
from .client import AutoDLClient
from .config import Settings, load_settings
from .errors import AutoDLError, ExecutionError, RunNotFoundError
from .models import RunSpec
from .runs import RunManager, RunState
from .ssh_registry import SshInstance, SshRegistry, parse_ssh_target

__all__ = [
    "AutoDLClient", "Settings", "load_settings",
    "AutoDLError", "ExecutionError", "RunNotFoundError",
    "RunSpec", "RunManager", "RunState",
    "SshInstance", "SshRegistry", "parse_ssh_target",
]
__version__ = "0.1.0"
