"""编排层：把控制面 + 数据面串成一次完整的「上 GPU 跑代码」。

生命周期：create → 等待 running → snapshot 拿 SSH → (可选)上传 → SSH 执行(流式日志)
        → (可选)保存镜像 → 按 on_finish 收尾(keep/power_off/release)。

两种驱动方式，复用同一个 run_lifecycle：
  - run_foreground(): 前台阻塞执行，日志实时回调 —— 适合 CLI（Claude Code/Codex/openclaw 能等待）。
  - submit(): 后台 asyncio 任务，立即返回 run_id，再 get/tail 轮询 —— 适合 SSE MCP（长任务 vs 聊天轮次）。

任何环节失败：run 置 FAILED，记录真实错误；并尽力 power_off 实例以止血（避免空烧 GPU 费用）。
绝不伪造成功，绝不静默吞错。

⚠️ 持久化说明：run 记录落在本地 JSON 文件，后台任务活在进程内。
   这对单机/开发足够，但**不是**生产级队列。多副本/重启续跑需换成真正的队列+DB，
   这一点不藏着掖着 —— 当前实现就是进程内 + 本地文件。
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable, Dict, Optional

from .client import AutoDLClient
from .errors import RunNotFoundError
from .models import RunSpec

RUNS_DIR = Path(
    __import__("os").environ.get(
        "P101_RUNS_DIR", str(Path.home() / ".project101" / "autodl-runs")
    )
)


class RunState(str, Enum):
    PENDING = "pending"
    CREATING = "creating"
    WAITING = "waiting"          # 等待实例 running
    UPLOADING = "uploading"
    RUNNING = "running"          # SSH 命令执行中
    SAVING = "saving"            # 保存镜像
    FINISHING = "finishing"      # 收尾(关机/释放)
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL = {RunState.SUCCEEDED, RunState.FAILED, RunState.CANCELLED}


@dataclass
class RunRecord:
    run_id: str
    state: str
    spec: dict
    instance_uuid: Optional[str] = None
    exit_code: Optional[int] = None
    error: Optional[str] = None
    image_uuid: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def log_path(self) -> Path:
        return RUNS_DIR / f"{self.run_id}.log"

    @property
    def json_path(self) -> Path:
        return RUNS_DIR / f"{self.run_id}.json"


class RunManager:
    """编排器。MCP server 持有一个全局实例；CLI 每次新建一个。"""

    def __init__(self) -> None:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        self._records: Dict[str, RunRecord] = {}
        self._tasks: Dict[str, asyncio.Task] = {}

    # ---------------- 持久化 ----------------

    def _persist(self, rec: RunRecord) -> None:
        rec.updated_at = time.time()
        self._records[rec.run_id] = rec
        rec.json_path.write_text(
            json.dumps(asdict(rec), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _append_log(self, rec: RunRecord, line: str) -> None:
        with rec.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def get(self, run_id: str) -> RunRecord:
        if run_id in self._records:
            return self._records[run_id]
        jp = RUNS_DIR / f"{run_id}.json"
        if jp.exists():
            data = json.loads(jp.read_text(encoding="utf-8"))
            rec = RunRecord(**data)
            self._records[run_id] = rec
            return rec
        raise RunNotFoundError(f"未找到 run_id={run_id}")

    def tail_logs(self, run_id: str, n: int = 100) -> str:
        rec = self.get(run_id)
        if not rec.log_path.exists():
            return ""
        lines = rec.log_path.read_text(encoding="utf-8").splitlines()
        return "\n".join(lines[-n:])

    # ---------------- 核心生命周期 ----------------

    async def run_lifecycle(
        self, rec: RunRecord, on_line: Optional[Callable[[str], None]] = None
    ) -> RunRecord:
        spec = RunSpec(**rec.spec)
        spec.validate()

        def emit(line: str) -> None:
            self._append_log(rec, line)
            if on_line:
                on_line(line)

        try:
            async with AutoDLClient() as client:
                # 1) 创建
                rec.state = RunState.CREATING.value
                self._persist(rec)
                emit(f"[create] gpu={spec.gpu_spec_uuid} image={spec.image_uuid} "
                     f"cuda>={spec.cuda_v_from} gpu_amount={spec.req_gpu_amount}")
                instance_uuid = await client.create_instance(
                    gpu_spec_uuid=spec.gpu_spec_uuid,
                    image_uuid=spec.image_uuid,
                    cuda_v_from=spec.cuda_v_from,
                    req_gpu_amount=spec.req_gpu_amount,
                    expand_system_disk_by_gb=spec.expand_system_disk_by_gb,
                    data_center_list=spec.data_center_list,
                    instance_name=spec.instance_name,
                )
                rec.instance_uuid = instance_uuid
                emit(f"[create] 实例已创建：{instance_uuid}")
                self._persist(rec)

                # 2) 等待 running
                rec.state = RunState.WAITING.value
                self._persist(rec)
                await client.wait_until_running(
                    instance_uuid,
                    timeout=spec.wait_running_timeout,
                    on_status=lambda s: emit(f"[wait] status={s}"),
                )

                # 3) 取 SSH 详情
                detail = await client.get_instance_detail(instance_uuid)
                emit(f"[ssh] {detail.get('proxy_host')}:{detail.get('ssh_port')} 已就绪")

                # 4) 上传（可选）
                from . import executor  # 延迟导入，避免无 paramiko 时影响纯控制面
                if spec.upload_dir:
                    rec.state = RunState.UPLOADING.value
                    self._persist(rec)
                    emit(f"[upload] {spec.upload_dir} -> {spec.remote_dir}")
                    await executor.upload(detail, spec.upload_dir, spec.remote_dir)

                # 5) 执行命令（流式）
                rec.state = RunState.RUNNING.value
                self._persist(rec)
                emit(f"[exec] $ {spec.command}")
                workdir = spec.workdir or (spec.remote_dir if spec.upload_dir else None)
                exit_code, _stdout, err = await executor.exec_command(
                    detail, spec.command, on_line=emit, env=spec.env, workdir=workdir
                )
                rec.exit_code = exit_code
                if err.strip():
                    emit("[stderr] " + err.strip())
                emit(f"[exec] exit_code={exit_code}")

                # 6) 保存镜像（可选）
                if spec.save_image_name:
                    rec.state = RunState.SAVING.value
                    self._persist(rec)
                    img = await client.save_image(instance_uuid, spec.save_image_name)
                    rec.image_uuid = img.get("image_uuid") if isinstance(img, dict) else None
                    emit(f"[image] 已请求保存镜像：{rec.image_uuid}（用 list_images 确认状态）")

                # 7) 收尾
                await self._finish(client, rec, spec, emit)

                rec.state = (
                    RunState.SUCCEEDED.value if exit_code == 0 else RunState.FAILED.value
                )
                if exit_code != 0 and not rec.error:
                    rec.error = f"命令退出码非零：{exit_code}"
                self._persist(rec)
                return rec

        except asyncio.CancelledError:
            rec.state = RunState.CANCELLED.value
            rec.error = "运行被取消"
            emit("[cancel] 运行被取消，尝试关机止血")
            await self._safety_power_off(rec, emit)
            self._persist(rec)
            raise
        except Exception as exc:  # noqa: BLE001 —— 透传真实错误，不伪造
            rec.state = RunState.FAILED.value
            rec.error = f"{type(exc).__name__}: {exc}"
            emit(f"[error] {rec.error}")
            await self._safety_power_off(rec, emit)
            self._persist(rec)
            return rec

    async def _finish(self, client, rec, spec, emit) -> None:
        if spec.on_finish == "keep":
            emit("[finish] on_finish=keep，保留实例运行（注意：GPU 持续计费）")
            return
        rec.state = RunState.FINISHING.value
        self._persist(rec)
        if spec.on_finish in ("power_off", "release"):
            await client.power_off(rec.instance_uuid)
            emit("[finish] 已关机")
        if spec.on_finish == "release":
            await client.release(rec.instance_uuid)
            emit("[finish] 已释放实例")

    async def _safety_power_off(self, rec, emit) -> None:
        """失败/取消时尽力关机，避免空烧 GPU。关机本身失败也只记录、不掩盖原始错误。"""
        if not rec.instance_uuid:
            return
        try:
            async with AutoDLClient() as client:
                await client.power_off(rec.instance_uuid)
                emit(f"[safety] 已对 {rec.instance_uuid} 执行关机止血")
        except Exception as exc:  # noqa: BLE001
            emit(f"[safety] 止血关机失败（请手动检查实例 {rec.instance_uuid}）：{exc}")

    # ---------------- 两种驱动 ----------------

    async def run_foreground(
        self, spec: RunSpec, on_line: Optional[Callable[[str], None]] = None
    ) -> RunRecord:
        rec = RunRecord(run_id=_new_id(), state=RunState.PENDING.value, spec=asdict(spec))
        self._persist(rec)
        return await self.run_lifecycle(rec, on_line=on_line)

    def submit(self, spec: RunSpec) -> str:
        rec = RunRecord(run_id=_new_id(), state=RunState.PENDING.value, spec=asdict(spec))
        self._persist(rec)
        task = asyncio.create_task(self.run_lifecycle(rec))
        self._tasks[rec.run_id] = task
        task.add_done_callback(lambda _t, rid=rec.run_id: self._tasks.pop(rid, None))
        return rec.run_id

    async def cancel(self, run_id: str) -> RunRecord:
        rec = self.get(run_id)
        task = self._tasks.get(run_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        elif rec.state not in {s.value for s in TERMINAL}:
            # 任务不在本进程（如重启后），只能尽力止血
            await self._safety_power_off(rec, lambda line: self._append_log(rec, line))
            rec.state = RunState.CANCELLED.value
            self._persist(rec)
        return self.get(run_id)


def _new_id() -> str:
    return "run-" + uuid.uuid4().hex[:12]
