"""编排层：把控制面 + 数据面串成一次完整的「上 GPU 跑代码」。

生命周期：create → 等待 running → snapshot 拿 SSH → (可选)上传 → SSH 执行(流式日志)
        → (可选)保存镜像 → 按 on_finish 收尾(keep/power_off/release)。

实例来源（RunSpec.target_instance_uuid）：
  - 不填：新建 AutoDL 实例（需 gpu_spec_uuid / image_uuid / cuda_v_from）。
  - AutoDL UUID：使用已有 AutoDL 实例（需处于 running 状态）。
  - ssh-xxx：使用已注册的自定义 SSH 实例（跳过 create/wait；无 save_image/on_finish）。

执行模式（RunSpec.detach）：
  - False（默认）：阻塞等待命令结束，返回 exit_code。
  - True：nohup 后台提交，立即返回 PID 和日志路径，SSH 随后断开。

两种驱动方式，复用同一个 run_lifecycle：
  - run_foreground(): 前台阻塞执行，日志实时回调 —— 适合 CLI。
  - submit(): 后台 asyncio 任务，立即返回 run_id，再 get/tail 轮询 —— 适合 SSE MCP。

任何环节失败：run 置 FAILED，记录真实错误；仅对*新建*的实例尝试 power_off 止血。
绝不伪造成功，绝不静默吞错。

⚠️ 持久化说明：run 记录落在本地 JSON 文件，后台任务活在进程内。
   这对单机/开发足够，但**不是**生产级队列。多副本/重启续跑需换成真正的队列+DB。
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
from .errors import ExecutionError, RunNotFoundError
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
    DETACHED = "detached"        # 非阻塞提交完成，进程在远端后台运行
    SAVING = "saving"            # 保存镜像
    FINISHING = "finishing"      # 收尾(关机/释放)
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL = {RunState.SUCCEEDED, RunState.FAILED, RunState.CANCELLED, RunState.DETACHED}


@dataclass
class RunRecord:
    run_id: str
    state: str
    spec: dict
    instance_uuid: Optional[str] = None
    exit_code: Optional[int] = None
    error: Optional[str] = None
    image_uuid: Optional[str] = None
    remote_pid: Optional[int] = None       # detach 模式下的远端进程 PID
    remote_log_path: Optional[str] = None  # detach 模式下的远端日志路径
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

    # ──────────── 持久化 ────────────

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

    # ──────────── 实例解析 ────────────

    async def _resolve_instance(
        self, rec: RunRecord, spec: RunSpec, emit: Callable[[str], None]
    ) -> dict:
        """解析目标实例，返回 SSH detail 字典。

        - target_instance_uuid 为 ssh-xxx：从 SshRegistry 读取自定义 SSH 凭据。
        - target_instance_uuid 为 AutoDL UUID：验证实例在线后取 detail。
        - 不填：新建 AutoDL 实例，等待 running，取 detail。
        """
        from . import executor  # noqa: PLC0415

        if spec.target_instance_uuid:
            uuid_ = spec.target_instance_uuid
            rec.instance_uuid = uuid_
            self._persist(rec)

            if spec.target_instance_uuid.startswith("ssh-"):
                from .ssh_registry import SshRegistry  # noqa: PLC0415
                detail = SshRegistry().get_detail(uuid_)
                if detail is None:
                    raise ExecutionError(f"未找到已注册的 SSH 实例：{uuid_}")
                emit(f"[target] 自定义 SSH 实例 {uuid_}")
                return detail
            else:
                rec.state = RunState.WAITING.value
                self._persist(rec)
                async with AutoDLClient() as client:
                    status = await client.get_instance_status(uuid_)
                    if status != "running":
                        raise ExecutionError(
                            f"目标实例 {uuid_} 状态={status!r}，需为 running"
                        )
                    detail = await client.get_instance_detail(uuid_)
                emit(f"[target] 使用已有 AutoDL 实例 {uuid_} (running)")
                return detail

        # 新建 AutoDL 实例
        rec.state = RunState.CREATING.value
        self._persist(rec)
        emit(
            f"[create] gpu={spec.gpu_spec_uuid} image={spec.image_uuid} "
            f"cuda>={spec.cuda_v_from} gpu_amount={spec.req_gpu_amount}"
        )
        async with AutoDLClient() as client:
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

            rec.state = RunState.WAITING.value
            self._persist(rec)
            await client.wait_until_running(
                instance_uuid,
                timeout=spec.wait_running_timeout,
                on_status=lambda s: emit(f"[wait] status={s}"),
            )

            detail = await client.get_instance_detail(instance_uuid)
            emit(f"[ssh] {detail.get('proxy_host')}:{detail.get('ssh_port')} 已就绪")
            return detail

    # ──────────── 核心生命周期 ────────────

    async def run_lifecycle(
        self, rec: RunRecord, on_line: Optional[Callable[[str], None]] = None
    ) -> RunRecord:
        spec = RunSpec(**rec.spec)
        spec.validate()

        def emit(line: str) -> None:
            self._append_log(rec, line)
            if on_line:
                on_line(line)

        # 只对我们自己创建的实例做止血关机
        created_new_instance = not bool(spec.target_instance_uuid)
        is_custom_ssh = bool(
            spec.target_instance_uuid
            and spec.target_instance_uuid.startswith("ssh-")
        )

        try:
            from . import executor  # noqa: PLC0415

            # 1) 解析实例
            detail = await self._resolve_instance(rec, spec, emit)

            # 2) 上传（可选）
            if spec.upload_dir:
                rec.state = RunState.UPLOADING.value
                self._persist(rec)
                emit(f"[upload] {spec.upload_dir} -> {spec.remote_dir}")
                await executor.upload(detail, spec.upload_dir, spec.remote_dir)

            # 3) 执行命令
            rec.state = RunState.RUNNING.value
            self._persist(rec)
            workdir = spec.workdir or (spec.remote_dir if spec.upload_dir else None)
            emit(f"[exec] $ {spec.command}")

            if spec.detach:
                # 非阻塞：nohup 后台提交，立即拿到 PID
                await executor.exec_command(
                    detail, f"mkdir -p '{spec.remote_log_dir}'"
                )
                log_path = f"{spec.remote_log_dir}/p101_{rec.run_id}.log"
                pid, _ = await executor.exec_detach(
                    detail, spec.command, log_path,
                    env=spec.env, workdir=workdir,
                )
                rec.remote_pid = pid
                rec.remote_log_path = log_path
                emit(f"[exec:detach] PID={pid}  log={log_path}")
                rec.state = RunState.DETACHED.value
                if spec.on_finish != "keep":
                    emit(
                        "[warn] detach=True 时 on_finish 被忽略，实例保持运行；"
                        f"请在 PID {pid} 结束后手动关机"
                    )
                self._persist(rec)
                return rec

            # 阻塞执行
            exit_code, _stdout, err = await executor.exec_command(
                detail, spec.command, on_line=emit, env=spec.env, workdir=workdir
            )
            rec.exit_code = exit_code
            if err.strip():
                emit("[stderr] " + err.strip())
            emit(f"[exec] exit_code={exit_code}")

            # 4) 保存镜像（仅 AutoDL 实例）
            if spec.save_image_name and not is_custom_ssh:
                rec.state = RunState.SAVING.value
                self._persist(rec)
                async with AutoDLClient() as client:
                    img = await client.save_image(rec.instance_uuid, spec.save_image_name)
                rec.image_uuid = img.get("image_uuid") if isinstance(img, dict) else None
                emit(f"[image] 已请求保存镜像：{rec.image_uuid}（用 list_images 确认状态）")

            # 5) 收尾（仅 AutoDL 实例）
            if not is_custom_ssh:
                async with AutoDLClient() as client:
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
            emit("[cancel] 运行被取消")
            if created_new_instance:
                emit("尝试关机止血")
                await self._safety_power_off(rec, emit)
            self._persist(rec)
            raise

        except Exception as exc:  # noqa: BLE001
            rec.state = RunState.FAILED.value
            rec.error = f"{type(exc).__name__}: {exc}"
            emit(f"[error] {rec.error}")
            if created_new_instance:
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

    # ──────────── 两种驱动 ────────────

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
