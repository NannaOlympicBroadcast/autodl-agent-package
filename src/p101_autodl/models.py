"""常量表与运行规格模型。

GPU 规格 ID、数据中心、公共基础镜像 UUID 均直接抄自 AutoDL 官方文档附录：
https://www.autodl.com/docs/instance_pro_api/
这些是给 agent / 用户挑选 gpu_spec_uuid、image_uuid 用的，避免凭空猜测 ID。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

# --- 附录 1：GPU 型号 → 算力规格 ID（API 中使用的 gpu_spec_uuid） ---
GPU_SPECS: dict[str, str] = {
    "h800": "H800-80G 通用型",
    "v-48g": "4090-48G 通用型",
    "pro6000-p": "PRO6000-96G 性能型",
    "v-32g-p": "4080(S)-32G 性能型",
    "v-48g-350w": "3090-48G 通用型",
    "5090-p": "5090-32G 性能型",
    "4090D": "4090D 通用型",
}

# --- 数据中心（data_center_list 取值） ---
DATA_CENTERS: dict[str, str] = {
    "westDC3": "西北区",
    "beijingDC2": "北京区",
}

# --- 附录 2：部分公共基础镜像 UUID（更多请在控制台私有镜像列表查看或联系客服） ---
PUBLIC_BASE_IMAGES: dict[str, str] = {
    "base-image-12be412037": "PyTorch cuda11.1-cudnn8-devel-ubuntu18.04-py38-torch1.9.0",
    "base-image-u9r24vthlk": "PyTorch cuda11.3-cudnn8-devel-ubuntu20.04-py38-torch1.10.0",
    "base-image-l374uiucui": "PyTorch cuda11.3-cudnn8-devel-ubuntu20.04-py38-torch1.11.0",
    "base-image-l2t43iu6uk": "PyTorch cuda11.8-cudnn8-devel-ubuntu20.04-py38-torch2.0.0",
    "base-image-0gxqmciyth": "TensorFlow cuda11.2-cudnn8-devel-ubuntu18.04-py38-tf2.5.0",
    "base-image-uxeklgirir": "TensorFlow cuda11.2-cudnn8-devel-ubuntu20.04-py38-tf2.9.0",
    "base-image-4bpg0tt88l": "TensorFlow cuda11.4-py38-tf1.15.5",
    "base-image-mbr2n4urrc": "Miniconda cuda11.6-cudnn8-devel-ubuntu20.04-py38",
    "base-image-qkkhitpik5": "Miniconda cuda10.2-cudnn7-devel-ubuntu18.04-py38",
    "base-image-h041hn36yt": "Miniconda cuda11.1-cudnn8-devel-ubuntu18.04-py38",
    "base-image-7bn8iqhkb5": "Miniconda cudagl11.3-cudnn8-devel-ubuntu20.04-py38",
    "base-image-l2843iu23k": "TensorRT cuda11.8-cudnn8-devel-ubuntu20.04-py38-trt8.5.1",
}

# 合法的 run 收尾动作
ON_FINISH_CHOICES = ("keep", "power_off", "release")


@dataclass
class RunSpec:
    """一次「上 GPU 跑一段命令」的完整声明。

    两种来源模式：
      - 新建 AutoDL 实例：填 gpu_spec_uuid / image_uuid / cuda_v_from（三者必填）。
      - 已有实例（AutoDL 或自定义 SSH）：填 target_instance_uuid，跳过 create/wait 步骤。

    两种执行模式：
      - 阻塞（默认）：等待命令结束，返回 exit_code。
      - 非阻塞（detach=True）：nohup 后台提交，立即返回 PID，SSH 随后断开。
    """

    # command 始终必填，置于首位以满足 dataclass 字段顺序约束
    command: str

    # 新建实例时必填；使用 target_instance_uuid 时可省略
    gpu_spec_uuid: str = ""
    image_uuid: str = ""
    cuda_v_from: int = 0

    req_gpu_amount: int = 1
    expand_system_disk_by_gb: int = 0
    data_center_list: Optional[List[str]] = None
    instance_name: Optional[str] = None

    # 数据面
    upload_dir: Optional[str] = None       # 本地目录/文件，运行前上传
    remote_dir: str = "/root/workspace"    # 上传目标 & 默认工作目录
    workdir: Optional[str] = None          # 命令执行目录，默认 = remote_dir
    env: Optional[dict] = None             # 注入环境变量

    # 收尾（新建实例有效；自定义 SSH 实例忽略）
    save_image_name: Optional[str] = None  # 非空则运行后保存镜像（仅 AutoDL 实例）
    on_finish: str = "power_off"           # keep | power_off | release
    wait_running_timeout: float = 600.0    # 等待开机超时（秒）

    # 使用已有实例（AutoDL instance_uuid 或 ssh-xxx 自定义实例）
    target_instance_uuid: Optional[str] = None

    # 非阻塞提交：nohup 后台运行，立即返回 PID
    detach: bool = False
    remote_log_dir: str = "/tmp/p101_logs"  # detach 模式下日志写入的远端目录

    def validate(self) -> None:
        if not self.command.strip():
            raise ValueError("command 不能为空")
        if not self.target_instance_uuid:
            if not self.gpu_spec_uuid:
                raise ValueError("gpu_spec_uuid 不能为空（未指定 target_instance_uuid 时必填）")
            if not self.image_uuid:
                raise ValueError("image_uuid 不能为空（未指定 target_instance_uuid 时必填）")
            if self.cuda_v_from <= 0:
                raise ValueError("cuda_v_from 必须 > 0（未指定 target_instance_uuid 时必填）")
        if not (1 <= self.req_gpu_amount <= 4):
            raise ValueError("req_gpu_amount 取值范围为 1-4")
        if not (0 <= self.expand_system_disk_by_gb <= 500):
            raise ValueError("expand_system_disk_by_gb 取值范围为 0-500 (GB)")
        if self.on_finish not in ON_FINISH_CHOICES:
            raise ValueError(f"on_finish 必须是 {ON_FINISH_CHOICES} 之一")
