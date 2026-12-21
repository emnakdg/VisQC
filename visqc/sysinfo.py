"""Ölçüm raporları için donanım/yazılım bilgisi (hoca: işlemci, çözünürlük ve model belirtilmeli)."""

from __future__ import annotations

import os
import platform
import sys


def cpu_name() -> str:
    try:
        import cpuinfo

        return cpuinfo.get_cpu_info().get("brand_raw") or platform.processor()
    except Exception:
        return platform.processor() or "bilinmiyor"


def system_info(device: str | int = "cpu") -> dict:
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": sys.version.split()[0],
        "cpu": cpu_name(),
        "logical_cores": os.cpu_count(),
        "device": str(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = torch.cuda.is_available()
        if str(device) != "cpu" and torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(int(device))
    except ImportError:
        info["torch"] = None
    try:
        import ultralytics

        info["ultralytics"] = ultralytics.__version__
    except ImportError:
        info["ultralytics"] = None
    return info
