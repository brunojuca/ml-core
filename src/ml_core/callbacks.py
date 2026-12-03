"""Rank-0-only offline system metrics callback (CPU, RAM, NVIDIA/AMD GPU)."""

from __future__ import annotations

import csv
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import psutil
import torch
from lightning import Callback


def _sample_gpu_metrics() -> dict[str, float]:
    """Sample node-local GPU utilization & memory (supports NVIDIA pynvml and AMD rocm-smi)."""
    metrics: dict[str, float] = {}
    if not torch.cuda.is_available():
        return metrics

    try:
        import pynvml

        pynvml.nvmlInit()
        for i in range(pynvml.nvmlDeviceGetCount()):
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            metrics[f"gpu_{i}_utilization_pct"] = float(util.gpu)
            metrics[f"gpu_{i}_memory_used_gb"] = float(mem.used) / (1024**3)
            metrics[f"gpu_{i}_memory_pct"] = 100.0 * float(mem.used) / max(float(mem.total), 1.0)
        return metrics
    except Exception:
        pass

    if shutil.which("rocm-smi"):
        try:
            out = subprocess.check_output(
                ["rocm-smi", "--showuse", "--csv"], text=True, stderr=subprocess.DEVNULL, timeout=2
            )
            for idx, line in enumerate(out.strip().splitlines()[1:]):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[1].replace(".", "", 1).isdigit():
                    metrics[f"gpu_{idx}_utilization_pct"] = float(parts[1])
        except Exception:
            pass

    for i in range(torch.cuda.device_count()):
        metrics[f"gpu_{i}_torch_mem_alloc_gb"] = torch.cuda.memory_allocated(i) / (1024**3)
        metrics[f"gpu_{i}_torch_mem_reserved_gb"] = torch.cuda.memory_reserved(i) / (1024**3)
    return metrics


class SystemMetricsCallback(Callback):
    """Logs rank-0 CPU, RAM, and GPU utilization/memory to ``system_metrics.csv``."""

    def __init__(self, out_csv: Path, every_n_epochs: int = 1):
        self.out_csv = Path(out_csv)
        self.every_n_epochs = max(1, int(every_n_epochs))
        self._fieldnames: list[str] | None = None

    def _record(self, trainer) -> None:
        if not trainer.is_global_zero:
            return
        mem = psutil.virtual_memory()
        row: dict[str, Any] = {
            "timestamp_ms": int(time.time() * 1000),
            "step": int(trainer.global_step),
            "epoch": int(trainer.current_epoch),
            "cpu_utilization_pct": float(psutil.cpu_percent(interval=None)),
            "ram_used_gb": float(mem.used) / (1024**3),
            "ram_pct": float(mem.percent),
        }
        row.update(_sample_gpu_metrics())

        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = not self.out_csv.exists()
        if self._fieldnames is None:
            self._fieldnames = list(row.keys())
        with open(self.out_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def on_train_start(self, trainer, pl_module) -> None:
        psutil.cpu_percent(interval=None)
        self._record(trainer)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        if trainer.current_epoch % self.every_n_epochs == 0:
            self._record(trainer)

    def on_fit_end(self, trainer, pl_module) -> None:
        self._record(trainer)
