"""GPU readings via nvidia-smi, a thermal guard, and a Windows keep-awake helper."""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time

_FIELDS = ["temperature.gpu", "utilization.gpu", "memory.used", "memory.total", "power.draw", "clocks.sm", "name"]


def read_gpu() -> dict | None:
    """One nvidia-smi sample, or None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={','.join(_FIELDS)}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout.strip().splitlines()[0]
        v = [x.strip() for x in out.split(",")]

        def num(x):
            try:
                return float(x)
            except ValueError:
                return None
        return {"t": time.time(), "temp": num(v[0]), "util": num(v[1]), "mem_used": num(v[2]),
                "mem_total": num(v[3]), "power": num(v[4]), "clock": num(v[5]), "name": v[6]}
    except Exception:
        return None


class ThermalGuard:
    """Pauses work when the GPU reaches `pause_at` deg C and resumes at `resume_at`.

    Call `wait_if_hot()` before each GPU job. Readings are cached for `interval` seconds.
    """

    def __init__(self, pause_at: float = 71, resume_at: float = 64, interval: float = 2.0, on_state=None):
        self.pause_at, self.resume_at, self.interval = pause_at, resume_at, interval
        self.on_state = on_state or (lambda state, sample: None)
        self.last: dict | None = None
        self._last_t = 0.0
        self.pauses = 0
        self.cooling_seconds = 0.0
        self.max_temp = 0.0
        self.state = "running"

    def sample(self, force=False) -> dict | None:
        if force or time.time() - self._last_t >= self.interval:
            s = read_gpu()
            self._last_t = time.time()
            if s:
                self.last = s
                if s["temp"] is not None:
                    self.max_temp = max(self.max_temp, s["temp"])
        return self.last

    def wait_if_hot(self):
        s = self.sample()
        if not s or s["temp"] is None or s["temp"] < self.pause_at:
            return
        self.pauses += 1
        self.state = "cooling"
        t0 = time.time()
        while True:
            self.on_state("cooling", s)
            time.sleep(3)
            s = self.sample(force=True)
            if not s or s["temp"] is None or s["temp"] <= self.resume_at:
                break
        self.cooling_seconds += time.time() - t0
        self.state = "running"
        self.on_state("running", s)


def keep_awake(on: bool = True):
    """Stop Windows from sleeping while this process runs (reverts when the process exits)."""
    if sys.platform != "win32":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)
