from __future__ import annotations

import platform
import resource
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float
    timed_out: bool
    killed_oom: bool


def run_python(
    script: str,
    *,
    wall_timeout_s: float,
    cpu_timeout_s: float,
    memory_mb: int,
    max_output_bytes: int = 1_000_000,
    psutil_poll_ms: int = 250,
    psutil_include_children: bool = False,
) -> SandboxResult:
    """Execute *script* as a subprocess with resource limits and watchdog."""
    import psutil

    memory_bytes = memory_mb * 1024 * 1024
    is_linux = platform.system() == "Linux"

    def preexec() -> None:
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_timeout_s), int(cpu_timeout_s) + 5))
        except (ValueError, resource.error):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
        except (ValueError, resource.error):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        except (ValueError, resource.error):
            pass
        if is_linux:
            try:
                resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
            except (ValueError, resource.error):
                pass
            try:
                resource.setrlimit(resource.RLIMIT_DATA, (memory_bytes, memory_bytes))
            except (ValueError, resource.error):
                pass

    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=preexec,
    )

    killed_oom = False
    timed_out = False
    start = time.monotonic()

    def watchdog() -> None:
        nonlocal killed_oom
        poll_s = psutil_poll_ms / 1000.0
        try:
            ps_proc = psutil.Process(proc.pid)
        except psutil.NoSuchProcess:
            return
        while proc.poll() is None:
            try:
                rss = ps_proc.memory_info().rss
                if psutil_include_children:
                    for child in ps_proc.children(recursive=True):
                        try:
                            rss += child.memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                if rss > memory_bytes:
                    killed_oom = True
                    proc.kill()
                    return
            except psutil.NoSuchProcess:
                return
            time.sleep(poll_s)

    wt = threading.Thread(target=watchdog, daemon=True)
    wt.start()

    try:
        raw_stdout, raw_stderr = proc.communicate(timeout=wall_timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.kill()
        raw_stdout, raw_stderr = proc.communicate()

    elapsed = time.monotonic() - start
    wt.join(timeout=1.0)

    stdout = raw_stdout[:max_output_bytes].decode("utf-8", errors="replace")
    stderr = raw_stderr[:max_output_bytes].decode("utf-8", errors="replace")

    return SandboxResult(
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
        elapsed_s=elapsed,
        timed_out=timed_out,
        killed_oom=killed_oom,
    )
