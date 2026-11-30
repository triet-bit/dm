"""Linux process-tree resource monitoring without an optional process library."""

from __future__ import annotations

import os
import threading
from pathlib import Path


class ProcessTreePeak:
    """Sample aggregate RSS for a process and any descendants through /proc."""

    def __init__(self, root_pid: int | None = None, interval_seconds: float = 0.25) -> None:
        self.root_pid = root_pid or os.getpid()
        self.interval_seconds = interval_seconds
        self.peak_rss_bytes = 0
        self.peak_process_count = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start background RSS sampling."""
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, int | float]:
        """Stop sampling and return the maximum observed process-tree RSS."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._sample()
        return {
            "peak_process_tree_rss_bytes": self.peak_rss_bytes,
            "peak_process_tree_rss_gib": self.peak_rss_bytes / (1024**3),
            "peak_process_count": self.peak_process_count,
            "sampling_interval_seconds": self.interval_seconds,
        }

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def _sample(self) -> None:
        """Read current parent IDs and RSS, then sum over descendants of root_pid."""
        parents: dict[int, int] = {}
        rss: dict[int, int] = {}
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                pid = int(entry.name)
                parent = 0
                memory = 0
                for line in (entry / "status").read_text(encoding="utf-8").splitlines():
                    if line.startswith("PPid:"):
                        parent = int(line.split()[1])
                    elif line.startswith("VmRSS:"):
                        memory = int(line.split()[1]) * 1024
                parents[pid] = parent
                rss[pid] = memory
            except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError):
                continue
        descendants = {self.root_pid}
        while True:
            old_size = len(descendants)
            descendants.update(pid for pid, parent in parents.items() if parent in descendants)
            if len(descendants) == old_size:
                break
        self.peak_process_count = max(self.peak_process_count, len(descendants))
        self.peak_rss_bytes = max(
            self.peak_rss_bytes, sum(rss.get(pid, 0) for pid in descendants)
        )
