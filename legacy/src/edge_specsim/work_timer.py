from __future__ import annotations

import time


class WorkTimer:
    """Time that the server works on its choices, added up over the `with` blocks of one timer, in ms.

    elapsed_ms is real time, and holds the time in which another thread of this process had the interpreter. cpu_ms is
    the processor time of the calling thread alone. Both are for the log only: neither enters the virtual clock or a
    choice."""

    __slots__ = ("elapsed_ms", "cpu_ms", "_start", "_cpu_start")

    def __init__(self) -> None:
        self.elapsed_ms = 0.0
        self.cpu_ms = 0.0

    def __enter__(self) -> WorkTimer:
        self._start = time.perf_counter()
        self._cpu_start = time.thread_time()
        return self

    def __exit__(self, *_: object) -> None:
        self.cpu_ms += (time.thread_time() - self._cpu_start) * 1000.0
        self.elapsed_ms += (time.perf_counter() - self._start) * 1000.0
