"""Launch and stop persistent agent worker processes.

Each agent runs in its own OS process created with the 'spawn' start method
(the macOS default): a fresh Python interpreter that imports this package and
calls ``run_agent_worker``. Scripts that use this module need an
``if __name__ == "__main__":`` guard, because 'spawn' re-imports the main
module in every child.

Shutdown is bounded and escalates only when needed:
  1. wait up to ``timeout`` for workers to exit on their own (they exit when
     the server sends SHUTDOWN or closes the connection);
  2. terminate() (SIGTERM) any still running, wait briefly;
  3. kill() (SIGKILL) as a last resort.
Every process is join()ed, so the OS can reap it: no zombies. Workers are also
marked daemon, so they are terminated if the parent exits without stopping them.

Unlike V3's temporary planning pool (``concurrency.py``), these processes are
long-lived: one process = one agent identity for the whole run.
"""

from __future__ import annotations

import multiprocessing
import time
from dataclasses import dataclass

from gridworld.communication.worker import WorkerConfig, run_agent_worker


@dataclass
class ManagedWorker:
    agent_id: str
    process: multiprocessing.process.BaseProcess

    @property
    def pid(self) -> int | None:
        return self.process.pid


class AgentProcessManager:
    def __init__(self) -> None:
        self._ctx = multiprocessing.get_context("spawn")
        self.workers: dict[str, ManagedWorker] = {}
        self.start_s = 0.0
        self.stop_report: dict[str, dict] = {}

    def start(self, configs: list[WorkerConfig]) -> dict[str, int]:
        """Start one process per config. Returns agent id -> PID."""
        t0 = time.perf_counter()
        for cfg in configs:
            if cfg.agent_id in self.workers:
                raise ValueError(f"duplicate worker for {cfg.agent_id}")
            proc = self._ctx.Process(target=run_agent_worker, args=(cfg,),
                                     name=f"agent-{cfg.agent_id}", daemon=True)
            proc.start()
            self.workers[cfg.agent_id] = ManagedWorker(cfg.agent_id, proc)
        self.start_s = time.perf_counter() - t0
        return self.pids()

    def pids(self) -> dict[str, int]:
        return {aid: w.pid for aid, w in self.workers.items()}

    def alive(self) -> dict[str, bool]:
        return {aid: w.process.is_alive() for aid, w in self.workers.items()}

    def stop(self, timeout: float = 3.0) -> dict[str, dict]:
        """Bounded shutdown. Returns per agent: exit code and how it ended."""
        deadline = time.monotonic() + timeout
        report: dict[str, dict] = {}
        for aid, w in self.workers.items():
            w.process.join(max(0.0, deadline - time.monotonic()))
        for aid, w in self.workers.items():
            how = "exited"
            if w.process.is_alive():
                w.process.terminate()
                w.process.join(1.0)
                how = "terminated"
            if w.process.is_alive():
                w.process.kill()
                w.process.join(1.0)
                how = "killed"
            report[aid] = {"pid": w.pid, "exitcode": w.process.exitcode, "how": how}
        self.stop_report = report
        return report

    def __enter__(self) -> AgentProcessManager:
        return self

    def __exit__(self, *exc) -> None:
        self.stop(timeout=1.0)
