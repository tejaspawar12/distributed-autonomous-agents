"""Communication observability: structured events, counters and latencies.

Only the server's owner thread writes to ``CommMetrics`` (single writer), so
no locking is needed. The UI reads the bounded ``recent`` buffer.

Metric definitions
------------------
messages_sent/received   application messages (frames) sent / received
bytes_sent/received      frame bytes incl. the 4-byte length header
rejected[reason]         received messages that were refused, by reason:
                         invalid (protocol), unauthorized, duplicate, stale_tick,
                         stale_version, late, unknown_agent, bad_plan, ...
timeouts                 agents that sent no proposal before a tick's deadline
latency_ms[kind]         round trip measured by the server with
                         time.monotonic(): request sent -> matching reply
                         received. It includes the agent's processing time
                         (e.g. planning for "plan"); it is NOT one-way latency.
encode_s / decode_s      cumulative JSON+framing time on the server
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass

from gridworld.communication.protocol import Message
from gridworld.multi_agent_evaluation import percentile  # nearest-rank (V3, tested)


@dataclass(frozen=True)
class CommEvent:
    t: float  # time.monotonic() seconds
    direction: str  # "in" | "out"
    sender: str
    recipient: str
    message_type: str
    message_id: str
    tick_id: int | None
    environment_version: int | None
    size: int
    outcome: str  # "ok" | "rejected" | "error"
    reason: str | None = None

    def line(self) -> str:
        arrow = f"{self.sender} -> {self.recipient}"
        tick = f" t{self.tick_id}" if self.tick_id is not None else ""
        extra = f" [{self.outcome}: {self.reason}]" if self.outcome != "ok" else ""
        return f"{arrow}: {self.message_type}{tick}{extra}"


class CommMetrics:
    def __init__(self, recent_size: int = 200, log_path: str | None = None,
                 keep_all: bool = False) -> None:
        self.messages_sent = 0
        self.messages_received = 0
        self.bytes_sent = 0
        self.bytes_received = 0
        self.sent_by_type: Counter[str] = Counter()
        self.received_by_type: Counter[str] = Counter()
        self.rejected: Counter[str] = Counter()
        self.timeouts = 0
        self.encode_s = 0.0
        self.decode_s = 0.0
        self.latency_ms: dict[str, list[float]] = {}
        self.recent: deque[CommEvent] = deque(maxlen=recent_size)
        self.all_events: list[CommEvent] | None = [] if keep_all else None
        self._log = open(log_path, "a", encoding="utf-8") if log_path else None

    def record(self, direction: str, message: Message, size: int, outcome: str = "ok",
               reason: str | None = None) -> CommEvent:
        event = CommEvent(
            t=time.monotonic(), direction=direction, sender=message.sender_id,
            recipient=message.recipient_id, message_type=message.message_type.value,
            message_id=message.message_id, tick_id=message.tick_id,
            environment_version=message.environment_version, size=size,
            outcome=outcome, reason=reason,
        )
        if direction == "out":
            self.messages_sent += 1
            self.bytes_sent += size
            self.sent_by_type[event.message_type] += 1
        else:
            self.messages_received += 1
            self.bytes_received += size
            self.received_by_type[event.message_type] += 1
            if outcome != "ok":
                self.rejected[reason or "unknown"] += 1
        self._store(event)
        return event

    def record_invalid(self, sender: str, size: int, code: str) -> None:
        """A frame that could not be decoded into a valid message."""
        self.messages_received += 1
        self.bytes_received += size
        self.rejected["invalid"] += 1
        self._store(CommEvent(time.monotonic(), "in", sender, "SERVER", "?", "?", None, None,
                              size, "rejected", f"invalid: {code}"))

    def _store(self, event: CommEvent) -> None:
        self.recent.append(event)
        if self.all_events is not None:
            self.all_events.append(event)
        if self._log is not None:
            self._log.write(json.dumps(asdict(event)) + "\n")

    def add_latency(self, kind: str, ms: float) -> None:
        self.latency_ms.setdefault(kind, []).append(ms)

    def latency_summary(self, kind: str) -> tuple[int, float, float]:
        values = self.latency_ms.get(kind, [])
        if not values:
            return 0, 0.0, 0.0
        return len(values), statistics.median(values), percentile(values, 95)

    def close(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None
