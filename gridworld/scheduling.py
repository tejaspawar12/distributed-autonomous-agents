"""Scheduling policies: who wins when agents compete for the same cell.

A policy turns the list of agents (in registration order) into a priority
order for one tick. Under the simulation's conservative movement rules,
priority only decides **vertex conflicts** (several agents entering the same
free cell). Every other rejection depends on occupancy alone, not on order.

* FIXED: registration order every tick. Simple, reproducible baseline, but
  biased: the first-registered agent wins every tie, so a low-priority agent
  can lose the same contest again and again (starvation).
* ROUND_ROBIN: the order is rotated by one position per tick, so each agent
  gets top priority once every n ticks. This removes the *systematic* bias,
  but it does NOT guarantee that an agent eventually moves (an agent can
  still be blocked by occupancy) and does NOT prevent deadlock.

Both are pure functions of (agents, tick): same inputs, same order.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum


class SchedulingPolicy(Enum):
    FIXED = "Fixed priority"
    ROUND_ROBIN = "Round robin"


def priority_order(
    agent_ids: Sequence[str], tick: int, policy: SchedulingPolicy
) -> list[str]:
    """Agents from highest to lowest priority for ``tick``.

    ``agent_ids`` must be in a stable order (registration order). O(n).
    """
    ids = list(agent_ids)
    if policy is SchedulingPolicy.FIXED or not ids:
        return ids
    if policy is SchedulingPolicy.ROUND_ROBIN:
        shift = tick % len(ids)
        return ids[shift:] + ids[:shift]
    raise ValueError(f"Unknown policy {policy!r}")
