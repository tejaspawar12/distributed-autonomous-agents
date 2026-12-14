"""V4 communication benchmark: in-process V3 vs agents as separate processes over TCP.

Usage:
    python benchmark_communication.py                 # 3 repeats for timed scenarios
    python benchmark_communication.py --repeats 5 --max-agents 25

Scenarios (V3 scenario definitions reused unchanged):
  A  basic connectivity            1 agent
  B  independent agents            8 agents, open grid
  C  shared intersection           2 agents (+ four-way variant), both policies
  D  head-on corridor              2 agents (V3 deadlock must still be reported)
  E  dynamic environment           wall appears at tick 4 -> resync + replanning
  F  agent disconnection           FAULT INJECTION: one agent process crashes
  G  delayed response              FAULT INJECTION: one agent answers late once
  H  malformed / duplicate input   controlled raw test client
  I  scaling                       1..50 persistent agent processes

Fault-injection runs (F, G) are reported separately and excluded from
performance figures. Requires the __main__ guard (macOS 'spawn').
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import sys
import sysconfig

from gridworld.communication.evaluation import run_networked_scenario, run_protocol_probe
from gridworld.multi_agent_evaluation import (
    scenario_dynamic_obstacle,
    scenario_four_way_intersection,
    scenario_head_on,
    scenario_independent,
    scenario_intersection,
    scenario_one_way_bottleneck,
    scenario_random,
)
from gridworld.scheduling import SchedulingPolicy

FIXED, RR = SchedulingPolicy.FIXED, SchedulingPolicy.ROUND_ROBIN


def med(values):
    return statistics.median(values) if values else 0.0


def repeated(scenario, policy, repeats, **kw):
    runs = [run_networked_scenario(scenario, policy, **kw) for _ in range(repeats)]
    keys = {(r.outcome, r.ticks, r.trace) for r in runs}
    if len(keys) != 1:
        raise RuntimeError(f"{scenario.name}: outcomes differ across repeats")
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent communication benchmark.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-agents", type=int, default=50)
    args = parser.parse_args()
    R = args.repeats
    gil = "free-threaded" if sysconfig.get_config_var("Py_GIL_DISABLED") else "standard (GIL)"
    cpu = os.popen("sysctl -n machdep.cpu.brand_string 2>/dev/null").read().strip() or platform.processor()
    print(f"{cpu}, {os.cpu_count()} logical CPUs; Python {platform.python_version()} [{gil}]; "
          f"{platform.platform()}; TCP over 127.0.0.1; start method spawn; median of {R} repeats\n")

    # ---- A-E: correctness + V3 vs V4 ------------------------------------------
    print("## A–E: correctness and in-process V3 vs networked V4\n")
    print("| Scenario | Policy | Outcome (V4 / V3) | Ticks | Trace = V3 | PIDs verified | Violations "
          "| Startup ms | Planning ms (V4 wall / agents' compute) | V3 planning ms "
          "| Tick ms V4 median/p95 | Tick ms V3 median | Tick RTT ms median/p95 | Msgs | Bytes | Shutdown ms |")
    print("|---|---|---|---:|---|---|---:|---:|---|---:|---|---:|---|---:|---:|---:|")
    suite = [(scenario_independent(1, 20), FIXED), (scenario_independent(8), FIXED),
             (scenario_intersection(), FIXED), (scenario_intersection(), RR),
             (scenario_four_way_intersection(), FIXED), (scenario_four_way_intersection(), RR),
             (scenario_head_on(), FIXED), (scenario_dynamic_obstacle(), FIXED)]
    all_violations = 0
    for scenario, policy in suite:
        runs = repeated(scenario, policy, R)
        r = runs[0]
        all_violations += sum(x.violations for x in runs)
        tm = lambda k: med([x.timings[k] for x in runs])
        cm = lambda k: med([x.comm[k] for x in runs])
        print(f"| {scenario.name} | {policy.value} | {r.outcome} / {r.v3['outcome']} | {r.ticks} | "
              f"{'yes' if all(x.trace_matches_v3 for x in runs) else 'NO'} | "
              f"{'yes' if all(x.registered_pids_match for x in runs) else 'NO'} | {r.violations} | "
              f"{tm('startup_s') * 1000:.0f} | {tm('planning_s') * 1000:.2f} / {tm('agent_plan_ms'):.2f} | "
              f"{med([x.v3['planning_ms'] for x in runs]):.2f} | "
              f"{tm('tick_ms_median'):.3f} / {tm('tick_ms_p95'):.3f} | "
              f"{med([x.v3['tick_ms_median'] for x in runs]):.4f} | "
              f"{cm('tick_rtt_ms_median'):.3f} / {cm('tick_rtt_ms_p95'):.3f} | "
              f"{r.comm['messages_sent'] + r.comm['messages_received']} | "
              f"{r.comm['bytes_sent'] + r.comm['bytes_received']:,} | {tm('shutdown_s') * 1000:.0f} |")

    # ---- B in detail: where does a networked tick's time go? ------------------
    runs = repeated(scenario_independent(8), FIXED, R)
    b = runs[0]
    print("\n## B (8 agents): time breakdown, median of repeats\n")
    print("| Phase | ms |\n|---|---:|")
    for key, label in [("spawn_s", "spawn processes (start() calls)"),
                       ("startup_s", "spawn -> all registered (interpreter start, imports, connect, REGISTER)"),
                       ("sync_s", "initial snapshot serialise + send (server side)"),
                       ("planning_s", "planning phase wall (request -> all results)"),
                       ("collect_s", "all ticks: proposal collection"),
                       ("resolve_s", "all ticks: V3 conflict resolution (Simulation.tick)"),
                       ("results_s", "all ticks: sending TICK_RESULTs"),
                       ("ticks_wall_s", "all ticks: total wall"),
                       ("shutdown_s", "shutdown (SHUTDOWN, close, join workers)")]:
        print(f"| {label} | {med([x.timings[key] for x in runs]) * 1000:.2f} |")
    print(f"| JSON encode, server total | {med([x.comm['encode_ms'] for x in runs]):.2f} |")
    print(f"| JSON decode, server total | {med([x.comm['decode_ms'] for x in runs]):.2f} |")
    print(f"| V3 in-process: whole run (plan + all ticks) | {med([x.v3['wall_s'] for x in runs]) * 1000:.2f} |")
    print(f"\nMessages: {b.comm['messages_sent']} sent / {b.comm['messages_received']} received; "
          f"bytes {b.comm['bytes_sent']:,} / {b.comm['bytes_received']:,}; by type sent {b.comm['sent_by_type']}")

    # ---- Agent messages (informational, routed by the server) -----------------
    r = run_networked_scenario(scenario_independent(4), FIXED, inform_peers=True)
    print(f"\nInformational AGENT_MESSAGEs (each agent -> next agent after every tick): "
          f"{r.comm['agent_messages_routed']} routed; outcome {r.outcome}; trace = V3: {r.trace_matches_v3}")

    # ---- F, G: fault injection -------------------------------------------------
    print("\n## F, G: fault injection (excluded from performance figures)\n")
    f = run_networked_scenario(scenario_one_way_bottleneck(5), FIXED, faults={"A3": {"crash_at_tick": 4}})
    a3 = f.exit_report.get("A3", {})
    print(f"F disconnection: A3 (pid {a3.get('pid')}) crashed at tick 4, exit code {a3.get('exitcode')}. "
          f"Outcome {f.outcome}, arrived {f.arrived}/{f.agents}, ticks {f.ticks}, violations {f.violations}, "
          f"missed proposals {f.missed_proposals}. V3 (no crash): {f.v3['outcome']} in {f.v3['ticks']} ticks.")
    g = run_networked_scenario(scenario_independent(3), FIXED, proposal_timeout=0.2,
                               faults={"A2": {"delay_at_tick": 3, "delay_seconds": 0.6}})
    print(f"G delayed response: A2 slept 0.6 s at tick 3 (deadline 0.2 s). Outcome {g.outcome}, "
          f"makespan {g.makespan} (V3: {g.v3['ticks']}), timeouts {g.comm['timeouts']}, "
          f"rejected {g.comm['rejected']}, violations {g.violations}.")
    all_violations += f.violations + g.violations

    # ---- H: protocol probe -----------------------------------------------------
    print("\n## H: malformed, unauthorized, stale, late and duplicate messages\n")
    probe = run_protocol_probe(scenario_independent(2))
    for key in ("rejected", "raw_moved_once", "raw_steps_taken", "raw_disconnected",
                "raw_cell_still_occupied", "server_still_serving", "violations"):
        print(f"- {key}: {probe[key]}")
    all_violations += probe["violations"]

    # ---- I: scaling -------------------------------------------------------------
    print("\n## I: scaling persistent agent processes (V3 scenario F layouts, 64x64, seed 1)\n")
    print("| Agent processes | Outcome | Trace = V3 | Startup ms | Planning ms | Tick ms median/p95 "
          "| V3 tick ms median | Tick RTT ms median/p95 | Msgs/s | Worker RSS MB (median / total) "
          "| Server max RSS MB | Server CPU s | Workers CPU s | Shutdown ms | Clean exits |")
    print("|---:|---|---|---:|---:|---|---:|---|---:|---|---:|---:|---:|---:|---|")
    for n in [n for n in (1, 2, 5, 10, 25, 50) if n <= args.max_agents]:
        runs = repeated(scenario_random(n, 64, seed=1), FIXED, R)
        r = runs[0]
        all_violations += sum(x.violations for x in runs)
        tm = lambda k: med([x.timings[k] for x in runs])
        clean = all(v["how"] == "exited" and v["exitcode"] == 0 for x in runs for v in x.exit_report.values())
        print(f"| {n} | {r.outcome} | {'yes' if all(x.trace_matches_v3 for x in runs) else 'NO'} | "
              f"{tm('startup_s') * 1000:.0f} | {tm('planning_s') * 1000:.2f} | "
              f"{tm('tick_ms_median'):.3f} / {tm('tick_ms_p95'):.3f} | "
              f"{med([x.v3['tick_ms_median'] for x in runs]):.4f} | "
              f"{med([x.comm['tick_rtt_ms_median'] for x in runs]):.3f} / "
              f"{med([x.comm['tick_rtt_ms_p95'] for x in runs]):.3f} | "
              f"{med([x.comm['messages_per_s'] for x in runs]):,.0f} | "
              f"{med([x.resources['worker_rss_mb_median'] for x in runs]):.1f} / "
              f"{med([x.resources['worker_rss_mb_total'] for x in runs]):.0f} | "
              f"{max(x.resources['server_maxrss_mb'] for x in runs):.0f} | "
              f"{med([x.resources['server_cpu_s'] for x in runs]):.2f} | "
              f"{med([x.resources['workers_cpu_s'] for x in runs]):.2f} | "
              f"{tm('shutdown_s') * 1000:.0f} | {'yes' if clean else 'NO'} |")

    print(f"\nCommitted collision violations across all runs: {all_violations}")
    if all_violations:
        sys.exit(1)


if __name__ == "__main__":  # required: 'spawn' re-imports this module in every worker
    main()
