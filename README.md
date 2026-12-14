# Distributed Autonomous Intelligence System

Domain: Edge Intelligence. A long-term project building toward distributed
autonomous agents. Each version adds one capability on top of a tested core.

| Version | Status | Capability |
|---|---|---|
| V1 — Virtual Environment Engine | **done** (`v1.0.0`) | Editable 2D grid world: obstacles, start, goal, validation, stats |
| V2 — Single Autonomous Agent | **done** (`v2.0.0`) | One agent planning with BFS / Dijkstra / A*, executing step by step; benchmark suite |
| V3 — Multi-Agent Simulation | **done** (`v3.0.0`) | Many agents, a deterministic tick-based simulation engine, collision prevention, scheduling, multi-agent benchmarks, separate concurrency experiment |
| V4 — Agent Communication System | **done** (`v4.0.0`; `v4.0.1` fixes outcome reporting) | Agents as separate OS processes talking to an authoritative server over TCP (localhost) with a validated JSON protocol; failure handling; communication benchmarks |
| V5+ | planned | See [Roadmap](#roadmap). Nothing below that heading is implemented. |

Learning backlog (concepts per version, with experiments): [`docs/LEARNING_BACKLOG.md`](docs/LEARNING_BACKLOG.md).

> **V4 is still a single-machine system.** Agents are real, isolated processes
> that communicate only through messages, but they all run on one computer
> under one central server. Multi-machine deployment is V5.

---

## What V4 adds: agents as communicating processes

V4 moves agents out of the simulator's memory and into **separate operating-system
processes** that talk to an **authoritative server** over **TCP on 127.0.0.1**.

| | V3 | V4 (this version) | V5 (planned) |
|---|---|---|---|
| Where agents live | Python objects in one process | one OS process per agent, own PID and memory | processes on different physical machines |
| How they interact | direct method calls on shared objects | explicit JSON messages over TCP (loopback) | messages over a real network |
| Shared memory | yes | **none**: each agent rebuilds the map from a snapshot | none |
| Failure modes | none (one process) | crashed/slow/disconnected agents, malformed/late/duplicate messages | plus network partitions, clock skew, security |
| Who decides moves | the `Simulation` | still the `Simulation`, inside the server | to be designed |

V4 is **not** a distributed system: everything runs on one machine, there is a
single central server, and there is no consensus or decentralised state.
Communication does **not** solve deadlocks: the head-on and four-way scenarios
end STUCK exactly as in V3.

**Implemented**
- `examples/tcp_server.py` / `tcp_client.py`: a 60-line, two-process TCP
  example with length-prefixed JSON, for study.
- A versioned, length-prefixed JSON **protocol** with strict validation
  (`gridworld/communication/protocol.py`).
- A threaded **TCP transport** with a single-owner inbox queue
  (`transport.py`).
- An **authoritative server** wrapping the V3 `Simulation` (`server.py`).
- **Agent worker processes** that plan locally with the V2 algorithms
  (`worker.py`).
- A **process manager** with bounded, escalating shutdown
  (`process_manager.py`).
- Structured **communication metrics** and a bounded event log (`metrics.py`).
- A **communication benchmark** (`benchmark_communication.py`, scenarios A–I).
- A **networked UI mode** (`python main.py --networked`).

### Architecture

```
  ┌──────────────── one machine, loopback only (127.0.0.1) ────────────────────┐
  │                                                                            │
  │  agent process A1 (pid …)        ┌──────── server process ─────────────┐   │
  │  ┌──────────────────────┐  TCP   │ accept thread                        │   │
  │  │ worker.py            │◄──────►│ reader thread per connection ──┐     │   │
  │  │  local GridEnvironment│ JSON   │   (decode + validate only)     │     │   │
  │  │  local Agent (V2/V3) │ frames │                                ▼     │   │
  │  │  plans with BFS/A*…  │        │                   inbox: queue.Queue │   │
  │  └──────────────────────┘        │                                │     │   │
  │  agent process A2 … An  ◄───────►│ owner thread (benchmark or UI loop):  │   │
  │                                  │   SimulationServer ─► V3 Simulation   │   │
  │                                  │   (only writer of positions/env;     │   │
  │                                  │    only sender on sockets)           │   │
  │                                  └──────────────────────────────────────┘   │
  │  AgentProcessManager (in the server process) spawns / stops agent processes │
  └────────────────────────────────────────────────────────────────────────────┘
```

| Module | Responsibility |
|---|---|
| `communication/protocol.py` | framing, envelope, message types, per-type validation (no networking) |
| `communication/transport.py` | sockets, accept/reader threads, inbox queue, bounded sends |
| `communication/server.py` | registration, identity, snapshots, planning and tick phases, proposal validation, routing, heartbeats |
| `communication/worker.py` | one agent: local snapshot, local planning, proposals, applying committed results |
| `communication/process_manager.py` | spawn, PID tracking, bounded shutdown (exit → terminate → kill), reaping |
| `communication/metrics.py` | counters, latencies, bounded recent-event buffer, optional JSONL log |
| `communication/evaluation.py` | networked scenario runner, V3 comparison, protocol probe |
| `network_app.py` | networked Pygame mode |
| `simulation.py` (V3, extended) | `tick(participants=...)`: agents that did not reply stay put |

**Why threads and a queue, not asyncio.** The V3 engine and the Pygame loop
are synchronous. A reader thread per connection plus one inbox queue keeps
every network detail away from the simulation: exactly one owner thread
changes state and sends, so no locks are needed around the simulation.
asyncio would scale to many more connections but would push async code
through the server and complicate the UI loop. For tens of localhost
connections, threads are the simpler reliable choice.

### Protocol

Four separate layers:
- **TCP (transport):** a reliable, ordered stream of *bytes*. It does not
  preserve message boundaries.
- **Framing:** each message is a 4-byte big-endian length followed by that
  many bytes. `FrameDecoder` handles partial headers, partial payloads and
  several messages in one read.
- **JSON (serialisation):** data only. Never pickle, so decoding can't
  execute code.
- **Application protocol:** the envelope and message rules below (version 1;
  maximum message size 1 MiB, enforced as soon as the length header arrives).

Envelope, on every message: `protocol_version`, `message_id` (`<sender>-<n>`),
`message_type`, `sender_id`, `recipient_id`, `tick_id`, `environment_version`,
`correlation_id` (the id of the message being answered) and `payload`. Unknown
fields, unknown types, other versions, malformed ids and coordinates, invalid
UTF-8 and invalid JSON are all rejected.

| Message | From → to | Payload | Reply / effect |
|---|---|---|---|
| `REGISTER` | agent → server | `pid`, `algorithm` | `REGISTER_ACK` + `ENVIRONMENT_SNAPSHOT`, or `ERROR` and close (unknown id, already connected) |
| `ENVIRONMENT_SNAPSHOT` | server → agent | `rows`, `cols`, `obstacles`, `position`, `goal`, `algorithm` (+ `environment_version`) | the agent rebuilds its private map |
| `PLAN_REQUEST` | server → agent | — (+ version) | `PLAN_RESULT` |
| `PLAN_RESULT` | agent → server | `found`, `path`, `planning_ms`, `nodes_explored` | server validates the path and adopts it; `ERROR` if stale or invalid |
| `TICK_REQUEST` | server → agent | — (+ `tick_id`, version) | `MOVE_PROPOSAL` before the deadline |
| `MOVE_PROPOSAL` | agent → server | `target` (next cell or null) | collected; `ERROR` if late, stale, duplicate or not the declared plan |
| `TICK_RESULT` | server → agent | `outcome` (MOVED / REJECTED / NO_PROPOSAL / IDLE), authoritative `position`, `reason`, `state` | the agent updates local state from it |
| `AGENT_MESSAGE` | agent → server → agent | `kind` (position / destination / intention / status), small `data` | routed, sender preserved; recipient replies `MESSAGE_ACK`. Informational only. |
| `HEARTBEAT` / `HEARTBEAT_ACK` | server ↔ agent | `seq` | liveness |
| `SHUTDOWN` / `DISCONNECT` | server → agent / agent → server | `reason` | close |
| `ERROR` | either | `code`, `detail` | — |

`ASSIGN_GOAL` and `STATE_UPDATE` from the original sketch were not needed: the
goal travels in the snapshot, and each agent's authoritative position travels
in its `TICK_RESULT`.

**Actual messages** from one movement, captured from a live exchange (the
`correlation_id` chain lets you trace it end to end):

```
A1 -> SERVER  {"protocol_version":1,"message_id":"A1-1","message_type":"REGISTER","sender_id":"A1","recipient_id":"SERVER","tick_id":null,"environment_version":null,"correlation_id":null,"payload":{"pid":4242,"algorithm":"A*"}}
SERVER -> A1  {..."message_id":"SERVER-1","message_type":"REGISTER_ACK",..."correlation_id":"A1-1","payload":{"server_pid":28289,"tick":0}}
SERVER -> A1  {..."message_id":"SERVER-2","message_type":"ENVIRONMENT_SNAPSHOT",..."environment_version":0,...,"payload":{"rows":5,"cols":5,"obstacles":[],"position":[0,0],"goal":[0,4],"algorithm":"A*"}}
SERVER -> A1  {..."message_id":"SERVER-3","message_type":"PLAN_REQUEST",..."environment_version":0,...,"payload":{}}
A1 -> SERVER  {..."message_id":"A1-2","message_type":"PLAN_RESULT",..."environment_version":0,"correlation_id":"SERVER-3","payload":{"found":true,"path":[[0,0],[0,1],[0,2],[0,3],[0,4]],"planning_ms":0.031,"nodes_explored":5}}
SERVER -> A1  {..."message_id":"SERVER-4","message_type":"TICK_REQUEST",..."tick_id":1,"environment_version":0,...}
A1 -> SERVER  {..."message_id":"A1-3","message_type":"MOVE_PROPOSAL",..."tick_id":1,"environment_version":0,"correlation_id":"SERVER-4","payload":{"target":[0,1]}}
SERVER -> A1  {..."message_id":"SERVER-6","message_type":"TICK_RESULT",..."tick_id":1,"environment_version":0,"correlation_id":"A1-3","payload":{"outcome":"MOVED","position":[0,1],"reason":null,"state":"Moving"}}
```

Each frame is about 190–290 bytes on the wire. A 100×100 snapshot is about
100 kB, so far below the 1 MiB limit.

### Sequence: start-up and one tick

```
 agent process                    server (owner thread)              V3 Simulation
     │── TCP connect ───────────────►│
     │── REGISTER (pid) ────────────►│ identity check (known id, not already connected)
     │◄── REGISTER_ACK ──────────────│
     │◄── ENVIRONMENT_SNAPSHOT (v) ──│
     │◄── PLAN_REQUEST (v) ──────────│
     │  plan locally (BFS/Dijkstra/A*)
     │── PLAN_RESULT (path, v) ─────►│ is_valid_path? adopt_plan(path, v) ──► server-side Agent READY
     │◄── TICK_REQUEST (t, v) ───────│ (only to connected agents with a valid plan)
     │── MOVE_PROPOSAL (t, v, cell) ►│ checks: open tick? same version? first proposal?
     │                               │         = next cell of the declared plan?
     │                               │ deadline or all replies in
     │                               │── tick(participants) ───────────────►│ V3 rules, policy order
     │                               │◄─ moves / rejections ────────────────│ invariants checked
     │◄── TICK_RESULT (outcome, pos)─│
     │  local position := authoritative position
```

### Ownership, synchronization and the networked tick

- **Authoritative state:** only the server's owner thread changes positions
  (inside `Simulation.tick`) or the environment (`server.add_obstacle`, which
  uses V3's reserved-cell checks). Agents cannot edit the world.
- **Three separate clocks:**
  - `environment_version` changes on every map edit;
  - `tick_id` is the simulation step;
  - the agent's local state is a copy that is only ever replaced from server
    messages.
- **Environment changes:** the server sends a fresh full snapshot to every
  connected agent. Plans tied to the old version become invalid, so the next
  tick invalidates them before anyone moves, and replies with the old version
  are rejected. Agents then replan on request. Full snapshots were chosen over
  deltas for correctness; they cost about 0.4 ms for 8 agents.
- **Proposals are requests.** An agent's local position advances only when a
  `TICK_RESULT` says `MOVED`. A mismatch is resolved in the server's favour.
- **Arrival order cannot change outcomes.** The set of agents whose valid
  proposals arrived before the deadline is passed to `Simulation.tick`, which
  resolves conflicts in registration order and by scheduling policy. If every
  agent answers in time, the move trace is identical to the in-process V3 run.
  The benchmark and tests verify this for every scenario.
- **Non-determinism is confined to timing.** Whether a reply misses the
  deadline depends on the network and scheduler. Once the set of valid
  proposals is fixed, resolution is deterministic.

### Failure handling

| Situation | Detected by | Behaviour |
|---|---|---|
| Agent process crashes or disconnects | reader thread sees EOF/reset | marked `disconnected`; plan dropped; **keeps occupying its last cell** (others are refused entry); no more requests |
| Agent replies late | tick deadline (`proposal_timeout`) | stays put that tick (`NO_PROPOSAL`); the late proposal is rejected as `late` and never applied to a later tick |
| Duplicate message | per-connection set of recent `message_id`s, plus one proposal per agent per tick | refused (`duplicate`) |
| Stale message | `tick_id` / `environment_version` mismatch | refused (`late`, `stale_tick`, `stale_version`) |
| Proposal off the declared plan | compared with the server's copy of the plan | refused (`plan_mismatch`) |
| Invalid path in `PLAN_RESULT` | `is_valid_path` | refused (`bad_plan`) |
| Malformed frame or JSON | `decode` | `ERROR` reply; connection kept (if the framing is intact) |
| Oversized length header | `FrameDecoder` | that connection only is closed |
| Impersonation / server-only type | identity bound at `REGISTER` | refused (`unauthorized`) |
| Message to another agent | `AGENT_MESSAGE` routing | `unknown_recipient` if the id does not exist; `recipient_unavailable` if it exists but is not connected |
| Server shutdown | — | `SHUTDOWN` to every agent, sockets closed, workers joined; terminate/kill only after a bounded wait |
| Server killed abruptly | agents see their socket close | agents exit by themselves (verified: 0 processes left) |
| Reconnection | `REGISTER` from a disconnected id | accepted; fresh snapshot with the **authoritative** position; old plan dropped |

- **How the UIs report the end of a run (since v4.0.1).** The *lifecycle*
  status (`Running` / `Stuck` / `Completed`, where `Completed` only means "no
  agent holds a plan any more") is kept separate from the *task outcome*
  (`summarize_outcome` in `simulation.py`). The panel and messages say **All
  arrived** only when every agent reached its goal. Otherwise they say
  **Finished incomplete**, with the reason for each agent that didn't arrive:
  unreachable, disconnected, waiting for a plan, or no goal. Agents that
  disconnect before reaching their goals are not counted as arrived. Agents
  that already reached their goals retain their successful arrival status.
- **Disconnected** means no connection; the agent still occupies its cell.
- **Unreachable** means no path exists on the static map.
- **Deadlocked/STUCK** means agents are connected and have plans but
  nobody can move.

**Heartbeats:** every 1 s (configurable) the server sends `HEARTBEAT`, and
each agent's health is responsive, unresponsive (no `HEARTBEAT_ACK` within the
timeout) or disconnected. A timeout is evidence, not proof: the process may be
alive but busy, as the delayed-response test shows.

**Not claimed:** exactly-once delivery (TCP delivers bytes reliably per
connection; duplicates are filtered, but lost connections lose in-flight
messages), fault tolerance of the server itself (a single point of failure),
or recovery of a crashed agent's navigation.

### Security (local research defaults, not production)

- The server binds to `127.0.0.1` only. Firewalls stay untouched.
- Every message is validated. Sizes are capped. There is no pickle, no `eval`
  and no code execution.
- Each connection is bound to one registered identity: no impersonation, no
  duplicate identities, and no server-only message types from agents.
- **Out of scope:** authentication (any local process can claim a free agent
  id), encryption (TLS), and remote access. These belong to V5, with real
  authorization.

### Networked mode controls (`python main.py --networked`, or `M` twice)

| Key | Action |
|---|---|
| `4`–`9` | load a scenario: starts one process per agent |
| `P` / `Shift+P` | `PLAN_REQUEST` to all / the selected agent |
| `Space` / `N` | run / one networked tick |
| `K` | kill the selected agent's process (live disconnection demo) |
| `1` + click/drag, `G`, `C`, arrows | authoritative edits; every agent gets a new snapshot |
| `3` + click | new goal for the selected agent (new snapshot) |
| `A`, `S`, `-` `=`, `V`, `X` | algorithm, policy, tick rate, paths, reset (as in V3) |
| `M` / `Esc` | single-agent mode / quit (all agent processes are stopped) |

The panel shows:
- **Server:** PID, address, connected / unresponsive / disconnected agents,
  messages and bytes in each direction, rejections, timeouts, tick,
  environment version and median tick round trip.
- **Selected agent:** PID, health, authoritative position, goal, algorithm,
  last message sent and received, last round trip and heartbeat age.
- **Message log:** the last 9 messages, from a bounded 200-event buffer.

Grey agents are disconnected; a purple ring means unresponsive.

### Commands

```bash
python examples/tcp_server.py        # terminal 1
python examples/tcp_client.py        # terminal 2

python main.py --networked           # networked UI (server + agent processes)
python benchmark_communication.py    # A–I, ~25 s; --repeats 5 --max-agents 25
python -m unittest discover -s tests -v
```

To log every message as JSON lines for tracing, use
`run_networked_scenario(..., log_path="comm.jsonl")`; `*.jsonl` is ignored by
git.

### Communication benchmark

**Method:**
- Baseline A is the in-process V3 run; baseline B runs the same
  `MultiScenario` with one OS process per agent over TCP.
- Both get identical layouts, starts, goals, algorithms, policies and
  collision rules.
- Every phase is timed separately with `perf_counter`/`monotonic` (see
  `communication/evaluation.py`).
- The median of 3 repeats is reported. Outcomes and traces must be identical
  across repeats.
- **Round-trip time (RTT)** is the server-side time from sending a request
  to receiving its reply. It includes the agent's processing time and is not
  one-way latency.
- Fault-injection runs (F, G) are reported separately.

Environment: Apple M5 Max (18 logical CPUs), macOS 26.7.1, CPython 3.14.5
(standard GIL build), `spawn`, TCP over 127.0.0.1.

#### A–E: correctness and V3 vs V4 (scenario names are the V3 definitions reused)

V4 letters map to V3 scenario names:
- **V4 A** (1 agent) and **V4 B** (8 independent agents) both use V3
  "A independent".
- **V4 C** (intersection) uses V3 "B" and "B2".
- **V4 D** (head-on) uses V3 "C".
- **V4 E** (dynamic environment) uses V3 "E".

| Scenario | Policy | Outcome (V4 / V3) | Ticks | Trace = V3 | PIDs verified | Violations | Startup ms | Planning ms (V4 wall / agents' compute) | V3 planning ms | Tick ms V4 median/p95 | Tick ms V3 median | Tick RTT ms median/p95 | Msgs | Bytes | Shutdown ms |
|---|---|---|---:|---|---|---:|---:|---|---:|---|---:|---|---:|---:|---:|
| A independent (1 agents, 20x20) | Fixed priority | COMPLETED / COMPLETED | 19 | yes | yes | 0 | 86 | 0.61 / 0.08 | 0.19 | 0.343 / 0.430 | 0.0115 | 0.241 / 0.305 | 63 | 14,183 | 184 |
| A independent (8 agents, 20x20) | Fixed priority | COMPLETED / COMPLETED | 19 | yes | yes | 0 | 133 | 1.73 / 0.76 | 0.70 | 1.219 / 1.931 | 0.0609 | 0.644 / 1.376 | 504 | 114,087 | 163 |
| B shared intersection (2 agents) | Fixed priority | COMPLETED / COMPLETED | 12 | yes | yes | 0 | 86 | 0.60 / 0.09 | 0.16 | 0.476 / 0.563 | 0.0204 | 0.312 / 0.416 | 78 | 19,009 | 182 |
| B shared intersection (2 agents) | Round robin | COMPLETED / COMPLETED | 12 | yes | yes | 0 | 86 | 0.62 / 0.09 | 0.16 | 0.471 / 0.558 | 0.0187 | 0.317 / 0.385 | 78 | 19,009 | 183 |
| B2 four-way intersection (4 agents) | Fixed priority | STUCK / STUCK | 6 | yes | yes | 0 | 103 | 0.88 / 0.19 | 0.22 | 0.928 / 0.990 | 0.0378 | 0.598 / 0.772 | 96 | 24,717 | 183 |
| B2 four-way intersection (4 agents) | Round robin | STUCK / STUCK | 6 | yes | yes | 0 | 104 | 0.83 / 0.19 | 0.22 | 0.974 / 1.030 | 0.0377 | 0.641 / 0.782 | 96 | 24,717 | 183 |
| C head-on corridor (2 agents) | Fixed priority | STUCK / STUCK | 8 | yes | yes | 0 | 87 | 0.62 / 0.11 | 0.17 | 0.550 / 0.573 | 0.0229 | 0.362 / 0.424 | 60 | 14,160 | 184 |
| E dynamic obstacle (4 agents) | Fixed priority | COMPLETED / COMPLETED | 41 | yes | yes | 0 | 101 | 2.54 / 0.31 | 1.55 | 0.593 / 0.979 | 0.0283 | 0.332 / 0.664 | 464 | 111,724 | 161 |

#### Where the time goes (V4 B: 8 agents, 19 ticks)

| Phase | ms |
|---|---:|
| spawn processes (start() calls) | 10.75 |
| spawn -> all registered (interpreter start, imports, connect, REGISTER) | 134.23 |
| initial snapshot serialise + send (server side) | 0.39 |
| planning phase wall (request -> all results) | 1.82 |
| all ticks: proposal collection | 19.42 |
| all ticks: V3 conflict resolution (Simulation.tick) | 1.48 |
| all ticks: sending TICK_RESULTs | 4.87 |
| all ticks: total wall | 25.84 |
| shutdown (SHUTDOWN, close, join workers) | 161.90 |
| JSON encode, server total | 1.36 |
| JSON decode, server total | 2.35 |
| V3 in-process: whole run (plan + all ticks) | 2.26 |

Messages: 336 sent / 168 received; bytes 76,827 / 37,261; by type sent {'REGISTER_ACK': 8, 'ENVIRONMENT_SNAPSHOT': 8, 'PLAN_REQUEST': 8, 'TICK_REQUEST': 152, 'TICK_RESULT': 152, 'SHUTDOWN': 8}

#### F, G, H: failures (fault injection; not performance data)

- **F (crash):** A3 exits abruptly (exit code 17) at tick 4 in the
  5-agent one-way bottleneck.
  - The server marks it disconnected and keeps it in its cell.
  - The other 4 agents keep being served and arrive; the run ends
    FINISHED_INCOMPLETE (4/5 arrived).
  - 0 violations.
- **G (late reply):** A2 sleeps 0.6 s at tick 3 against a 0.2 s deadline.
  - It misses 2 ticks (2 timeouts), and its 2 late proposals are rejected.
  - Makespan is 21 instead of 19. Late messages were never applied to a
    later tick. 0 violations.
- **H (hostile client):** all of these were refused:
  - 5 invalid frames: bad JSON, bad UTF-8, unknown type, wrong version,
    oversized;
  - 2 unauthorized messages: impersonation and a server-only type;
  - 1 duplicate registration, 1 teleporting path, 1 stale version,
    2 duplicate proposals and 1 late proposal.

  The probing agent moved exactly once. Only its connection was dropped, its
  cell stayed occupied, and the server kept serving the real agent.

#### I: scaling persistent agent processes (V3 scenario F layouts, 64×64, seed 1)

| Agent processes | Outcome | Trace = V3 | Startup ms | Planning ms | Tick ms median/p95 | V3 tick ms median | Tick RTT ms median/p95 | Msgs/s | Worker RSS MB (median / total) | Server max RSS MB | Server CPU s | Workers CPU s | Shutdown ms | Clean exits |
|---:|---|---|---:|---:|---|---:|---|---:|---|---:|---:|---:|---:|---|
| 1 | COMPLETED | yes | 82 | 1.46 | 0.327 / 0.397 | 0.0115 | 0.228 / 0.288 | 8,454 | 24.8 / 25 | 28 | 0.01 | 0.08 | 179 | yes |
| 2 | COMPLETED | yes | 86 | 1.28 | 0.409 / 0.506 | 0.0156 | 0.243 / 0.343 | 13,006 | 24.8 / 50 | 28 | 0.02 | 0.16 | 162 | yes |
| 5 | COMPLETED | yes | 113 | 1.45 | 0.467 / 1.167 | 0.0282 | 0.298 / 0.847 | 16,241 | 24.8 / 124 | 29 | 0.04 | 0.42 | 153 | yes |
| 10 | STUCK | yes | 151 | 2.45 | 0.827 / 2.353 | 0.0557 | 0.428 / 1.559 | 20,806 | 25.1 / 251 | 29 | 0.07 | 0.88 | 130 | yes |
| 25 | STUCK | yes | 295 | 4.93 | 1.677 / 4.119 | 0.1276 | 0.645 / 2.792 | 25,596 | 25.1 / 627 | 30 | 0.21 | 2.34 | 188 | yes |
| 50 | STUCK | yes | 613 | 9.26 | 2.836 / 5.391 | 0.2366 | 1.050 / 3.813 | 27,268 | 25.1 / 1256 | 35 | 0.51 | 5.22 | 199 | yes |

**Interpretation:**
- **Correctness is preserved.** Every scenario produced the same trace as
  in-process V3, there were 0 violations in every run, and all workers
  exited cleanly.
- **Communication costs 12–30× per tick.** A networked tick takes
  0.33–2.8 ms versus 0.01–0.24 ms in-process. Collecting proposals dominates
  (19 of 26 ms over the B run). V3 conflict resolution is only about 1.5 ms of
  that, and JSON encode plus decode is about 3.7 ms in total.
- **Process start-up dominates short runs.** Reaching "all registered" takes
  about 82 ms for 1 agent and 613 ms for 50, because each process starts an
  interpreter and imports the package. Agent CPU (5.2 s for 50 agents) is
  mostly this start-up. The whole 8-agent run takes 2.3 ms in-process versus
  134 ms of process start-up alone in V4.
- **Memory:** about 25 MB of RSS per agent process, so 50 agents ≈ 1.26 GB.
  One OS process per agent does not scale to thousands. V5 will need a
  different design, such as many agents per process or lighter runtimes.
- **Shutdown takes about 160–200 ms.** This is mostly reader threads noticing
  the stop within their 0.2 s poll interval.
- **The purpose of V4 is not speed.** It is process isolation, explicit
  messages, failure handling and a foundation for V5. These measurements say
  exactly what that isolation costs.

## What V3 adds

- **Multiple independent agents.** Each has its own id, start, current
  position, goal, algorithm, path, state, movement and waiting statistics, and
  most recent blocking reason. Agents can be created, removed, selected, reset
  and given new goals.
- **`Simulation` engine** (`gridworld/simulation.py`, no Pygame). Discrete,
  deterministic ticks: movement *proposals* are collected first, then checked
  for conflicts, then *committed*. Agents never move while others are still
  proposing.
- **Collision prevention.** Vertex, edge (swap), occupied-cell and following
  conflicts are detected and refused. Collision freedom is enforced by the
  engine and verified before and after every commit, not by the UI.
- **Scheduling policies.** Fixed priority and round robin decide vertex
  conflicts. Waiting, prolonged blocking, circular waits (via a wait-for
  graph) and STUCK states are detected and reported.
- **Safe environment edits.** Obstacles are refused on agent positions,
  starts and goals; resizing that would cut off an agent is refused. Any edit
  invalidates every plan before the next move.
- **Multi-agent benchmarks** (`benchmark_multi_agent.py`): scenarios A–F with
  precise metrics, two policies, and agent counts from 1 to 100.
- **Concurrency experiment** (`benchmark_concurrency.py`): sequential vs
  thread-pool vs process-pool path planning, kept separate from the simulation.
- **Multi-agent UI mode.** Press `M`, or start with `--multi`. All V1/V2
  features remain in single-agent mode.

## V3: Architecture

```
  main.py ─► app.py (V2 single-agent UI) ◄─subclass── multi_app.py (V3 multi-agent UI)
                 │                                         │
                 │ V2: plan/step                           │ V3: add/plan/tick/edit
                 ▼                                         ▼
             agent.py ◄──────────── owns many ──── simulation.py ──► scheduling.py
                 │                                         ▲
                 ▼                                         │ builds & runs scenarios
           pathfinding.py ◄── evaluation.py      multi_agent_evaluation.py ◄── benchmark_multi_agent.py
                 │              ▲                          
                 │          benchmark.py         concurrency.py ◄── benchmark_concurrency.py
                 ▼                                  (separate experiment; uses pathfinding + agent)
           environment.py  (static world: grid, rules, neighbors(), version)
```

Dependencies point downward; there are no import cycles. Only `app.py` and
`multi_app.py` import Pygame: everything else runs headless.

| File | Responsibility |
|---|---|
| `gridworld/environment.py` | Static world and its rules (V1). V2 added `version`, `neighbors()`, `Direction`. V3 added the `reserved` parameter to random generation. |
| `gridworld/pathfinding.py` | BFS, Dijkstra, A*, `SearchResult`, `CostMap` (V2). |
| `gridworld/agent.py` | One agent's state machine and movement rules. V3 added `next_move()` (read-only proposal), wait statistics, per-agent `algorithm`, `adopt_plan()`. |
| `gridworld/scheduling.py` | `SchedulingPolicy` and `priority_order()`: pure functions. |
| `gridworld/simulation.py` | `Simulation`: agent registry, tick pipeline, conflict detection/resolution, invariants, wait-for graph, statistics, safe edits. |
| `gridworld/multi_agent_evaluation.py` | Scenarios A–F, the scenario runner, metric definitions, tables. |
| `gridworld/concurrency.py` | Snapshot-based planning with threads and processes (experiment only). |
| `gridworld/evaluation.py` | V2 single-agent algorithm benchmark. |
| `gridworld/app.py` / `multi_app.py` | Pygame UI for single-agent / multi-agent mode. |
| `benchmark*.py` | Command-line benchmarks (no window). |

## V3: Simulation model

### Agent lifecycle

```
IDLE ─plan()─► PLANNING ─path─► READY ─first move─► MOVING ─reaches goal─► ARRIVED
                   └──no path──► UNREACHABLE
READY/MOVING ─environment edited─► IDLE (plan dropped; replan with P)
any ─reset─► IDLE at start
```

*Waiting* is not a separate state. An agent that has a plan but is refused a
move keeps its plan, and its `waiting_ticks` / `consecutive_waits` counters go
up. Idle, arrived and unreachable agents still occupy their cells.

### One tick (`Simulation.tick`)

1. **Capture** positions and occupancy. Abort if the committed state is
   invalid (e.g. the environment was edited behind the simulation's back).
2. **Eligibility:** agents with a plan. Plans made for an older environment
   version are invalidated here.
3. **Proposals:** `agent.next_move()` for each eligible agent. Read-only.
4. **Static validation:** the target must be in bounds, free and orthogonally
   adjacent (defensive; valid plans always pass).
5. **Occupancy conflicts** (independent of priority): edge, following, occupied.
6. **Vertex conflicts:** contenders for the same free cell; the highest
   priority wins.
7. **Pre-commit check:** the planned next positions must be distinct.
8. **Commit:** accepted agents `step()`.
9. **Bookkeeping:** waits, prolonged blocking, wait-for cycles, statistics,
   post-commit invariant check, status.

Ticks are driven by the caller: `N` runs one tick in the UI, `Space` runs them
at a configurable tick rate measured in wall-clock time (not frames), and
benchmarks call `tick()` in a loop.

### Collision model (conservative)

| Conflict | Situation | Rule |
|---|---|---|
| Vertex | 2+ agents propose the same free cell | highest priority enters, others wait |
| Edge | A → B's cell while B → A's cell | both refused |
| Occupied | target holds an agent that is not moving | refused |
| Following | target holds an agent that is trying to leave this tick | refused (conservative) |
| Static | target off-grid, an obstacle or not adjacent | refused (never happens with valid plans) |

Allowing *following* would be safe only if the leader's move is guaranteed,
which needs dependency-chain resolution. Refusing it keeps every rule simple
and order-independent. **Throughput trade-off (measured):** a queue advances
with a one-cell gap. In the one-way bottleneck (D1, measured with 5, 9, 13
and 17 agents) the makespan grows by 2.5 ticks per additional agent instead
of the ideal 1.

**Invariants**, checked inside every tick and by the tests after every tick:
every agent is in bounds and not on an obstacle; no two agents share a cell;
each agent moved at most one orthogonal step; plans from an older environment
never execute.

**Provable properties** for a static environment with no outside intervention:
- Only vertex conflicts depend on priority.
- A tick that commits no move (and invalidates no plan) is a *fixed point*:
  the next tick would be identical. The simulation reports **STUCK**.
- Every move advances an agent along a finite path, so a run reaches
  COMPLETED or STUCK within (sum of remaining path lengths + 1) ticks.

### Scheduling, waiting and deadlock

- **Fixed priority:** registration order every tick. A reproducible baseline,
  but biased: low-priority agents can lose the same contest repeatedly
  (starvation).
- **Round robin:** the priority order rotates by one each tick, removing the
  systematic bias. It does **not** guarantee starvation freedom or
  deadlock-free navigation.
- **Waiting:** a refused agent stays put, keeps its plan, records the reason
  and retries next tick.
- **Prolonged blocking:** `consecutive_waits >= block_threshold` (default 10;
  configurable). This is congestion or worse, not proof of deadlock.
- **Circular wait:** each refused agent has one "waits for" edge to the agent
  that blocked it, and cycles in this graph are found in O(n). A cycle is a
  *possible* deadlock. Under this deterministic policy it becomes permanent
  once the simulation is STUCK.
- **Unreachable:** decided at planning time on the static map.
- **Completed:** no agent has a plan left.

Agents plan independently and ignore each other, so head-on corridors and
crowded intersections can end STUCK. That is reported honestly; resolving it
needs cooperative planning (V6).

### Environment edits in multi-agent mode

- Obstacles may not cover an agent's position, start or goal (refused with a
  message; drag-painting skips those cells).
- Random obstacles avoid those cells too.
- Resizing that would cut off an agent's position, start or goal is
  **refused**. Agents are never silently deleted or moved.
- Any edit bumps `env.version`, so every plan is invalidated at the next tick
  and the run pauses. Press `P` to replan from current positions.
  Invalidating *all* plans is deliberately conservative.
- Agent movement never changes `env.version`, so moving agents never
  invalidate each other's plans.

## Install

Python 3.10+ (developed on 3.14.5, macOS / Apple Silicon).

```bash
cd Distrubuted-autonomous-agents
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # pygame-ce (still `import pygame`)
```

## Run

```bash
python main.py                         # single-agent mode (V2); press M for multi-agent
python main.py --multi                 # start in multi-agent mode (V3)
python main.py --networked             # agents as separate processes over TCP (V4)
python main.py --rows 40 --cols 60     # 2..100 each

python -m unittest discover -s tests -v     # all tests (~15 s; V4 tests start real processes)
python benchmark.py                         # V2: BFS vs Dijkstra vs A*
python benchmark_multi_agent.py             # V3: scenarios A-F (~15 s)
python benchmark_concurrency.py             # V3: threads vs processes (~2 min)
python benchmark_communication.py           # V4: in-process vs networked, faults, scaling (~25 s)
```

### Multi-agent controls (`--multi` or `M`)

| Editing | | Simulation | |
|---|---|---|---|
| `1` + click/drag | paint / erase obstacles | `P` / `Shift+P` | plan all / selected agent |
| `2` + click | add an agent there | `Space` | run / pause |
| `3` + click | set selected agent's goal | `N` | one tick |
| click an agent / `Tab` | select it / next agent | `X` / `Shift+X` | reset all / selected agent |
| `Delete` | remove selected agent | `A` | cycle algorithm (selected agent and new agents) |
| `G` / `C` / `R` | random obstacles / clear / remove everything | `S` | scheduling policy |
| `[` `]` / arrows | density / grid size | `-` / `=` | tick rate (1–60 ticks/s) |
| `M` / `Esc` | networked mode / quit | `V` | all paths / selected path only |

Scenarios: `4` independent, `5` intersection, `6` head-on corridor, `7`
one-way bottleneck, `8` wall appears at tick 4, `9` random 20 agents on 40×40
(the seed increases on each press).

Drawing: each agent has a colour and label. Its goal is a square outline in
the same colour, and its remaining path is a line. Rings: orange = waiting,
red = prolonged blocking, green = arrived, yellow = selected; a red cross =
unreachable. Red stubs show moves refused in the last tick. The panel shows
simulation compute time per tick and frame draw time separately.

Single-agent controls are unchanged from V2 (see `python main.py`, right panel).

## Use it from code

```python
from gridworld import GridEnvironment
from gridworld.simulation import Simulation
from gridworld.scheduling import SchedulingPolicy

env = GridEnvironment(20, 20)
sim = Simulation(env, policy=SchedulingPolicy.ROUND_ROBIN)
sim.add_agent((0, 0), (19, 19))                 # id "A1", A* by default
sim.add_agent((19, 0), (10, 19), algorithm="BFS")
sim.plan()
while (result := sim.tick()).status.value == "Running":
    pass
print(result.status, sim.tick_count, sim.stats.rejected_proposals)  # COMPLETED 39 1
```

Agents plan without considering each other, so even two agents can deadlock.
With goals (19, 0) → (0, 19) instead, the two diagonal routes meet head-on and
the run ends `STUCK` after 10 ticks. This is expected V3 behaviour, not a bug.

## Multi-agent evaluation

### Metrics (precise definitions in `gridworld/multi_agent_evaluation.py`)

- **outcome:** COMPLETED (all arrived) / UNREACHABLE (finished, some goals
  unreachable) / STUCK (fixed point with agents still holding plans) /
  TICK_LIMIT (max ticks reached).
- **makespan:** tick on which the last agent arrived (COMPLETED runs only).
- **moves, waits:** committed one-cell moves; ticks an agent with a plan was
  refused (total / average / max per agent). Every rejected proposal is
  exactly one waiting tick.
- **conflicts:** vertex counts contested cells; edge counts swapping pairs;
  occupied and following count refused proposals. These are *potential*
  collisions that were prevented. **Violations** counts *committed* invariant
  violations and must be 0.
- **prolonged:** times an agent reached `block_threshold` waits.
  **Circular ticks:** ticks whose wait-for graph had a cycle.
- **tick time:** simulation compute per tick (median, p95 by nearest rank).
  Planning and rendering are excluded. **Moves/s** = moves / total tick time.
- **planning:** wall time spent planning (initial plus replans); plans/s.

Outcomes are deterministic and verified identical across repeats; timings are
medians over 5 repeats. Incomplete runs are never dropped from aggregates.

### Results

Measured with `python benchmark_multi_agent.py` (Apple M5 Max, macOS 26.7.1,
Python 3.14.5).

#### Scenarios A–E

| Scenario | Policy | Outcome | Arrived | Ticks | Makespan | Moves | Wait (tot/avg/max) | Vertex | Edge | Occupied | Following | Rejected | Violations | Prolonged | Circular ticks | Invalidations | Median tick (ms) | p95 tick (ms) |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A independent (8 agents, 20x20) | Fixed priority | COMPLETED | 8/8 | 19 | 19 | 152 | 0/0.0/0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0538 | 0.0589 |
| A independent (8 agents, 20x20) | Round robin | COMPLETED | 8/8 | 19 | 19 | 152 | 0/0.0/0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0538 | 0.0574 |
| B shared intersection (2 agents) | Fixed priority | COMPLETED | 2/2 | 12 | 12 | 20 | 2/1.0/2 | 1 | 0 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 0.0158 | 0.0183 |
| B shared intersection (2 agents) | Round robin | COMPLETED | 2/2 | 12 | 12 | 20 | 2/1.0/2 | 1 | 0 | 0 | 1 | 2 | 0 | 0 | 0 | 0 | 0.0159 | 0.0180 |
| B2 four-way intersection (4 agents) | Fixed priority | STUCK | 0/4 | 6 | — | 17 | 7/1.8/2 | 1 | 1 | 0 | 2 | 7 | 0 | 0 | 1 | 0 | 0.0287 | 0.0306 |
| B2 four-way intersection (4 agents) | Round robin | STUCK | 0/4 | 6 | — | 17 | 7/1.8/2 | 1 | 1 | 0 | 2 | 7 | 0 | 0 | 1 | 0 | 0.0288 | 0.0310 |
| C head-on corridor (2 agents) | Fixed priority | STUCK | 0/2 | 8 | — | 13 | 3/1.5/2 | 1 | 1 | 0 | 0 | 3 | 0 | 0 | 1 | 0 | 0.0157 | 0.0169 |
| C head-on corridor (2 agents) | Round robin | STUCK | 0/2 | 8 | — | 13 | 3/1.5/2 | 1 | 1 | 0 | 0 | 3 | 0 | 0 | 1 | 0 | 0.0157 | 0.0169 |
| D1 one-way bottleneck (13 agents) | Fixed priority | COMPLETED | 13/13 | 50 | 50 | 344 | 114/8.8/18 | 6 | 0 | 0 | 108 | 114 | 0 | 6 | 0 | 0 | 0.0771 | 0.0888 |
| D1 one-way bottleneck (13 agents) | Round robin | COMPLETED | 13/13 | 50 | 50 | 344 | 114/8.8/18 | 10 | 0 | 0 | 104 | 114 | 0 | 6 | 0 | 0 | 0.0774 | 0.0870 |
| D2 two-gap congestion (16 agents, seed 3) | Fixed priority | STUCK | 8/16 | 46 | — | 305 | 302/18.9/42 | 6 | 109 | 26 | 51 | 302 | 0 | 8 | 42 | 0 | 0.0930 | 0.1075 |
| D2 two-gap congestion (16 agents, seed 3) | Round robin | STUCK | 5/16 | 34 | — | 239 | 268/16.8/30 | 6 | 98 | 14 | 51 | 268 | 0 | 11 | 30 | 0 | 0.0991 | 0.1078 |
| E dynamic obstacle (4 agents) | Fixed priority | COMPLETED | 4/4 | 41 | 41 | 124 | 0/0.0/0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 0.0276 | 0.0301 |
| E dynamic obstacle (4 agents) | Round robin | COMPLETED | 4/4 | 41 | 41 | 124 | 0/0.0/0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 0.0279 | 0.0293 |

What the scenarios show:
- **A (independent):** zero conflicts; makespan = path length (19). Correct
  baseline.
- **B (intersection):** exactly one vertex conflict. The loser waits 2 ticks
  (1 vertex + 1 following), as the hand-computed test predicts.
- **B2 / C (four-way / head-on):** STUCK with a detected circular wait. Agents
  that plan independently cannot pass each other in a one-cell corridor; this
  is reported, not hidden.
- **D1 (one-way bottleneck):** completes; 114 waiting ticks for 13 agents,
  almost all *following* refusals. This is the measured cost of the
  conservative no-following rule.
- **D2 (two-way congestion):** STUCK with only 8/16 (fixed) or 5/16 (round
  robin) arrived. Opposing traffic creates edge conflicts and circular waits.
- **E (dynamic obstacle):** all 4 plans invalidated the moment the wall
  appeared; no move was committed in that tick; replanning completed the run.
- **Policies:** they differ only where vertex conflicts decide the outcome. On
  D2 fixed priority did better (8 vs 5 arrivals); on 64×64 with 100 agents
  round robin did slightly better (113 vs 108). **Neither is better in
  general** on this evidence.

#### F: scaling with agent count (seeds 1–3, every run counted)

64×64, fixed priority:

| Agents (64x64) | Runs | Completed runs | Arrived | Completion | Stuck runs | Mean ticks | Total wait | Rejected | Violations | Planning (ms, mean) | Plans/s | Median tick (ms) | p95 tick (ms) | Moves/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 3 | 3/3 | 100% | 0 | 31.0 | 0 | 0 | 0 | 0.20 | 34,050 | 0.0089 | 0.0099 | 111,672 |
| 5 | 3 | 2 | 14/15 | 93% | 1 | 63.3 | 72 | 72 | 0 | 0.92 | 5,727 | 0.0276 | 0.0350 | 103,577 |
| 10 | 3 | 1 | 26/30 | 87% | 2 | 75.7 | 194 | 194 | 0 | 3.11 | 3,224 | 0.0463 | 0.0679 | 85,449 |
| 25 | 3 | 0 | 54/75 | 72% | 3 | 74.3 | 1285 | 1285 | 0 | 5.60 | 4,470 | 0.1248 | 0.1627 | 81,150 |
| 50 | 3 | 0 | 101/150 | 67% | 3 | 88.7 | 3071 | 3071 | 0 | 12.48 | 4,028 | 0.2423 | 0.3195 | 77,641 |
| 100 | 3 | 0 | 108/300 | 36% | 3 | 79.0 | 11226 | 11226 | 0 | 26.80 | 3,764 | 0.4952 | 0.6407 | 59,621 |

100×100, fixed priority:

| Agents (100x100) | Runs | Completed runs | Arrived | Completion | Stuck runs | Mean ticks | Total wait | Rejected | Violations | Planning (ms, mean) | Plans/s | Median tick (ms) | p95 tick (ms) | Moves/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3 | 3 | 3/3 | 100% | 0 | 42.7 | 0 | 0 | 0 | 0.24 | 7,297 | 0.0090 | 0.0094 | 109,668 |
| 5 | 3 | 2 | 14/15 | 93% | 1 | 105.0 | 2 | 2 | 0 | 2.72 | 1,888 | 0.0278 | 0.0354 | 112,392 |
| 10 | 3 | 2 | 28/30 | 93% | 1 | 114.7 | 209 | 209 | 0 | 4.78 | 2,133 | 0.0596 | 0.0684 | 110,073 |
| 25 | 3 | 0 | 62/75 | 83% | 3 | 140.7 | 1013 | 1013 | 0 | 17.31 | 1,589 | 0.1205 | 0.1642 | 91,925 |
| 50 | 3 | 0 | 111/150 | 74% | 3 | 150.0 | 4042 | 4042 | 0 | 26.37 | 1,985 | 0.2213 | 0.3186 | 79,463 |
| 100 | 3 | 0 | 166/300 | 55% | 3 | 144.3 | 14496 | 14496 | 0 | 56.52 | 1,771 | 0.4781 | 0.6430 | 70,569 |

Round robin gives the same picture (full tables: `python benchmark_multi_agent.py`): 64×64 / 100 agents 113/300 arrived; 100×100 / 100 agents 161/300.

- **Per-tick cost grows linearly:** about 5 µs per agent per tick, so 100
  agents take about 0.5 ms per tick. The engine is O(n) per tick.
- **Completion falls with density:** from 100% (1 agent) to 36–55% (100
  agents), because independent planning plus conservative waiting deadlocks
  more often in crowded maps. This is the main limitation V6 (cooperative
  planning) should address.
- **0 violations** across all 86 runs.
- This is a simplified grid simulation; none of this says anything about
  real-world robot fleets.

## Concurrency experiment (planning only)

### Terms

- **Multiple agent objects:** many `Agent` instances in one program. V3 has
  this. It needs no concurrency at all: the simulation updates them one after
  another in a fixed order.
- **Concurrency:** several tasks *in progress* at overlapping times. A thread
  pool provides it, even on one core.
- **Parallelism:** several tasks *executing at the same instant* on different
  cores. Process pools provide it here; threads do not, for Python code,
  under the GIL.
- **Distributed execution:** cooperating processes on *separate machines*,
  communicating over a network, with partial failure. **Not implemented**;
  planned for V4/V5.

### Method

The same N planning tasks (Dijkstra, 100×100, 10% obstacles, distinct random
starts and goals) are run sequentially, on a `ThreadPoolExecutor`, and on a
`ProcessPoolExecutor` (`spawn`). Every strategy gets the same immutable
`EnvSnapshot`. Process workers rebuild the grid once, in their initializer.
Results leave out the explored-node list. In the harness, results are
applied only on the main thread via `Agent.adopt_plan`, which rejects stale
results (covered by tests; the benchmark itself only times planning).
Returned paths were identical to sequential in every case. *Cold* includes creating and
shutting down the pool; *warm* reuses a pool whose workers were all started
beforehand with a barrier.

Interpreter: **CPython 3.14.5, standard GIL-enabled build** (GIL enabled at
runtime), 18 logical CPUs (Apple M5 Max).

### Results

Measured with `python benchmark_concurrency.py` (8 workers, median of 3).

#### Serialisation (pickle)

| Object | Bytes | Pickle+unpickle (µs) |
|---|---:|---:|
| environment snapshot (sent once per worker) | 6,105 | 95.7 |
| one task | 123 | 2.6 |
| one result, explored list omitted (what is sent) | 416 | 6.4 |
| one result with explored list (not sent) | 3,784 | 46.0 |

#### Pool startup (create + start all workers + shut down)

| Pool | Median ms |
|---|---:|
| 8 threads | 0.55 |
| 8 processes (spawn, import, build grid) | 163.4 |

#### Scaling with agent count (8 workers)

| Agents | Sequential ms | Threads warm ms | Threads cold ms | Processes warm ms | Processes cold ms | Speedup threads (warm) | Speedup processes (warm/cold) | Sequential plans/s | Identical paths |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2.5 | 2.4 | 2.3 | 1.9 | 92.8 | 1.04x | 1.31x / 0.03x | 396 | yes |
| 5 | 81.9 | 81.2 | 81.4 | 20.8 | 138.6 | 1.01x | 3.93x / 0.59x | 61 | yes |
| 10 | 126.0 | 126.9 | 127.0 | 20.5 | 156.0 | 0.99x | 6.13x / 0.81x | 79 | yes |
| 25 | 258.2 | 259.9 | 260.5 | 39.9 | 178.4 | 0.99x | 6.47x / 1.45x | 97 | yes |
| 50 | 531.5 | 535.4 | 537.3 | 73.1 | 228.8 | 0.99x | 7.27x / 2.32x | 94 | yes |
| 100 | 1176.6 | 1220.2 | 1225.9 | 203.8 | 396.8 | 0.96x | 5.77x / 2.96x | 85 | yes |
| 200 | 2409.4 | 2451.5 | 2448.7 | 395.1 | 541.6 | 0.98x | 6.10x / 4.45x | 83 | yes |

#### Worker sweep (200 agents, warm pools; sequential = 2413.9 ms)

| Workers | Threads ms | Threads speedup | Processes ms | Processes speedup |
|---:|---:|---:|---:|---:|
| 1 | 2463.2 | 0.98x | 2403.1 | 1.00x |
| 2 | 2436.3 | 0.99x | 1221.5 | 1.98x |
| 4 | 2463.4 | 0.98x | 629.2 | 3.84x |
| 8 | 2474.5 | 0.98x | 409.0 | 5.90x |
| 16 | 2459.8 | 0.98x | 293.0 | 8.24x |

#### CPU utilisation and memory (200 agents, 8 workers)

| Strategy | Wall ms | CPU s (main) | CPU s (children) | CPU / wall | Peak RSS main MB | Peak RSS child MB |
|---|---:|---:|---:|---:|---:|---:|
| sequential | 2408.5 | 2.408 | 0.000 | 1.00 | 65 | — |
| threads (cold) | 2455.2 | 2.477 | 0.000 | 1.01 | 65 | — |
| processes (cold) | 557.5 | 0.027 | 3.633 | 6.56 | 65 | 31 |

### Interpretation

- **Threads: no speedup (0.96–1.04×), CPU/wall = 1.01.** Path planning is pure
  Python and CPU-bound. In a GIL build only one thread executes Python
  bytecode at a time, so threads take turns on one core. Threads help when
  work *waits* (I/O, network), not when it computes. A free-threaded build
  (PEP 703, `python3.14t`) could change this; it was not tested here.
- **Processes: real parallelism.** Each process has its own interpreter and
  GIL. Warm pools reached 5.8–7.3× with 8 workers (10+ agents) and 8.2× with
  16, using 6.6 cores' worth of CPU.
- **Process start-up dominates small batches.** A cold pool costs about 160 ms
  (spawn a new interpreter, import modules, build the grid). Cold process
  planning loses to sequential below roughly 25 agents.
- **Overhead is real.** Processes used about 50% more total CPU than
  sequential for the same work (3.63 s vs 2.41 s). Likely contributors are
  pickling, IPC, start-up and the efficiency cores of this heterogeneous CPU;
  their separate shares were not measured.
- **Serialisation matters.** Dropping the explored list cut each result from
  3,784 to 416 bytes (pickle round trip 46 → 6 µs). Sending the 6 kB snapshot
  once per worker, instead of with every task, avoids repeated transfer.
- The 1-agent row (2.5 ms vs 1.9 ms) is noise: one task cannot run in
  parallel.
- **Decision:** the simulation stays sequential. Planning 100 agents with A*
  takes about 27–57 ms (scenario F), well under the cost of starting a process
  pool. Parallel planning would pay off only for many expensive plans with a
  long-lived pool; that becomes relevant with distributed agents (V5).

## V2: Pathfinding algorithms

The grid is an **implicit graph**. Nodes are free cells, and edges join
orthogonal neighbours (`GridEnvironment.neighbors`). No adjacency list is ever
built. Moving into a cell costs `CostMap.cost(cell)`, which defaults to 1.

| Algorithm | Frontier | Optimal for | Time | Space |
|---|---|---|---|---|
| BFS | FIFO queue (`deque`) | fewest moves (= cost only when all costs are equal) | O(V + E) | O(V) |
| Dijkstra | binary heap (`heapq`) ordered by g | minimum cost, any non-negative costs | O((V + E) log V) | O(V) |
| A* | binary heap ordered by f = g + h | minimum cost, given an admissible and consistent h | O((V + E) log V) worst case; usually far fewer nodes | O(V) |

V = free cells and E ≤ 4V on a 4-connected grid, so in practice BFS is
O(rows·cols) and the others are O(rows·cols · log(rows·cols)).

- **BFS** expands nodes ring by ring in order of move count. A node is marked
  visited when first discovered, so it is queued at most once.
- **Dijkstra** always expands the cheapest unexpanded node. A cheaper route
  found later pushes a new heap entry, and outdated entries are skipped when
  popped ("lazy deletion", because `heapq` has no decrease-key).
- **A*** is Dijkstra plus the heuristic h(n) = Manhattan(n, goal) × `min_cost`.
  Each move changes the Manhattan distance by exactly 1 and costs at least
  `min_cost`, so h never overestimates (admissible) and satisfies
  h(a) ≤ cost(a→b) + h(b) (consistent). That keeps A* optimal. Ties on f are
  broken toward the smaller h, which cuts expansions on open grids.
- **BFS vs Dijkstra on uniform grids.** When every move costs 1, the cost of a
  path equals its length, and Dijkstra's priority g equals BFS's depth. Both
  return optimal paths of the same length. In the benchmark they also explore
  exactly the same number of nodes. The paths themselves may differ, because
  ties can be broken differently. Dijkstra is about 25–35% slower here, purely
  from heap overhead (O(log V) per operation vs O(1)).

Shared conventions: coordinates are `(row, col)`; neighbour order is
up/down/left/right (deterministic); the goal test happens on expansion;
`start == goal` returns a path of length 0; a start or goal on an obstacle
returns "not found"; a coordinate outside the grid raises `InvalidPositionError`.
The search never modifies the environment.

### V2 benchmark methodology

`python benchmark.py` (code in `gridworld/evaluation.py`):

- **Same problem for every algorithm**: one environment, one start/goal, one cost map.
- **Reproducible**: every random layout comes from a fixed seed. Scenarios meant
  to be solvable use the first solvable seed counting up from the base seed, and
  that seed is printed in the scenario name.
- **Timing**: 1 untimed warm-up, then *N* timed runs (default 15). The table
  reports the **median**. Only planning time inside the search is measured
  (`time.perf_counter`); building the environment, formatting and any
  rendering or animation are excluded.
- **Automatic cross-check**: the run fails if the algorithms disagree on
  reachability, if Dijkstra and A* find different costs, or if BFS's cost
  differs from theirs on a uniform-cost scenario.

Scenarios: empty, sparse (15%) and dense (35%) random obstacles at 20, 50 and
100 cells per side; a 50×50 serpentine maze of narrow passages; a 50×50 grid
whose goal is walled in (unreachable); and a 20×20 weighted terrain with a
band of "mud" costing 5 across the middle, open along the top and bottom rows.

#### V2 results

Measured on Apple Silicon, macOS 26.7.1, Python 3.14.5, `python benchmark.py`
(median of 15 runs). Absolute times depend on the machine; the ratios and
node counts are what matter.

| Scenario | Algorithm | Found | Path length | Path cost | Nodes explored | Median time (ms) |
|---|---|---|---:|---:|---:|---:|
| empty 20x20 | BFS | yes | 38 | 38 | 400 | 0.479 |
| empty 20x20 | Dijkstra | yes | 38 | 38 | 400 | 0.595 |
| empty 20x20 | A* | yes | 38 | 38 | 39 | 0.067 |
| empty 50x50 | BFS | yes | 98 | 98 | 2500 | 3.075 |
| empty 50x50 | Dijkstra | yes | 98 | 98 | 2500 | 3.777 |
| empty 50x50 | A* | yes | 98 | 98 | 99 | 0.167 |
| empty 100x100 | BFS | yes | 198 | 198 | 10000 | 11.238 |
| empty 100x100 | Dijkstra | yes | 198 | 198 | 10000 | 14.801 |
| empty 100x100 | A* | yes | 198 | 198 | 199 | 0.350 |
| sparse 20x20 (15%, seed 1) | BFS | yes | 38 | 38 | 339 | 0.359 |
| sparse 20x20 (15%, seed 1) | Dijkstra | yes | 38 | 38 | 339 | 0.476 |
| sparse 20x20 (15%, seed 1) | A* | yes | 38 | 38 | 117 | 0.196 |
| sparse 50x50 (15%, seed 1) | BFS | yes | 98 | 98 | 2122 | 2.332 |
| sparse 50x50 (15%, seed 1) | Dijkstra | yes | 98 | 98 | 2122 | 3.056 |
| sparse 50x50 (15%, seed 1) | A* | yes | 98 | 98 | 155 | 0.268 |
| sparse 100x100 (15%, seed 1) | BFS | yes | 198 | 198 | 8496 | 9.338 |
| sparse 100x100 (15%, seed 1) | Dijkstra | yes | 198 | 198 | 8496 | 12.597 |
| sparse 100x100 (15%, seed 1) | A* | yes | 198 | 198 | 628 | 1.153 |
| dense 50x50 (35%, seed 2) | BFS | yes | 122 | 122 | 1469 | 1.595 |
| dense 50x50 (35%, seed 2) | Dijkstra | yes | 122 | 122 | 1469 | 2.067 |
| dense 50x50 (35%, seed 2) | A* | yes | 122 | 122 | 975 | 1.558 |
| dense 100x100 (35%, seed 1) | BFS | yes | 214 | 214 | 6111 | 6.638 |
| dense 100x100 (35%, seed 1) | Dijkstra | yes | 214 | 214 | 6111 | 8.779 |
| dense 100x100 (35%, seed 1) | A* | yes | 214 | 214 | 1442 | 2.488 |
| narrow passages 50x50 | BFS | yes | 686 | 686 | 1912 | 2.113 |
| narrow passages 50x50 | Dijkstra | yes | 686 | 686 | 1912 | 2.632 |
| narrow passages 50x50 | A* | yes | 686 | 686 | 1812 | 2.847 |
| unreachable 50x50 | BFS | no | — | — | 2117 | 2.321 |
| unreachable 50x50 | Dijkstra | no | — | — | 2117 | 3.056 |
| unreachable 50x50 | A* | no | — | — | 2117 | 3.498 |
| weighted terrain 20x20 (mud x5) | BFS | yes | 19 | 59 | 300 | 0.317 |
| weighted terrain 20x20 (mud x5) | Dijkstra | yes | 37 | 37 | 354 | 0.530 |
| weighted terrain 20x20 (mud x5) | A* | yes | 37 | 37 | 147 | 0.233 |

What the numbers show:

- **Optimality holds everywhere.** On every uniform-cost scenario, all three
  algorithms return the same optimal path length, and the cross-check passed.
- **A\* shines on open maps.** On the empty 100×100 grid it explores 199 nodes
  instead of 10,000 and is about 32× faster than BFS. The advantage shrinks as
  obstacles increase: in dense 50×50 it explores 975 nodes vs 1,469 and its time
  roughly equals BFS.
- **A\* can lose.** In the serpentine maze the heuristic points the wrong way, so
  A* explores nearly as much as BFS and is the slowest, because it pays heap and
  heuristic overhead for little pruning. On the unreachable map every algorithm
  must exhaust the same 2,117 reachable cells, so the cheapest per node (BFS) wins.
- **Shortest ≠ cheapest.** On weighted terrain, BFS takes the 19-move route
  straight through the mud, costing 59. Dijkstra and A* take a 37-move detour
  costing 37, which is 37% cheaper.

## Testing

```bash
python -m unittest discover -s tests -v      # 201 tests, ~15 s
```

| Suite | Tests | Covers |
|---|---:|---|
| `test_environment.py` | 29 | V1 behaviour (unchanged), V2 `version`/`neighbors`, V3 `reserved` cells |
| `test_pathfinding.py` | 20 | optimality vs a brute-force oracle, edge cases (V2) |
| `test_agent.py` | 24 | V2 agent rules, plus V3 `next_move`, waiting stats, per-agent algorithm, `adopt_plan` |
| `test_evaluation.py` | 11 | V2 benchmark harness |
| `test_scheduling.py` | 5 | fixed / round-robin ordering, rotation, purity |
| `test_simulation.py` | 33 | agent management, hand-computed conflict scenarios (2/3/4-way vertex, swaps, following, stationary and arrived blockers, 4-agent rotation cycle), policies, determinism, environment edits, **120 randomized simulations with invariants checked after every tick** |
| `test_multi_agent_evaluation.py` | 16 | scenario determinism and validity, expected outcome per scenario, metric identities, tick limit |
| `test_concurrency.py` | 12 | thread/process results equal sequential, snapshot isolation, id association, error propagation, clean shutdown, stale-result rejection |
| `test_protocol.py` (V4) | 13 | round trip, byte-by-byte and split-at-every-position framing, many frames per read, oversized headers, invalid JSON/UTF-8, versions, unknown types, envelope and payload validation, a valid example of every message type |
| `test_transport.py` (V4) | 9 | real localhost sockets: ephemeral port, request/response, 5 simultaneous clients, invalid vs oversized frames, graceful and abortive disconnects, bounded receive, clean shutdown with every thread joined |
| `test_status_reporting.py` (v4.0.1) | 11 | task outcome vs lifecycle status (all arrived, unreachable, disconnected, awaiting replanning, stuck, no goal); real multi-agent and networked UIs headless (incl. a killed agent process); `recipient_unavailable` vs `unknown_recipient` |
| `test_communication.py` (V4) | 18 | worker logic without sockets; real processes: distinct PIDs, PID association, clean exits; **networked traces identical to V3** for 7 scenario/policy cases; invariants after every networked tick; crash keeps its cell; late replies never applied later; duplicates move once; hostile-client probe; reconnection resyncs from authoritative state; end-to-end correlation ids; heartbeat health states; routed agent messages and duplicate filtering; escalating process shutdown |

**Mutation testing** (each safety check disabled on a scratch copy; the suite
must fail). All 9 V3 mutants were caught: vertex resolution off; occupancy
checks off; following allowed; vertex resolution *and* both built-in
invariant checks off; tick-level invalidation removed; stale plans made
executable; obstacles allowed on reserved cells; round-robin rotation removed;
prolonged-blocking miscounted. All 12 V4 mutants were caught: impersonation
check, server-only types, message-id dedupe, per-tick duplicate check, tick-id
check, version check, plan-mismatch check, path validation, duplicate
registration, disconnected agents keeping plans, timed-out agents treated as
participants, and the frame size limit.

## Known limitations

**V4 (communication)**
- **One OS process per agent:** about 25 MB each and about 12 ms of start-up
  per agent; tested up to 50. It will not scale to thousands.
- **The central server is a single point of failure.** No persistence, no
  failover.
- **No authentication or encryption.** Localhost only; any local process can
  claim a free agent id.
- **Full snapshots on every edit,** sent to every agent. No deltas.
- **Disconnected agents keep their cell indefinitely,** which can block others.
  There is no timeout-based removal and no takeover.
- **Reconnection is minimal:** the reconnecting process must use the same
  agent id, and it must replan.
- **Agent messages are informational only.** They don't change navigation,
  so deadlocks are unchanged.
- **The tick deadline is fixed** (2 s in benchmarks, 0.5 s in the UI). There's
  no adaptive timeout and no retry.
- **Shutdown takes about 0.2 s** because of the reader threads' poll interval.

**V3 and earlier**

- **Independent planning:** agents ignore each other when planning, so
  head-on corridors, crowded intersections and dense maps often end STUCK
  (completion 36–55% at 100 agents). There is no cooperative planning,
  reservation table or conflict-based search (out of scope until V6).
- **Conservative movement:** no following into a cell being vacated, so
  queues move at about half speed. No rotation of agent cycles.
- **Coarse invalidation:** any edit invalidates every plan.
- **Distinct goals required:** goals must be unique (positions must too).
- **No auto-replanning in the UI:** after an edit the run pauses; press `P`.
- **Switching modes** (`M` cycles single → multi → networked) keeps the environment but not the multi-agent
  agents, and loading a scenario clears the single-agent start/goal.
- **Concurrency:** results are from one machine and one GIL build; CPU and
  memory for warm process pools could not be attributed (children are still
  alive), and the free-threaded build was not tested.
- **UI:** verified with scripted headless checks and real-window launches,
  not automated UI tests. Frame draw time is about 6.5 ms per frame with 100
  agents on 100×100.
- **Tick timing** is sub-millisecond, so per-tick medians include
  `perf_counter` overhead; compare across rows rather than reading absolutes.

## Roadmap

Planned only. **None of this is implemented.**

- **V5 — Distributed agent infrastructure:** agents on separate physical
  machines (e.g. an M4 Pro and an M5 Max) communicating over a real network;
  discovery, authentication/authorization, partial failure, clock skew,
  latency budgets.
- **V6 — Cooperative decision-making:** reservation-based or conflict-based
  multi-agent planning to resolve the deadlocks V3/V4 report.
- **V7 — Learning agents:** reinforcement learning, learned world models;
  later edge inference and physical deployment.
