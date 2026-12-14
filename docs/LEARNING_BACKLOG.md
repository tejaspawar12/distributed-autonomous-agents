# Learning backlog (V1–V4)

This is what the project uses but you have not necessarily learned yet. Claude
wrote most of the code; **having it in the repo does not mean understanding it.**
Update the *Status* column yourself as you study.

**Status:**
- **Not studied:** not looked at yet.
- **Introduced:** explained once (in a conversation or the README).
- **Practising:** you've done the suggested experiment.
- **Can explain:** you can explain it unaided in an interview.

**Priority** is for interview preparation (target: July 2027).
- **H** = study soon.
- **M** = study this quarter.
- **L** = study when relevant.

## V1 — Environment

| Concept | Where | Practical experiment | Interview relevance | Status | Priority |
|---|---|---|---|---|---|
| 2D grids as nested lists | `environment.py` `_grid`, `to_matrix` | Print `to_matrix()` for a 4×4 grid; explain `grid[row][col]` vs `(x, y)` | Grid problems are among the most common coding questions | Not studied | H |
| Encapsulation and invariants | `GridEnvironment` (start/goal never on an obstacle) | Try to break an invariant through the public API; read which check stops you | OOP design questions | Not studied | M |
| Custom exceptions | `GridError`, `InvalidPositionError` | Add a new invalid case and a test for it | Error-handling design | Not studied | L |
| Seeded randomness | `generate_random_obstacles(seed=...)` | Same seed twice → same layout; different seed → different | Reproducible experiments and tests | Not studied | M |
| Unit testing with `unittest` | `tests/test_environment.py` | Break one line in `environment.py`, run the tests, read the failure | Every SWE interview loop | Not studied | H |

## V2 — Single agent and pathfinding

| Concept | Where | Practical experiment | Interview relevance | Status | Priority |
|---|---|---|---|---|---|
| Graphs (implicit) | `GridEnvironment.neighbors` | Draw the graph of a 3×3 grid with one wall | Graph modelling is step 1 of most search questions | Introduced | H |
| BFS and queues | `pathfinding.bfs`, `collections.deque` | Trace BFS by hand on a 4×4 grid; then compare with the code | Most-asked graph algorithm | Introduced | H |
| Hash maps / sets | `came_from` dict as visited set + parents | Replace the dict with a list and time it on 100×100 | O(1) lookups, a classic optimisation | Not studied | H |
| Path reconstruction | `reconstruct_path` | Print `came_from` for a small search and rebuild the path manually | "Return the path, not just the length" | Not studied | H |
| Priority queues / heaps | `_best_first`, `heapq`, lazy deletion | Push (3,"c"),(1,"a"),(2,"b") into `heapq` and pop them | Top-K, scheduling, Dijkstra | Introduced | H |
| Dijkstra | `pathfinding.dijkstra` | Run the weighted-terrain benchmark; explain why BFS costs 59 and Dijkstra 37 | Weighted shortest path | Introduced | H |
| A* and heuristics | `pathfinding.astar`, `manhattan` | Multiply the heuristic by 3 and watch a test fail | Informed search; admissibility | Introduced | H |
| Time/space complexity | README algorithm table | Time BFS on 20×20, 50×50, 100×100; plot vs cells | Asked in every algorithm round | Not studied | H |
| State machines | `AgentState`, `Agent.plan/step` | Draw the diagram from memory, then check it | System design, robotics | Not studied | M |
| Oracle / mutation testing | `brute_force_min_cost`, mutation runs | Plant a bug in `bfs` and see which test catches it | Senior-level testing signal | Not studied | M |
| Benchmarking (medians, warm-up) | `evaluation.py` | Run `benchmark.py` twice; compare medians vs single runs | Honest performance claims | Not studied | M |

## V3 — Multi-agent simulation and concurrency experiment

| Concept | Where | Practical experiment | Interview relevance | Status | Priority |
|---|---|---|---|---|---|
| Discrete-time simulation | `Simulation.tick` (9 steps) | Run scenario B with `N` and narrate each step | Game loops, simulators | Not studied | M |
| Propose-then-commit (no shared mutation mid-step) | `next_move` vs `step` | Explain why agents must not move while others propose | Race-condition reasoning | Not studied | H |
| Conflict detection | vertex / edge / occupied / following | Load scenario 5 and 6 and predict the conflicts before running | Multi-agent and systems design | Not studied | M |
| Invariants and invariant testing | `find_violations`, randomized test | Disable the vertex check; watch the randomized test fail | Safety reasoning | Not studied | H |
| Deadlock and wait-for graphs | `_wait_for_cycles`, STUCK status | Explain why scenario C can never finish | OS deadlock questions (4 conditions) | Not studied | H |
| Starvation | fixed-priority policy | Construct a case where A2 always loses | OS scheduling questions | Not studied | M |
| Round-robin scheduling | `scheduling.priority_order` | Print the order for ticks 0–5 | OS scheduling questions | Not studied | M |
| Deterministic execution | `run_repeated` | Run a scenario 3× and diff the traces | Reproducibility, debugging | Not studied | M |
| Threads vs processes, GIL | `concurrency.py`, `benchmark_concurrency.py` | Run the benchmark; explain why threads give 1.0× | Very common Python/systems question | Not studied | H |
| Serialization cost (pickle) | `benchmark_concurrency.py` serialisation table | Compare result size with and without the explored list | Distributed systems basics | Not studied | M |
| Immutable snapshots | `EnvSnapshot` (frozen dataclass) | Try to modify a snapshot; read the error | Safe sharing between workers | Not studied | M |
| Barriers (synchronization) | `concurrency.warm_up` | Remove the barrier and print which PIDs did the work | Synchronization primitives | Not studied | L |
| Stale results | `Agent.adopt_plan` | Change the map between planning and applying; see the rejection | Cache invalidation | Not studied | M |

## V4 — Agent communication

| Concept | Where | Practical experiment | Interview relevance | Status | Priority |
|---|---|---|---|---|---|
| Processes and PIDs | `process_manager.py`, `examples/` | Run the two examples; compare their PIDs; run `ps` while the networked UI is open | OS fundamentals | Not studied | H |
| Process isolation / virtual memory | each worker rebuilds its own `GridEnvironment` | Change the map in a worker (debugger); show the server is unaffected | "What does a process own?" | Not studied | H |
| Process lifecycle, zombies, orphans | `AgentProcessManager.stop` (join → terminate → kill) | Kill the UI with `kill <pid>`; check `ps` for leftovers | OS process management | Not studied | M |
| `spawn` start method, `__main__` guard | `benchmark_communication.py`, `main.py` | Remove the guard in a copy and observe the error | Python multiprocessing gotcha | Not studied | M |
| IP, localhost/loopback, ports | `transport.py` (`127.0.0.1`, port 0) | `lsof -iTCP -sTCP:LISTEN` while the UI runs | Networking basics | Not studied | H |
| Sockets, client–server | `examples/tcp_server.py`, `tcp_client.py` | Retype the example from memory | Networking basics | Not studied | H |
| TCP: handshake, reliable ordered byte stream | `examples/tcp_client.py` docstring | Capture the handshake with `sudo tcpdump -i lo0 port 50007` | Classic networking question | Not studied | H |
| UDP vs TCP | not implemented (only discussed) | Write down 3 differences; when would agents use UDP? | Classic networking question | Not studied | M |
| Message framing | `FrameDecoder`, `test_split_across_reads_at_every_position` | Send one message one byte at a time and watch it reassemble | Very common bug in real systems | Not studied | H |
| Serialization (JSON) vs pickle safety | `protocol.encode/decode` | Explain why `pickle.loads` on network data is dangerous | Security awareness | Not studied | H |
| Application protocols and versioning | `protocol.py` envelope, `PROTOCOL_VERSION` | Add a field; decide whether it needs a new version | API design | Not studied | M |
| Request–response and correlation ids | `correlation_id` chain | Trace one move in a JSONL log (`log_path=`) | Debugging distributed systems | Not studied | M |
| Blocking vs non-blocking, timeouts | `receive(timeout)`, `begin_tick/tick_ready/finish_tick` | Set `proposal_timeout=0.001` and see NO_PROPOSAL | Responsiveness, systems design | Not studied | H |
| Threads + queue (producer/consumer) | reader threads → `inbox` → owner thread | Explain why the owner thread needs no lock around the simulation | Concurrency design | Not studied | H |
| State ownership / authoritative state | `SimulationServer` docstring | Explain why agents can't move themselves | Distributed systems design | Not studied | H |
| Versioning and stale data | `environment_version`, `tick_id` checks | Edit the map during a run; watch `stale_version` rejections | Consistency | Not studied | M |
| Duplicate detection, idempotency | `AgentLink.remember`, one proposal per tick | Send a proposal twice with `RawClient`; check the agent moved once | At-least-once vs exactly-once | Not studied | H |
| Failure detection, heartbeats | `server.health`, `_heartbeat` | Pause a worker (`kill -STOP <pid>`); watch it become unresponsive | "A timeout is not proof of a crash" | Not studied | M |
| Latency, throughput, RTT | `metrics.py`, benchmark tables | Explain why RTT ≠ one-way latency | Performance questions | Not studied | M |
| Observability (structured events) | `CommEvent`, recent-message log | Read the UI's message log during a vertex conflict | Production debugging | Not studied | M |
| Fault injection | `WorkerConfig.crash_at_tick`, `delay_at_tick` | Add a new fault (drop every 3rd proposal) | Reliability engineering | Not studied | M |
| Integration testing with real sockets | `tests/test_communication.py` | Make one test flaky with a `sleep`; then fix it with an event | Testing distributed code | Not studied | M |
| Backpressure | `TcpServer.send` timeout (not exercised) | Read about what happens when a client stops reading | Systems design | Not studied | L |
| Consensus, HTTP, TLS, authentication | **not implemented** (V5+ topics) | — | Distributed systems interviews | Not studied | L |

## Suggested study order

1. BFS → hash sets → path reconstruction (V2, already introduced).
2. Processes vs threads → GIL (V3 concurrency benchmark).
3. Sockets → TCP → framing (V4 examples, then `FrameDecoder`).
4. Deadlock → wait-for graphs (V3 scenario C).
5. State ownership → stale data → idempotency (V4 server).
