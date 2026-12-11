# Distributed Autonomous Intelligence System

Domain: Edge Intelligence. A long-term project building toward distributed
autonomous agents. Each version adds one capability on top of a tested core.

| Version | Status | Capability |
|---|---|---|
| V1 — Virtual Environment Engine | **done** | Editable 2D grid world: obstacles, start, goal, validation, stats |
| V2 — Single Autonomous Agent | **done (in review)** | One agent that plans with BFS / Dijkstra / A* and executes its route; benchmark suite |
| V3+ | planned | See [Roadmap](#roadmap). Nothing below that heading is implemented. |

---

## What V2 adds

- **Agent** with an identity, position, destination, planned path and an explicit
  state machine (`Idle → Planning → Ready → Moving → Arrived`, or `Unreachable`).
  It moves only in four directions, never leaves the grid or enters an obstacle,
  executes its route one move at a time, and can reset to its start.
- **Three pathfinding algorithms**, written from scratch on the standard library:
  BFS (`collections.deque`), Dijkstra (`heapq`), A* (`heapq` + Manhattan heuristic).
  All return the same `SearchResult` (path, cost, explored nodes, planning time).
- **Safe re-planning**: if the environment changes after a path is planned, the
  plan is invalidated and the agent stops before taking another step.
- **Evaluation harness** with seeded, reproducible scenarios and median timings,
  plus a weighted-terrain experiment that separates *shortest* from *cheapest*.
- **Interactive navigation** in the Pygame app. Every V1 editing control still works.

## Architecture

```
  main.py ──► gridworld/app.py ............. Pygame: input, navigation timer, drawing
                 │         │          │
          edits  │   plan/ │  compare │
                 │   step  ▼          ▼
                 │     agent.py    evaluation.py ◄── benchmark.py
                 │         │          │
                 │         ▼          ▼
                 │      pathfinding.py ............ BFS / Dijkstra / A* (read-only)
                 │              │
                 ▼              ▼
              environment.py ...................... grid, rules, neighbors(), version
```

Arrows point from a module to what it depends on. Everything below `app.py`
is plain Python with **no Pygame import**, so agents, algorithms and benchmarks
run headless (tests, scripts, future services).

| File | Responsibility |
|---|---|
| `gridworld/environment.py` | Grid model and rules (V1). V2 added `version` (change counter), `neighbors()` and `Direction`. |
| `gridworld/pathfinding.py` | `bfs`, `dijkstra`, `astar`, `SearchResult`, `CostMap`, path helpers, `ALGORITHMS` registry. |
| `gridworld/agent.py` | `Agent` + `AgentState`: planning, step-by-step execution, movement rules, invalidation. |
| `gridworld/evaluation.py` | Reproducible `Scenario`s, `compare_algorithms`, benchmark runner, consistency checks, Markdown table. |
| `gridworld/app.py` | Pygame editor + navigation viewer. Calls the modules above; holds no rules of its own. |
| `main.py` | Launches the app. |
| `benchmark.py` | Runs the benchmark suite from the command line. |
| `tests/` | `unittest` suites for environment, pathfinding, agent and evaluation. |

## Install

Python 3.10+ (developed on 3.14, macOS / Apple Silicon).

```bash
cd Distrubuted-autonomous-agents
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # pygame-ce, a drop-in Pygame fork (still `import pygame`)
```

## Run

```bash
python main.py                       # 20 x 20 grid
python main.py --rows 40 --cols 60   # 2..100 each
python benchmark.py                  # benchmark suite (no window)
python benchmark.py --repeats 31
python -m unittest discover -s tests -v
```

Quick start in the app: press `2` and click a cell to set the start, `3` and click
to set the goal, `G` for random obstacles, then `Space` to plan and go.

### Controls

| Editing (V1) | | Navigation (V2) | |
|---|---|---|---|
| `1` / `2` / `3` | mode: obstacle / start / goal | `A` | cycle algorithm (BFS → Dijkstra → A*) |
| Left click (drag) | apply mode / paint obstacles | `P` | plan path (and refresh comparison) |
| Right click | erase cell | `Space` | start / pause / resume (plans first if needed) |
| `G` | random obstacles | `N` | single step (pauses) |
| `[` / `]` | random density − / + | `X` | reset agent to start |
| `C` | clear obstacles | `-` / `=` | speed − / + (1–60 moves/s) |
| `R` | reset environment | `E` | show / hide explored cells |
| Arrows | add/remove rows (↑↓) and columns (→←) | `Esc` / `Q` | quit |

On the grid, light blue cells were explored by the search, orange cells are the
planned path, and the blue circle is the agent. The side panel shows the agent's
state, path progress, planning time and frame draw time. These are separate
numbers: planning time is measured inside the search, while animation speed is
set only by the speed setting. The comparison table runs all three algorithms
on the same start and goal.

Rules in the UI: you cannot place an obstacle on the start, the goal or the
agent. Any edit made after planning invalidates the plan and stops navigation.
Press `P` to re-plan from the agent's current position. If the goal cannot be
reached, or the start or goal is missing, the panel says so in red.

## Use it from code

```python
from gridworld import GridEnvironment
from gridworld.agent import Agent
from gridworld.pathfinding import astar, CostMap

env = GridEnvironment(20, 20)
env.generate_random_obstacles(0.25, seed=1)
env.remove_obstacle((0, 0)); env.remove_obstacle((19, 19))

agent = Agent("agent-1", env, start=(0, 0), goal=(19, 19))
result = agent.plan("A*")            # or "BFS", "Dijkstra"
print(result.found, result.path_length, result.nodes_explored, result.time_ms)
while agent.step():                  # one move per call
    pass
print(agent.state)                   # AgentState.ARRIVED

# Weighted terrain: entering (5, 5) costs 10 instead of 1.
astar(env, (0, 0), (19, 19), CostMap({(5, 5): 10.0}))
```

## Algorithms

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

## Benchmark methodology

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

### Results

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
python -m unittest discover -s tests -v
```

| Suite | Covers |
|---|---|
| `test_environment.py` | V1 behaviour (unchanged), plus `version` and `neighbors()` |
| `test_pathfinding.py` | hand-computed optimal answers; a **brute-force oracle** (enumerates every simple path on random tiny grids, sharing no code with the algorithms) for uniform and weighted costs; unreachable goals, start = goal, obstacle endpoints, out-of-bounds input, environment not modified, determinism, no node expanded twice |
| `test_agent.py` | initialisation, legal/illegal moves, boundaries, obstacles, state transitions, full execution, invalidation after edits, re-planning, reset |
| `test_evaluation.py` | deterministic scenario generation, scenario properties, harness output, consistency checker |

The tests were themselves checked by planting bugs (mutation testing) and
confirming the suite fails: BFS turned into DFS, an inadmissible A* heuristic,
a missing stale-entry skip, and disabled plan invalidation were each caught.

## Known limitations

- Only 4-directional movement; no diagonals.
- Weighted terrain exists in code and benchmarks only. The editor does not
  paint costs, by design, to keep V1's editor simple.
- Any environment edit invalidates the plan, even one far from the path. This
  is conservative and simple. A finer check (does the edit touch the remaining
  path?) is possible later.
- Planning runs on the UI thread. Pressing `P` on a 100×100 grid takes about
  90 ms (one-off), most of it the 3-algorithm comparison. Rendering during
  navigation uses a cached grid surface (under 1 ms per frame).
- The comparison panel uses 3 timed runs per algorithm, and numbers under
  about 0.1 ms are noisy. Use `benchmark.py` for reliable figures.
- Search results store every explored node for visualisation, which adds O(V)
  memory and a small constant overhead, equally for every algorithm.
- The Pygame UI is verified by scripted headless checks and manual runs, not by
  automated unit tests.

## Roadmap

Planned only. **None of this is implemented.**

- **V3 — Multiple agents:** several agents in one environment, collision
  avoidance, simple coordination.
- **Later:** reinforcement learning, learned world models, distributed agents
  communicating over a network, edge inference, and physical/robotic deployment.
