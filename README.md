# Distributed Autonomous Intelligence System — V1: Virtual Environment Engine

An interactive 2D grid world: free cells, obstacles, a start and a goal.
It is the base that later autonomous agents will run in.

The environment logic (`gridworld/environment.py`) is plain Python with no
Pygame dependency, so agents, training code and services can use it directly.
Pygame is used only for the interactive editor.

## Requirements

- macOS (also works on Linux/Windows)
- Python 3.10+ (tested on 3.14)

## Install

```bash
cd Distrubuted-autonomous-agents
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs **pygame-ce**, a maintained drop-in fork of Pygame
(still `import pygame`) that ships prebuilt wheels for current Python versions on
macOS, including Apple Silicon.

## Run

```bash
python main.py                    # 20 x 20 grid
python main.py --rows 15 --cols 30
```

Dimensions must be between 2 and 100.

### Controls

| Input             | Action                                        |
|-------------------|-----------------------------------------------|
| `1` / `2` / `3`   | Edit mode: obstacle / start / goal            |
| Left click        | Apply mode (drag to paint/erase obstacles)    |
| Right click       | Erase cell (obstacle, start or goal)          |
| `G`               | Generate random obstacles                     |
| `[` / `]`         | Decrease / increase random density            |
| `C`               | Clear obstacles                               |
| `R`               | Reset environment                             |
| `Up` / `Down`     | Add / remove a row                            |
| `Right` / `Left`  | Add / remove a column                         |
| `Esc` / `Q`       | Quit                                          |

Invalid actions (start on goal, obstacle on start, start on an obstacle, ...)
are refused, and the reason is shown in the side panel.

## Use the environment from code

```python
from gridworld import GridEnvironment

env = GridEnvironment(rows=10, cols=10)
env.set_start((0, 0))
env.set_goal((9, 9))
env.generate_random_obstacles(density=0.3, seed=42)
print(env.stats())
grid = env.to_matrix()   # list[list[int]], 0 = free, 1 = obstacle
```

Coordinates are `(row, col)`, zero-indexed from the top-left.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Project layout

```
main.py                     entry point (CLI arguments, launches the UI)
gridworld/environment.py    environment model and rules (no Pygame)
gridworld/app.py            Pygame rendering and input handling
tests/test_environment.py   unit tests for the environment
```
