# Right-on-Red Connected Driving

An ego car waits to turn right on red while a corner building hides the cross traffic. It learns when and what to ask connected cars, and plans with a learned world model. The original project plan is in `docs/project-plan.md`. The current design (observation layout, messages, rewards, data format) is in `docs/design.md`.

## Setup

```
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python -m pytest -q
```

## Layout

| Part | Owner | Where |
|---|---|---|
| Track A: environment and request policy | TBD | `env/`, `agent/request/`, `agent/drivers/`, data collection |
| Environment (`right-on-red-v0`) | | `env/right_on_red_env.py`, `env/vehicles.py`, `env/occlusion.py`, `env/gap_driver.py` |
| Track B: world model and planner | TBD | `agent/world_model/`, `agent/planner/` |
| Experiment scripts | | `experiments/` |
| Trained models | | `models/` |
| Raw data | | `data/` |

## Oracle check and real data

The first command compares the gap driver with no information, intent replies and the true intents on the same 200 episodes. The second logs episodes from the noisy driver for the world model:

```
.venv/bin/python -m experiments.gate1 --episodes 200
.venv/bin/python -m experiments.collect_data --out data/real/v1 --train 3000 --val 300
```

## Toy data

The world model can be developed before the real environment is ready. This writes toy episodes to `data/toy/v2/train` and `data/toy/v2/val`:

```
.venv/bin/python -m experiments.make_toy_data --out data/toy/v2
```

## World model checks

After training, this scores a checkpoint on the held-out toy episodes and saves plots next to the numbers:

```
.venv/bin/python -m experiments.check_world_model --model models/toy_rssm.pt --data data/toy/v2/val --out models/toy_checks
```
