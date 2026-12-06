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
| Environment (`right-on-red-v0`) | | `env/right_on_red_env.py`, `env/vehicles.py`, `env/occlusion.py` |
| Track B: world model and planner | TBD | `agent/world_model/`, `agent/planner/` |
| Experiment scripts | | `experiments/` |
| Trained models | | `models/` |
| Raw data | | `data/` |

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
