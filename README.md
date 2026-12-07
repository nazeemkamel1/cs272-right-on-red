# Right-on-Red Connected Driving

An ego car waits at a red light to turn right while a corner building hides the cross traffic. It learns when to ask connected cars for their intent, and it chooses when to go using a learned world model of the intersection.

## Setup

```
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python -m pytest -q
```

## Running the pipeline

Run these in order from the repository root.

```
# 1. Check that free information beats no information
.venv/bin/python -m experiments.gate1 --episodes 200

# 2. Collect episodes (train and val splits)
.venv/bin/python -m experiments.collect_data --out data/real/v3 --train 6000 --val 400

# 3. Train the world model (writes models/world_model.pt)
.venv/bin/python -m experiments.train_world_model --data data/real/v3 --out models/world_model \
  --steps 50000 --free-nats 0.3 --msg-scale 5

# 4. Evaluate the planner with and without communication, then summarize
.venv/bin/python -m experiments.evaluate --model models/world_model.pt --episodes 600 --seed 50000 \
  --csv results/confirm/eval_50000.csv
.venv/bin/python -m experiments.summarize results/confirm/eval_*.csv > results/confirm/summary.csv

# 5. Train the request policy, one run per seed
for s in 0 1 2; do
  .venv/bin/python -m experiments.train_request_policy --model models/world_model.pt --seed $s --out models/request_seed$s
done

# 6. Sweep the request cost, then plot
.venv/bin/python -m experiments.sweep --model models/world_model.pt \
  --policies models/request_seed0.pt models/request_seed1.pt models/request_seed2.pt \
  --seed 30000 --csv results/sweep.csv
.venv/bin/python -m experiments.plot_tradeoff --csv results/sweep.csv --out results/tradeoff
```

Every script lists its remaining options with `--help`.

To render one episode as a GIF (or `--show` for the live window):

```
.venv/bin/python -m experiments.render_episode --driver intent --seed 40001 --out episode.gif
```

## Where things are

| What | Where | Contents |
|---|---|---|
| Environment code | `env/` | The right-on-red intersection environment, the building and line of sight, intent and message definitions, and the hand-coded gap driver |
| Agent code | `agent/` | The world model (`world_model/`), the planner (`planner/`), the request policy and its training environment (`request/`), and the driving loop |
| Trained models | `models/` | World model checkpoints, request policy checkpoints and training logs |
| Results | `results/` | `confirm/summary.csv` is the main comparison (600 episodes), `confirm/eval_*.csv` are its per-episode files, `select/` holds the runs used to choose the model and look-ahead, `sweep.csv` and `tradeoff.png` are the request cost sweep |
| Raw data | `data/` | Logged episodes (`.npz`) used to train the world model |

Raw data download: TO BE FILLED IN (the data is too large for git).
