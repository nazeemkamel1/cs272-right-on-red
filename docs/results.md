# Results log

Numbers from each experiment, in the order we ran them. Raw files are in `results/` and `models/`. Returns are mean per episode, with standard error where we have it.

## Summary

Final scenario: right turn on red, a building hides the west arm, cross cars at 10 m/s. Rewards: arrive +1, crash -5, -0.01 per step.

Planner with the world model, 600 new episodes (seeds 50000+, same episodes for each row):

| Communication | Return | Collision | Success | Requests | Bits |
|---|---|---|---|---|---|
| None | 0.28 ± 0.05 | 4.3% | 95.7% | 0 | 0 |
| Random | 0.40 ± 0.04 | 2.5% | 97.5% | 3.6 | 7.3 |
| Both regions every step | 0.45 ± 0.03 | 1.8% | 98.2% | 8.9 | 17.7 |

Paired, every step minus none: return +0.17 ± 0.05, collisions -2.5 ± 0.8 points.

The per-episode files are in `results/confirm/`. This table is `results/confirm/table.md` with the numbers rounded, and it can be rebuilt with:

```
python -m experiments.summarize results/confirm/eval_*.csv
```

Hand-coded driver on the same episodes: seeing only visible cars -1.10 return with 27.7% collisions, knowing everything 0.33 with 0% collisions and 9.3% timeouts.

One episode inside the model (seed 20011). Share of 200 imagined "go now" futures that end in a crash while the ego waits at the line:

| Time | Without asking | Told "straight" by both regions |
|---|---|---|
| 4.6 s | 32% | 92% |
| 5.0 s | 50% | 98% |
| 5.4 s | 85% | 76% |
| 5.8 s | 2% | 4% |
| Goes at | 6.8 s | 6.4 s |

- Communication cuts planner collisions from 4.3% to 1.8%.
- The planner is already careful without it (4% collisions against 28% for the hand-coded driver that sees the same thing).
- The gain depends on the model: one of the four setups in section 5 showed none.
- The learned request policy (section 6) does not beat never asking.

## 1. Oracle check with the hand-coded driver

The gap driver stops at the line and goes when no relevant car is within 4 s of the conflict point. "None" sees only visible cars, "intent" asks both regions each step while waiting, "oracle" knows every car's position and intent.

First scenario (traffic from both arms, even intent mix), 200 episodes:

| Mode | Return | Collision | Success |
|---|---|---|---|
| none | 0.05 | 9.0% | 91.0% |
| intent | -0.08 | 9.5% | 90.0% |
| oracle | 0.29 | 4.5% | 95.5% |

No clear gap. East cars turning left crashed into west cars and left wrecks that even the oracle hit.

After changing to west-arm traffic only and 60% straight, cars at about 8 m/s, 300 episodes:

| Mode | Return | Collision | Success | Timeout |
|---|---|---|---|---|
| none | -0.14 | 11.0% | 86.7% | 2.3% |
| intent | 0.17 | 0% | 81.7% | 18.3% |
| oracle | 0.32 | 0% | 89.7% | 10.3% |

Final scenario (cars at 10 m/s, the lane limit), 300 episodes, seeds 40000+:

| Mode | Return | Collision | Success | Time (s) | Requests |
|---|---|---|---|---|---|
| none | -1.11 ± 0.15 | 27.3% | 70.3% | 9.3 | 0 |
| intent | 0.25 ± 0.03 | 0% | 86.7% | 11.3 | 48.3 |
| oracle | 0.31 ± 0.03 | 0% | 89.3% | 10.7 | 0 |

The trips that neither crash nor succeed are timeouts: the driver waits for a gap that does not come within 20 s.

## 2. Scenario tuning (hand-coded driver, 300 episodes per setting, seeds 40000+)

Collision rate of the "none" driver. Intent and oracle stayed at 0% unless noted.

| Setting | None collisions | Note |
|---|---|---|
| Base (8 m/s) | 11.0% | |
| Spawn probability 0.8 or 1.0 | 11.0% | No effect, a 15 m spacing rule caps density |
| Sensor range 30 or 20 m | 11.0% | No effect, the building already limits sight |
| Sensor range 15 m | 21.3% | Intent driver times out 19.3% |
| Building closer to the road | 13 to 16% | Cars clip the building in 38 to 52% of episodes |
| Cars at 9 m/s | 20.7% | |
| Cars at 10 m/s | 27.3% | Chosen |
| Cars at 12 m/s, limit raised | 30.3% | Oracle starts to collide (0.7%) |
| Cars at 14 m/s, limit raised | 41.0% | Oracle 1.3%, intent 1.3% |

The building cannot move closer: left-turning cars pass within about 0.2 m of its corner. Sight distance with the ego stopped is about 24 m from the conflict point.

Raw: `results/tuning/`.

## 3. World model

Validation numbers at 50,000 steps. Reward baseline is the error of always predicting the mean reward.

| Data | Free nats | Obs loss | Reward loss | Reward baseline | Msg accuracy | Accuracy on known intents |
|---|---|---|---|---|---|---|
| v1 (3,000 episodes, 8 m/s) | 1.0 | 0.062 | 0.020 | 0.035 | 0.82 | 0.86 |
| v2 (6,000 episodes, six request patterns) | 1.0 | 0.057 | 0.013 | 0.027 | 0.93 | 0.96 |
| v2 | 0.3 | 0.054 | 0.013 | 0.027 | 0.93 | 0.96 |

On v1 the model could separate recorded crashes from safe turns when scoring the recorded actions (AUC 0.94 with replies, 0.91 without).

Things we learned on a small practice problem before the real environment existed:
- The model ignored replies until about 10,000 training steps. Weighting the message loss 5x made it learn this sooner.
- Trained only on episodes where every car was announced by a reply, the model never imagined a car it had not been told about. Mixing in episodes with few or no requests fixed it.

## 4. Planner on the real environment

100 episodes, seeds 20000+, old scenario (8 m/s). "Full" asks both regions every step while waiting.

Before the commit rule (planner could change its mind after starting):

| Model | Communication | Return | Collision | Success |
|---|---|---|---|---|
| v1, free nats 1.0 | none | -1.68 | 34% | 61% |
| v1, free nats 1.0 | full | -2.25 | 44% | 55% |
| v1, free nats 0.3 | none | -0.70 | 16% | 74% |
| v1, free nats 0.3 | full | -1.99 | 37% | 50% |

In all 50 episodes we looked at, the planner chose to go and then went back to waiting, about 7 times per episode, and was hit while stopped in the intersection.

After the commit rule (once it goes, it keeps going):

| Model | Communication | Return | Collision | Success | Requests |
|---|---|---|---|---|---|
| v1, free nats 1.0 | none | -0.26 | 14% | 86% | 0 |
| v1, free nats 1.0 | full | -0.04 | 10% | 91% | 11.2 |
| v1, free nats 1.0 | random | -0.17 | 12% | 87% | 3.8 |
| v2, free nats 0.3 | none | 0.15 | 7% | 94% | 0 |
| v2, free nats 0.3 | full | 0.27 | 5% | 96% | 9.9 |
| v2, free nats 0.3 | random | 0.10 | 8% | 94% | 3.1 |

Larger paired run, v2 model with free nats 0.3, 600 episodes on the same seeds:

| | Return | Collision | Success |
|---|---|---|---|
| none | -0.03 ± 0.07 | 10.0% | 90.7% |
| full | 0.14 ± 0.06 | 6.8% | 93.5% |
| full minus none | +0.17 ± 0.07 | -3.2 ± 1.1 points | +2.8 points |

What the crashes were (600 episodes):

| Car that hit the ego, at the moment the planner committed | none | full |
|---|---|---|
| Hidden, lead car of the near region, about 26 m out | 40 | 20 |
| Hidden behind another near car | 4 | 1 |
| Visible, slow, about 9.5 m out | 16 | 20 |

Why the planner went after a "straight" reply: with a 30-step horizon, a plan that waits for the car to pass cannot reach the arrival reward, so going now was compared with never arriving. A longer horizon was the fix we tested (section 5).

Rule drivers on the true simulator, for reference (600 episodes): oracle gap rule 0.375 with no crashes; knowing only the lead car's distance 0.360 with no crashes; visible cars only -0.176 with 11.8% crashes.

Raw: `results/old_runs/`, scripts in `results/planner_diagnosis/`.

## 5. New scenario (10 m/s)

Data v3: 6,000 training episodes, 4,033 arrived, 1,236 crashed, 731 timed out.

World model validation at 50,000 steps on v3:

| Free nats | Obs loss | Reward loss | Reward baseline | Msg accuracy | Accuracy on known intents |
|---|---|---|---|---|---|
| 1.0 | 0.058 | 0.015 | 0.041 | 0.92 | 0.96 |
| 0.3 | 0.057 | 0.014 | 0.041 | 0.92 | 0.95 |

Planner comparison, 400 episodes on the same seeds (20000+). "Full" asks both regions every step while waiting, "random" asks at random. Horizon is the planner look-ahead in steps.

| Free nats | Horizon | Communication | Return | Collision | Success | Requests |
|---|---|---|---|---|---|---|
| 1.0 | 30 | none | 0.26 ± 0.06 | 5.0% | 95.0% | 0 |
| 1.0 | 30 | full | 0.39 ± 0.05 | 2.8% | 97.5% | 8.5 |
| 1.0 | 30 | random | 0.31 ± 0.06 | 4.2% | 95.8% | 2.6 |
| 1.0 | 50 | none | 0.45 ± 0.04 | 1.8% | 98.5% | 0 |
| 1.0 | 50 | full | 0.39 ± 0.05 | 2.8% | 97.5% | 9.4 |
| 1.0 | 50 | random | 0.40 ± 0.05 | 2.5% | 97.5% | 3.2 |
| 0.3 | 30 | none | 0.09 ± 0.08 | 7.5% | 92.5% | 0 |
| 0.3 | 30 | full | 0.45 ± 0.04 | 1.8% | 98.2% | 9.2 |
| 0.3 | 30 | random | 0.35 ± 0.05 | 3.2% | 96.8% | 3.5 |
| 0.3 | 50 | none | 0.29 ± 0.06 | 4.0% | 96.0% | 0 |
| 0.3 | 50 | full | 0.50 ± 0.03 | 0.8% | 99.2% | 10.1 |
| 0.3 | 50 | random | 0.39 ± 0.05 | 2.5% | 97.8% | 3.9 |

Paired difference, full minus none:

| Free nats | Horizon | Return | Collision |
|---|---|---|---|
| 1.0 | 30 | +0.13 ± 0.05 | -2.2 ± 0.9 points |
| 1.0 | 50 | -0.06 ± 0.04 | +1.0 ± 0.7 points |
| 0.3 | 30 | +0.36 ± 0.08 | -5.8 ± 1.3 points |
| 0.3 | 50 | +0.21 ± 0.06 | -3.3 ± 1.1 points |

Hand-coded driver on the same 400 seeds: none -1.44 ± 0.14 with 33.2% collisions, oracle 0.33 ± 0.02 with no collisions and 7.5% timeouts.

Notes:
- Without any communication the planner crashes far less than the hand-coded driver that sees only visible cars (2 to 8% against 33%). The world model has learned that a car may be hidden behind the building and waits accordingly.
- The longer horizon lowers collisions for both models without communication.
- With free nats 1.0 and horizon 50, communication did not help. The result depends on the model.
- We use the free nats 0.3 model (slightly lower validation losses) with horizon 50 for the request policy. It gave the best return with full communication. These seeds were used to choose it, so the final sweep uses different seeds.

Raw: `models/real3_*_eval_*.csv`.

Confirmation on new seeds. The setup above was chosen on seeds 20000+, so we ran it again on 600 episodes with seeds 50000+ that had not been used for anything:

| Communication | Return | Collision | Success | Requests | Bits |
|---|---|---|---|---|---|
| none | 0.28 ± 0.05 | 4.3% | 95.7% | 0 | 0 |
| random | 0.40 ± 0.04 | 2.5% | 97.5% | 3.6 | 7.3 |
| full | 0.45 ± 0.03 | 1.8% | 98.2% | 8.9 | 17.7 |

Paired, full minus none: return +0.17 ± 0.05, collisions -2.5 ± 0.8 points. Random minus none: return +0.12 ± 0.05, collisions -1.8 ± 0.8 points.

Hand-coded driver on the same 600 seeds: none -1.10 ± 0.11 with 27.7% collisions; oracle 0.33 ± 0.02 with no collisions and 9.3% timeouts.

The gap holds on new seeds, a little smaller than on the seeds used for the choice (4.0% to 0.8% there). These are the numbers to report.

Raw: `results/confirm/`.

## 6. Request policy and cost sweep

Three PPO policies (seeds 0 to 2), 30,000 steps each, on the free nats 0.3 model with horizon 50. Sweep: 100 episodes on new seeds (30000+), the same episodes for every method. RL and random rows are the mean over the three policies; random asks at the same rate as the RL policy it is matched to.

| Method | c | Driving return | Return minus cost | Collision | Requests |
|---|---|---|---|---|---|
| none | any | 0.42 ± 0.08 | 0.42 | 2% | 0 |
| full | 0.003 | 0.50 ± 0.06 | 0.47 | 1% | 8.6 |
| full | 0.01 | 0.50 | 0.41 | 1% | 8.6 |
| full | 0.03 | 0.50 | 0.24 | 1% | 8.6 |
| full | 0.1 | 0.50 | -0.37 | 1% | 8.6 |
| RL | 0.003 | 0.42 | 0.42 | 2.0% | 0.74 |
| RL | 0.01 | 0.42 | 0.42 | 2.0% | 0.58 |
| RL | 0.03 | 0.42 | 0.41 | 2.0% | 0.45 |
| RL | 0.1 | 0.42 | 0.38 | 2.0% | 0.37 |
| random | 0.003 | 0.44 | 0.44 | 1.7% | 0.77 |
| random | 0.01 | 0.38 | 0.37 | 2.7% | 0.60 |
| random | 0.03 | 0.38 | 0.36 | 2.7% | 0.50 |
| random | 0.1 | 0.44 | 0.40 | 1.7% | 0.38 |

Notes:
- The RL policy asks less as the cost goes up (0.74 to 0.37 requests), so it uses the cost input. The three seeds differ a lot: about 1.2, 0.3 and 0.1 requests per episode.
- Its driving result is the same as never asking: the same 2 crashes in 100 episodes for every policy and cost. The few requests it makes did not change an outcome.
- Full and none differ by one crash in 100 episodes here, which is within noise. 100 episodes is too few to measure a difference of a few percent.
- At the lowest cost, asking every step costs about 0.03 per episode and section 5 measured a gain of about 0.2, so the best policy there should ask often. PPO did not find this.

Raw: `results/sweep.csv`, plot `results/tradeoff.png`.
