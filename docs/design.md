# Design note

## 1. Overview

The ego car waits at a red light and wants to turn right. A building on the corner hides the cars coming from the west. The ego can ask connected cars for information, and each request has a cost. We want it to learn when and what to ask.

The environment is in `env/`, the request policy in `agent/request/`, and the world model and planner in `agent/world_model/` and `agent/planner/`. They meet at the types and the observation layout below.

## 2. Scenario facts

We checked these in highway-env 1.12.2. Where it differs from the original write-up, we follow the installed version.

- Corners are numbered 0 = south, 1 = west, 2 = north, 3 = east. On screen, south is +y.
- The ego starts on `("o0", "ir0", 0)` and uses `destination: "o3"`. Its route is `("o0","ir0",0)`, `("ir0","il3",None)`, `("il3","o3",None)`. Only speed is controlled. Steering follows the route.
- Ego actions are `Discrete(3)`: 0 slower, 1 idle, 2 faster (target speeds 0, 4.5, 9).
- Road A is horizontal (west and east arms). Road B is the ego's road and is red for the whole episode. All background traffic spawns on road A, on the west arm only (`spawn_arms` is `[1]`). With cars on both arms, east cars turning left crossed the west cars' lane and the cars crashed into each other, leaving wrecks in the intersection.
- The only stream that can hit the ego is west-arm cars going straight. West-arm cars that turn never cross the ego's path. This is why all the region requests are about the west arm.
- The default IDM drivers slow down for the ego, which shrinks the gap between knowing and not knowing. So we use background cars that do not yield.
- Background cars spawn at 10 m/s, the lane speed limit. With the ego stopped at the line, a west-arm car first becomes visible about 24 m from the conflict point.
- Policy frequency is 5 Hz, simulation frequency 15 Hz, episode length 20 s.

## 3. Shared types

| File | Contents |
|---|---|
| `env/intent.py` | `Intent` (RIGHT=0, STRAIGHT=1, LEFT=2), `EMPTY_CLASS = 3`, `N_INTENT_CLASSES = 4` |
| `env/messages.py` | `Region` (NEAR, FAR), `RequestKind` (INTENT, VIEW), `Status` (NOT_ASKED=0, EMPTY=1, CONTENT=2), `Reply`, `INTENT_BITS = 2`, `FLOAT_BITS = 32` |
| `env/observation.py` | the size constants below, `split_obs`, the slice constants |

`EMPTY_CLASS` is the fourth class for region-level labels and predictions ("no car there"). Nobody else should define these sizes again.

## 4. Observation layout

The observation is a flat float32 vector of length `OBS_DIM`. Everything is in intersection-relative coordinates.

| Constant | Value | Meaning |
|---|---|---|
| `N_SLOTS` | 4 | visible-car slots |
| `EGO_DIM` | 4 | ego block |
| `SLOT_DIM` | 5 | floats per slot |
| `CORE_DIM` | 24 | `EGO_DIM + N_SLOTS * SLOT_DIM`, the world model's `obs` input |
| `N_REGIONS` | 2 | NEAR and FAR |
| `VIEW_DIM` | 20 | `N_SLOTS * SLOT_DIM`, floats in a view reply |
| `REGION_MSG_DIM` | 29 | `9 + VIEW_DIM` |
| `MSG_DIM` | 58 | `N_REGIONS * REGION_MSG_DIM`, the world model's `msg` input |
| `OBS_DIM` | 82 | `CORE_DIM + MSG_DIM` |
| `VIEW_BITS` | 640 | `FLOAT_BITS * VIEW_DIM` |

| Indices | Contents |
|---|---|
| 0 | distance to the stop line, `(y - 11) / 100` |
| 1 | turn progress, 0 to 1 |
| 2 | speed / 10 |
| 3 | stopped-yet flag, 0 or 1 |
| 4 to 23 | four slots of 5 floats: present, dist / 100, speed / 10, approach (0 west, 1 east), time to conflict / 20 |
| 24 to 52 | message block for NEAR |
| 53 to 81 | message block for FAR |

Slots only hold visible cars, sorted by time to conflict. Unused slots are all zeros. A hidden car must never change the observation.

Each 29-float message block is laid out as:

| Offset | Contents |
|---|---|
| 0 to 2 | intent status one-hot (NOT_ASKED, EMPTY, CONTENT) |
| 3 to 5 | intent one-hot (RIGHT, STRAIGHT, LEFT) |
| 6 to 8 | view status one-hot |
| 9 to 28 | view vector, in the same slot format |

NOT_ASKED is `[1,0,0]` with a zero payload. EMPTY is `[0,1,0]` with a zero payload. CONTENT is `[0,0,1]` with the payload filled in. The three are always different, even when the payload is zero. `split_obs(obs)` returns `(obs[OBS_CORE], obs[OBS_MSG])`.

## 5. Requests and replies

NEAR and FAR are distance bands on the west arm only, measured along the car's lane to the conflict point. NEAR is closer than 40 m (about the next 4 s of arrivals at 10 m/s). FAR is everything from 40 m to the end of the arm. We ask about a region and not a car ID, because asking for a specific car would show that a hidden car exists.

Regions are used in four places: the target of `env.request(target, kind)`, the two message blocks in the observation, the output of the world model's `message_probs`, and the `true_intent` labels in the data. The request policy's actions are {none, ask NEAR, ask FAR}. All requests in the experiments are intent requests.

Rules for replies:

- The lead car in the region (closest to the conflict point) answers. A turning car in front can hide a straight car behind it. We accept this, because one answerer keeps the reply short and does not reveal how many cars are there.
- An EMPTY reply costs 2 bits, the same as an intent reply. A reply has four possible values (right, straight, left, empty), so it needs 2 bits. A free "empty" would also let the ego probe for hidden cars at no cost.
- A reply only lasts one step. It shows up in the observation of the step it was asked in and is gone after the next `step()`. Remembering it is the world model's job. Keeping it would mean tracking which car it was about as cars move between regions.
- A view reply is the lead car's own occlusion-masked list of up to four cars, in the slot format (no intents). It excludes the lead car itself and the ego. It costs `VIEW_DIM` floats, which is 640 bits. An EMPTY answer to a view request also costs 640 bits. The environment still accepts a view request, but nothing in the experiments uses it.
- No simulation time passes during a request.
- The west-car intent mix is 0.2 right, 0.6 straight, 0.2 left (`intent_probs`). It was 1/3 each at first. We raised the straight share so that missing information matters more (see `experiments/gate1.py`).

## 6. Rewards and episode end

| Event | Reward |
|---|---|
| Success (ego 15 m into the exit road) | +1 |
| Crash (ends the episode) | -5 |
| Every step | -0.01 |
| Stop violation | -0.5 |

There is no extra penalty for a timeout. Waiting the full 20 s costs 20 x 5 x 0.01 = 1.0 in step costs, which is already worse than a safe early turn. A crash must cost much more than waiting, but waiting should still cost something so the ego takes gaps it thinks are safe.

Rule of thumb for risk: skipping a gap to wait `s` more seconds costs `0.05 * s`. A crash costs 6.0 compared with success. So going is worth it when the believed crash chance is below about `0.05 * s / 6`. That is about 4% to save 5 s and about 0.8% to save 1 s.

The stop rule allows a rolling stop. The ego must go below 2.0 m/s somewhere in the last 8 m before the line. The original write-up asked for a full stop, so the threshold goes back to 0.5 if the instructor wants that.

## 7. World-model interface

All of this is in `agent/world_model/interface.py`. States are immutable, so every method returns a new state.

| Method | Shapes |
|---|---|
| `initial_state(batch_size=1)` | fresh state for `batch_size` episodes |
| `observe(state, obs, msg)` | `obs` is `[B, CORE_DIM]`, `msg` is `[B, MSG_DIM]`. Advances one env step. |
| `update_message(state, msg)` | folds in a reply in the same step, no time passes |
| `record_action(state, action)` | stores the action for the next `observe` |
| `imagine(state, action_seqs, n_samples)` | `action_seqs` is int64 `[N, H]` with actions in {0,1,2}. Returns float32 `[B, N, K]`, the discounted imagined return (gamma 0.99). |
| `message_probs(state)` | float32 `[B, N_REGIONS, N_INTENT_CLASSES]`, over {RIGHT, STRAIGHT, LEFT, EMPTY} |

- `update_message(state, msg)` takes the full message block for the current step (all replies received so far this step), not just the newest reply. It replaces the earlier block.
- `message_probs` predicts what a region would reply from the state before this step's message is folded in. The message head's training target at step t is the reply received at step t, and its input is the state computed without that reply. The observation at step t already contains the reply, so a head that reads the state after the message would just copy it and be useless for deciding whether to ask.

An all-NOT_ASKED message means "no message". The planner replans after every reply, and the VoI code tries hypothetical replies, so `update_message` is needed on top of `observe`.

The model does not label an end as crash or success. The reward head predicts the env reward on every step, including the last one, so a crash is about -5 and an arrival about +1. In `imagine`, the reward at the step that ends the episode is counted and nothing after it. So the sign of the final predicted reward tells a crash from an arrival. The data has an `outcome` array so we can check this. If the sign is wrong, add a small arrival-vs-crash head.

The auxiliary true-intent head from the original write-up is not built. True intents are used for evaluation only, never as a model input or a training loss.

## 8. Episode file format

One file per episode, `ep_{seed:06d}.npz`. An episode has `T` steps and `T+1` observations.

| Array | dtype | Shape | Meaning |
|---|---|---|---|
| `obs` | float32 | `[T+1, OBS_DIM]` | full observation, with the message block taken after that step's requests |
| `action` | int8 | `[T]` | driving action 0, 1 or 2 |
| `reward` | float32 | `[T]` | env reward, no request cost |
| `terminated` | bool | `[T]` | crash or success |
| `outcome` | int8 | `[T]` | eval only: 0 none, 1 arrived, 2 crashed |
| `truncated` | bool | `[T]` | timeout |
| `req_mask` | bool | `[T+1, 2, 2]` | requests made before obs t, by [region, kind] |
| `msg_status` | int8 | `[T+1, 2, 2]` | `Status` by [region, kind] |
| `msg_intent` | int8 | `[T+1, 2]` | 0 to 2 for an intent, 3 for EMPTY, -1 if not asked |
| `msg_view` | float32 | `[T+1, N_REGIONS, VIEW_DIM]` | view reply, zeros if none |
| `bits` | int32 | `[T+1]` | bits received before obs t |
| `true_intent` | int8 | `[T+1, 2]` | privileged: the region lead car's intent, 3 for EMPTY |
| `true_intent_slots` | int8 | `[T+1, N_SLOTS]` | privileged: intent of the car in each slot, -1 for an empty slot |
| `lead_id` | int32 | `[T+1, 2]` | privileged: id of the region lead car, -1 for none |
| `ego_xy` | float32 | `[T+1, 2]` | ego position, for diagnostics |
| `meta` | str (0-d) | | JSON with seed, config, behavior policy, reveal probability and outcome |

Loader rule: `true_intent`, `true_intent_slots` and `lead_id` are only read by evaluation code. Loss code does not read them. The model's input tensors are built from `obs`, the `msg_*` arrays and `action` only.

Note: the logged data should include episodes with few or no requests as well as frequent ones. A model trained only on frequently revealed episodes does not imagine cars it has not been told about. The real collection (`experiments/collect_data.py`) draws one of six request patterns per episode: no requests, one region at 0.1 or 0.4 per step, both regions at 0.4 per step, both regions every step, or the intent-mode driver asking by itself, and half of the episodes with the none driver use the oracle's go decision, so that the data has both well timed and risky turns.

## 9. Relation to the original write-up

This note deliberately differs from `docs/project-plan.md` in these places:

- Crash reward is -5 (original: -1).
- A rolling stop below 2.0 m/s is allowed (original: full stop).
- The true-intent auxiliary head is not built (original: on, and raised if messages are ignored). We would only add it if the instructor allows privileged labels.
- The whole message block for a step (both regions, intent and view fields) goes through one linear layer. The original sends view replies through the observation MLP. View replies are not used in the experiments.
- Success is 15 m into the exit road, where the library default is 25 m.
- Background cars do not yield.

Where they differ, this note is current.

## 10. Simplifications

- The approach to the stop line is scripted, and the planner only decides when to go.
- Once the ego goes, it stays committed to the turn.
- Candidate action sequences are "wait k steps, then go".
- Cross traffic comes from the west arm only, 60% of it going straight, and it does not yield.
- "Full communication" means asking both regions every step while the ego is waiting.
- Traffic speed was raised to the lane limit so that driving without information is clearly riskier.
- The scenario was tuned with the hand-coded driver until free information gave a clear gap, as the assignment asks.
