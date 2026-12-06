This is the original plan; `design.md` describes what was built.

Right-on-Red Connected Driving: Project Plan
Nov 18, 2026 · @Naz
Overview
An ego AV waits to turn right on red while a corner building hides the cross traffic. It learns when and what to ask connected cars, plans with a Dreamer-style world model (option B), and falls back to a simpler intent-belief model (option A) if B stalls.
Code, README and report are due Tue Dec 1. The Canvas header says Dec 6, so confirm which. Presentation is Dec 2 or Dec 7. Thanksgiving is Thu Nov 26, so plan around it.
Decisions so far
Area
Choice
Notes
Base env
intersection-v2; ego starts south; destination o3 (right turn)
Verify o3 in _make_road. The default o1 is a left turn.
Roads
Road A = horizontal (priority road), road B = vertical (ego)
Built-in priorities already make A the major road.
Red light
Road B is red for the whole episode; optionally turns green at T
Ego must fully stop at the line before turning.
Occlusion
Building polygon at the SW corner + line-of-sight filter
Custom observation wrapper.
Observation
Vector, intersection-relative coordinates
Per car: distance along its lane to the conflict point, speed, approach, visible flag.
Information
No free position broadcasts; every piece of info costs a request
State this as an assumption in the report.
Request targets
Region queries (near approach, far approach)
Avoids leaking that a hidden car exists. Alternative: V1/V2 by ID.
Messages
Intent label (right / straight / left, 2 bits) or view (neighbor's masked observation)
Must encode not asked, asked + empty and content differently.
Cost
c per request; optional c_bit per bit
Report results over a sweep of c.
Neighbors
Truthful, not affected by being asked, all connected (base version)
Partial connectivity is an extension.
World model
B: RSSM with categorical latents + auxiliary intent head
Fallback A: named intent variables + belief head.
Planner
Random-shooting / CEM MPC in the world model
Replans every step and after every reply.
Request policy
PPO, cost-conditioned (c is an input)
One model gives the whole cost curve.
Open questions for the instructor
[ ] Is a vector observation OK, or are pixels required ("local pixels" in the spec)?
[ ] Is it OK to train with privileged labels (the true intents) as an auxiliary loss?
Roadmap
The work splits into two tracks that run in parallel, with two gates. Track A (environment + request policy) and Track B (world model + planner). Pick an owner for each. Gate 1 checks that missing information matters; Gate 2 checks that the Dreamer model works. Everything else depends on these two.
The gates fall on Nov 22 and Nov 25, before the holiday. The request policy (from Nov 27) depends on both.
1.  Setup (Nov 18–19, both)
    ◦ Create the repo with env/, agent/world_model/, agent/planner/, agent/request/, experiments/, data/, models/. The README must point to the env code, agent code, trained models and raw data.
    ◦ pip install highway-env; run and render intersection-v2.
    ◦ Send the instructor the open questions. Both of you commit from day one, since commit history is graded.
2.  Environment v0 (Nov 19–22, Track A). See Environment build guide.
    ◦ Right-turn config, building + line-of-sight observation, static red + stop rule, request/reply API, reward and termination.
    ◦ Write a hand-coded gap-acceptance driver to use as a test agent.
3.  Gate 1: oracle check (Nov 22, Track A). Run the gap driver with true intents vs. with no messages, over 200+ episodes each. Pass = a clear gap in collisions or travel time. Fail = tune building size, density and turn fraction until there is one. Train nothing before this passes.
4.  Data collection (Nov 22–23, Track A). About 300k steps from the noisy gap driver mixed with random actions. Reveal messages with probability 0.3–0.5 per step. Save observations, actions, rewards, messages and the true intents.
5.  Dreamer world model (Nov 19–26, Track B). See How Dreamer works and Building our Dreamer variant. Start the code on early env data before Gate 1.
6.  Gate 2: multimodality test (Nov 25, before Thanksgiving, Track B). Pass = the 200-future test below. Fail = switch to option A (1–2 days) and keep B as a partial result.
7.  Planner + VoI (Nov 22–27, Track B). Build it against the WorldModel interface, using a copy of the simulator as a stand-in model so it doesn't wait for Dreamer.
8.  Request policy + baselines (Nov 27–29, Track A). PPO with c as an input; baselines; c sweep; 3–5 seeds.
9.  Write-up (Nov 29–Dec 1, both). Figures, 2-page IEEE LaTeX report with the repo link in the references, README, slides.
Stretch work happens only after both gates pass: creeping forward first, then multiple lanes, then partial connectivity.
Environment build guide
Subclass IntersectionEnv and add five things: the building with line of sight, the red light, intent ambiguity, the request/reply API, and the reward. Check every attribute name below against your installed HighwayEnv version.
What HighwayEnv already gives you
• A 4-way intersection. Corners: 0 = south, 1 = west, 2 = north, 3 = east. The horizontal road has priority.
• IDM background traffic with random routes. A car's route is the true answer to its intent.
• Ego steering follows its route automatically, so the ego only controls speed.
• Collision detection, rendering, the Kinematics observation, and environments you can deep-copy (useful as a stand-in planner model).
What to build
1.  Env class. class RightOnRedEnv(IntersectionEnv) overriding default_config(): destination: "o3", policy frequency about 5 Hz, duration about 20 s, spawn rate. Register it with gymnasium.register(id="right-on-red-v0", ...). See "Make your own environment" in the reading list.
2.  Building + line of sight.
    ◦ Define the building as a rectangle in the corner between the south and west arms. Screen y points down, so south is +y; confirm by rendering.
    ◦ A car is visible if a straight segment from the ego's front bumper to any corner of the car's polygon misses the building, and the car is within sensor range. Use shapely or a 20-line segment-intersection helper.
    ◦ Draw the building with a non-collidable road object, or a render hook.
3.  Red light. Simplest version: spawn background traffic only on road A (west and east arms), so road B behaves as red. Track the ego's minimum speed before it leaves lane ("o0","ir0"). Entering the turn without stopping counts as a violation. Optionally lift the red at T seconds, which ends the episode or removes the penalty.
4.  Intent ambiguity. Straight and turn lanes share a 10 m/s speed limit, so turning cars shouldn't slow early, but confirm it in logs. IDM cars on road A will brake for the ego, which shrinks the information gap. If Gate 1 fails, add a less reactive driver subclass.
5.  Request/reply API. No simulation time passes during a request.
obs, info = env.reset()
msg = env.request(target, kind)   # target: near/far region; kind: "intent" | "view"
action = planner.act(obs, msg)
obs, r, term, trunc, info = env.step(action)
• Intent reply: exit corner vs. entry corner of the car's route → right / straight / left.
• View reply: the neighbor's line-of-sight-masked observation, converted to the intersection frame.
• An empty region gets an explicit EMPTY reply.
• info logs requests, bits and the true intents. The true intents are for training labels only, never as agent input.
6.  Observation.
    ◦ Ego: distance to the stop line, progress through the turn, speed, stopped-yet flag.
    ◦ N slots for visible cars only, sorted by time to the conflict point. Each slot: distance along its lane to the conflict point (lane.local_coordinates), speed, approach, time to conflict.
    ◦ Message fields: not asked / asked + empty / content.
7.  Reward and termination (starting values; tune at Gate 1):
    ◦ Success +1 when the ego is 15 m into road A.
    ◦ Collision −1 and the episode ends.
    ◦ −0.01 per step.
    ◦ −0.5 for not stopping at the line.
    ◦ Make sure waiting until timeout scores worse than a safe early turn.
8.  Gap-acceptance driver. Stop, then go when the nearest relevant car is more than about 4 s from the conflict point. Without messages, every visible car counts as relevant. With intent messages, it skips cars known to turn right.
Multi-lane extension guide
Road A gets 2 lanes per direction by rewriting _make_road, splitting each approach into a lane-change zone and a lane-locked zone, and adding a route-aware lane-change rule. Expect 2–3 days of work. Start only after both gates pass, but make lane count a config value from day one.
How the road is built today
Each corner c gets these lanes, all one lane wide:
• incoming o{c}→ir{c}
• right turn ir{c}→il{(c−1)%4}
• straight ir{c}→il{(c+2)%4}
• left turn ir{c}→il{(c+1)%4}
• outgoing il{c}→o{c}
Parallel lanes are lanes that share the same pair of nodes with different lane ids. MOBIL only considers those as neighbors (side_lanes).
Steps
1.  Geometry. For road A (corners 1 and 3), add lane ids 0..k−1 on the incoming and outgoing edges, each offset by lane_width. Grow outer_distance and the turn radii, because right_turn_radius = lane_width + 5 assumes one lane. Render after every change.
2.  Split each approach. Use o{c}→a{c} (lane changes allowed, dashed lines) followed by a{c}→ir{c} (lane-locked, continuous lines). Without the split, a left-lane car routed to turn right gets snapped onto the right-turn curve and jumps sideways.
3.  Turn lanes. Right turns come only from the rightmost lane, left turns only from the leftmost, and straight goes lane i to exit lane i. The ego's right turn ends in road A's rightmost lane.
4.  Route-aware lane changes. IDM/MOBIL doesn't know about routes. Subclass the vehicle: if its route needs lane j and it's in a different lane in the o→a zone, set target_lane_index to j. Add a planted intent ("move right before the intersection") sampled at spawn, so you control how often it happens.
5.  Priorities and neighbors. Give the new lanes the same priority values. Check neighbor detection across the o→a→ir boundary (the v1.12 connected-lane fix). See "Neighbour vehicles" and "Road regulation" in the docs.
6.  Spawning. Update _spawn_vehicle to choose a lane id consistent with each car's route and intent.
7.  Occlusion. Add other vehicles' polygons to the line-of-sight check, so near-lane cars hide far-lane cars.
8.  Observation and messages. Add lane id to each slot. Add a lane-change intent (keep / change right) to the label set.
Tests before using it
[ ] Spawn one car per lane × route. Each reaches the correct exit with no sideways jumps.
[ ] 1,000 episodes of IDM-only traffic: record the baseline crash rate. It should be near 0.
[ ] Lane changes actually happen. Count them per episode.
How Dreamer works
Dreamer learns a small simulator of the world from logged driving data. The agent can then try out action sequences inside that simulator ("imagination") instead of the real environment. Our setup is closest to PlaNet, which plans with this kind of model, combined with the DreamerV2/V3 categorical latents, so read PlaNet first.
The parts
Part
Symbol
What it means
Memory
dₜ
A GRU that carries what has happened so far. Deterministic.
Belief about now
sₜ
The uncertain part of the current state, e.g. "is V1 turning?". Random, a set of categorical variables.
Prior
p(sₜ | dₜ)
The guess before looking. Used for imagination.
Posterior
q(sₜ | dₜ, oₜ, mₜ)
The guess after looking at the observation and any message.
Heads
—
Small networks reading (dₜ, sₜ) to predict the observation, reward, episode end and the message a neighbor would send.
d_t = \mathrm{GRU}(d_{t-1},\, s_{t-1},\, a_{t-1}), \qquad s_t \sim p(s_t \mid d_t) \ \text{(imagine)}, \qquad s_t \sim q(s_t \mid d_t, o_t, m_t) \ \text{(observe)}
When observing, the latent state is sampled from the posterior. When imagining, the prior stands in for it, the planner supplies the actions, and the step repeats with no observations.
How it learns
It replays real sequences step by step. At each step it computes the posterior (looking) and the prior (imagining), then minimizes:
\mathcal{L} = \underbrace{\mathcal{L}_{\text{obs}} + \mathcal{L}_{\text{rew}} + \mathcal{L}_{\text{term}} + \mathcal{L}_{\text{msg}}}_{\text{predict from the posterior state}} \; + \; \beta\, \mathrm{KL}\big[\, q \,\|\, p \,\big]
• Prediction losses force the latent state to hold everything needed to reproduce what the ego sees and earns.
• The KL term pulls the prior toward the posterior, so imagination learns to predict what looking would have shown.
How it handles uncertainty
• Categorical latents commit; Gaussians average. A Gaussian latent tends to blur "turns" and "goes straight" into one half-turning car. A categorical latent picks one class, so imagined futures branch into distinct outcomes.
• Messages as shortcuts. A message enters the posterior. If V1 says "straight", the posterior can store that early, which makes later predictions better. That's how the model learns to use messages.
• Imagination. Start from the current posterior and roll forward with prior samples only. Sampling 8 futures gives you 8 plausible versions of what V1 does.
Training tricks (DreamerV2/V3)
• KL balancing: train the prior faster than the posterior (about 0.8 / 0.2), so the posterior isn't dragged toward a bad prior.
• Free bits: no KL penalty below about 1 nat, so the latent isn't squeezed empty.
• Unimix: mix 1% uniform into each categorical, so no class ever gets probability exactly 0.
• Symlog: squash large targets (rewards, positions) so losses stay on a similar scale.
Where we differ from standard Dreamer
• Planning: Dreamer trains an actor-critic inside imagination. We plan with MPC in imagination, the way PlaNet does.
• Message head: we add one, which standard Dreamer doesn't have.
• Auxiliary intent head: we add one that predicts the true intents from sₜ, using privileged labels.
Building our Dreamer variant
This is a small RSSM written from scratch in PyTorch, about 500 lines, behind one interface so it can be swapped for option A. Use the archived dreamerv3-torch repo as a reference for the RSSM code; don't fork it.
Interface (shared with option A and the stand-in model)
class WorldModel:
    def observe(self, state, obs, msg) -> State: ...          # posterior update
    def imagine(self, state, action_seqs, n_samples) -> Tensor: ...  # returns per sequence x sample
    def message_probs(self, state) -> Tensor: ...             # p(reply | state), for VoI
Build steps
1.  Sequence loader. Random windows of 32–50 steps from the saved episodes, batch size 16–32.
2.  Embeddings.
    ◦ Observation MLP: obs → 256.
    ◦ Message embedding: a learned unknown vector, intent one-hot → linear, or view → the same observation MLP.
3.  RSSM.
    ◦ GRU with 256 units.
    ◦ Posterior MLP(dₜ, obs embedding, message embedding) and prior MLP(dₜ), each outputting logits for 16 categoricals × 16 classes.
    ◦ Sample with straight-through gradients: one_hot + probs - probs.detach().
4.  Heads (2×256 MLPs on [dₜ, sₜ]):
    ◦ observation (symlog MSE)
    ◦ reward (symlog MSE)
    ◦ termination (BCE)
    ◦ message (cross-entropy, on steps where an intent reply exists)
    ◦ auxiliary true intent (cross-entropy, privileged labels)
5.  KL term. Balanced 0.8 / 0.2 with free bits of 1 nat. Adam at about 1e-4 to 3e-4, with gradient clipping.
6.  Train for about 50k gradient steps first, logging every loss separately. Then run the checks below.
Checks, in order
[ ] Held-out reconstruction error goes down, and the reward head beats predicting the mean.
[ ] Open-loop rollout: observe 10 real steps, imagine the next 20, and plot them against reality.
[ ] Gate 2, the 200-future test: from a state where V1's intent is hidden, sample 200 imagined futures. The share where V1 turns should be about the true turn rate. After an "I'm going straight" message, it should be about 0.
[ ] Message check: the intent head's accuracy jumps to about 100% right after an intent reply.
[ ] Belief plot: predicted P(V1 turns) over an episode sharpens as V1 gets closer. This makes a good report figure.
Common failures
Symptom
Likely cause
Fix
One blurred car instead of two outcomes
Too little latent capacity, or KL too strong
More categorical classes; check free bits; lower β
Messages change nothing
Messages too rare, or the latent ignores them
Reveal probability 0.5; raise the auxiliary intent loss weight
KL collapses to 0
Posterior not using the observation
Check free bits; check that the observation embedding reaches the posterior
Loss spikes or NaNs
Large targets
Symlog; gradient clipping; lower learning rate
Planner and value of information
The planner scores sampled speed plans by their average imagined return, executes the first action of the best one, and replans every step and after every reply. VoI reuses the same planner: one extra call per possible reply.
Planner (random shooting, CEM optional)
1.  Sample N = 500 action sequences covering at least 3 s ahead (H = 15 at 5 Hz).
2.  For each sequence, imagine K = 8 futures from the current posterior state and sum the discounted predicted rewards. A predicted episode end counts as a crash.
3.  Score = mean over the K futures. Execute the first action of the best sequence.
4.  CEM option: refit to the top 10% of sequences and resample, 3–5 times.
5.  Before Dreamer is ready, run the same code with a stand-in model that deep-copies the env and rolls it forward. It's slow, so use a small N, but it unblocks the request-policy work.
Value of information (intent requests)
\mathrm{VoI}_{\text{region}} = \sum_{m \in \{\text{R},\text{S},\text{L},\text{empty}\}} p(m \mid d_t, s_t)\; V\!\big(\mathrm{post}(o_t, m)\big) \;-\; V\!\big(\mathrm{post}(o_t, \varnothing)\big)
• V(·) = the planner's best score from that state.
• p(m | ·) = the message head.
• post(oₜ, m) = the posterior state after a hypothetical reply m.
• That's 5 planner calls per region, so batch them. Skip VoI for view requests: replies are vectors and would need sampling.
• VoI-threshold baseline: ask the region with the highest VoI whenever its VoI is greater than c.
Request policy
PPO trains a small policy that picks at most one request per step. The world model and planner stay frozen. The cost c is sampled per episode and given to the policy as an input, so one trained model covers the whole cost sweep.
1.  Wrapper env. Action = {none, near-intent, near-view, far-intent, far-view}. Inside step: send the request, update the posterior with the reply, let the planner act, step the simulator.
2.  Policy input:
    ◦ posterior features (dₜ, sₜ probabilities)
    ◦ ego features
    ◦ what has already been asked and the replies
    ◦ c
    ◦ optionally, the VoI estimates
3.  Reward:
r^{\text{req}}_t = r^{\text{drive}}_t - c\,\mathbb{1}[q_t \neq \text{none}] - c_{\text{bit}}\, b_t
4.  Cost sampling. Train with c log-uniform over the evaluation range. Evaluate on a fixed grid.
5.  PPO. Start from CleanRL's single-file PPO (discrete actions). Measure env steps per second with the planner in the loop before setting the training budget.
6.  If PPO stalls: make the VoI-threshold policy the main method and report PPO as the learned comparison.
Evaluation plan
The headline result: better driving than the baselines at the same number of transmitted bits, across a sweep of request costs and over several seeds.
Method
Communication
What it shows
No communication
Never asks
The value of shared information
Full communication
Every reply type from every region, every step
Upper bound; worst-case bits
Random request
A random request type, at the same rate as ours
Whether which request matters
VoI threshold
Asks when VoI > c
The analytic baseline from the spec
Ours (PPO)
Learned, cost-conditioned
The proposed method
Metrics
• Driving: return, collision rate, turn success rate, time to finish the turn, stop violations.
• Communication: requests per episode, bits per episode.
Protocol
• c grid: 6 log-spaced values, scaled to the reward size, e.g. 0.001 to 0.3.
• 3–5 training seeds, with 200 evaluation episodes per (method, c) pair.
• The same scenario seeds for every method.
• Report mean ± standard error.
Figures
1.  Main: success rate (or return) vs. bits per episode, one curve per method.
2.  Belief and VoI over an episode as V1 approaches.
3.  A rendered episode marked with when the ego asked and whom.
4.  Ablation: intent-only vs. view-only vs. both request types.
Report
2 pages max in IEEE conference format, written in LaTeX. Main results within those 2 pages; extras in the appendix; the GitHub link in the references.
Risks and fallbacks
The two biggest risks are that missing information doesn't matter (Gate 1) and that Dreamer doesn't separate the possible outcomes (Gate 2). Both have fallbacks that still give a complete project.
Risk
How you'll notice
Fallback
No information gap
Gate 1: full-info and no-info drivers score about the same
Bigger building, denser traffic, more right-turners, less reactive road-A drivers
Dreamer blurs the outcomes or ignores messages
Gate 2 fails by Nov 25
Option A (named intents + belief head), 1–2 days; present B as a partial result
Planner too slow for PPO
Fewer than about 50 env steps/s with the planner in the loop
Smaller N, CEM, GPU, lower policy frequency
PPO doesn't learn
Flat return after the budget
VoI threshold as the main method; try DQN
Hidden information leaks into the observation
No-comm baseline does suspiciously well
Audit slot ordering, request IDs, and info fields
Time (holiday on Nov 26)
Behind the roadmap by Nov 24
Drop all stretch work; one cost sweep and 3 seeds
Reading list
If you only have two hours, start with the four items marked start here. Everything else is listed by roadmap step.
World models and Dreamer (steps 5–6)
• Start here: Introducing PlaNet, Google blog. Planning inside a learned latent model; the closest match to our setup.
• Start here: Mastering Atari with Discrete World Models, Google blog. Why categorical latents.
• World Models, Ha & Schmidhuber, interactive article. A classic visual intro.
• Introduce RSSM and RSSM: deterministic backbone + stochastic belief. Short RSSM walkthroughs; the second has code.
• PlaNet paper. The RSSM and CEM planning.
• DreamerV1 · DreamerV2 (KL balancing) · DreamerV3 (symlog, free bits, unimix).
• Code: danijar/dreamerv3 (official, JAX) · NM512/dreamerv3-torch (PyTorch; archived, read-only reference).
Planning with learned models (step 7)
• PETS. CEM and random-shooting MPC with learned dynamics.
• Nagabandi et al. 2018. Random-shooting MPC with a neural dynamics model.
PPO (step 8)
• CleanRL PPO. Single-file implementation to start from.
• The 37 implementation details of PPO. Practical gotchas.
• PPO paper.
HighwayEnv (steps 2–4, multi-lane)
• Start here: Make your own environment.
• Intersection env · source: intersection_env.py.
• Observations (Kinematics options such as absolute).
• Lanes · Road network · Neighbour vehicles · Road regulation.
• Vehicle behavior: IDM and MOBIL · IDM paper · MOBIL: Kesting et al. 2007, DOI 10.3141/1999-10.
• GitHub repo.
Papers referenced by the assignment
• Start here: Ego-centric Learning of Communicative World Models for Autonomous Driving (CALL). The closest prior work to ours.
• Cooperative Perception with Deep RL for Connected Vehicles.
• Selective Communication for Cooperative Perception in End-to-End Autonomous Driving.
• Vehicular Cooperative Perception Through Action Branching and Federated RL.
• Multi-Agent Embodied Autonomous Driving: From V2X Information Exchange to Shared World Models.
• HANSOME: no public copy found. Use the Canvas link, or ask the instructor.
