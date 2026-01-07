# Lunar Lander (Gymnasium) with DQN (PyTorch)

This repo implements **Deep Q-Network (DQN)** for **Gymnasium’s `LunarLander-v3`** using **PyTorch**.

---

## 1) Project Overview

### The challenge
`LunarLander-v3` is a classic control problem where the agent controls a small lander with:
- **Main engine** and **side thrusters**
- Goal: **land softly** on the landing pad while keeping the lander stable

Observations are a small vector (low-dimensional state), and actions are **discrete**.

### Why DQN fits well
DQN is designed for:
- **Discrete action spaces** (like LunarLander’s 4 actions)
- Learning an **action-value function** $Q(s,a)$ with a neural network
- Using **experience replay** and a **target network** to stabilize learning

---

## 2) Core Components Breakdown

### A) DQN Agent class structure
A typical `DQNAgent` needs:

- `__init__`: create networks, optimizer, replay buffer, hyperparameters
- `choose_action(state, epsilon)`: epsilon-greedy action selection
- `store(...)`: push transitions into replay buffer
- `maybe_learn()`: sample a batch and run one gradient step (if ready)
- `update_target()`: sync target net parameters from online net
- `save_model(path)`: save weights + optimizer state
- `load_model(path)`: restore weights + optimizer state

In this repo: see [src/agent.py](src/agent.py)

### B) Neural Network Architecture (PyTorch `nn.Module`)
For LunarLander, a simple MLP works well:

- Input: **state vector** (size `state_dim`, typically 8)
- Output: **Q-values** for each action (size `action_dim`, typically 4)

Suggested baseline:
- Linear → ReLU → Linear → ReLU → Linear

In this repo: see [src/network.py](src/network.py)

### C) Experience Replay Buffer
Purpose:
- Breaks correlations from sequential experience
- Reuses past transitions to improve sample efficiency

It stores tuples:
$(s, a, r, s', done)$

Key operations:
- `push(...)` add transition
- `sample(batch_size)` random minibatch

In this repo: see [src/replay_buffer.py](src/replay_buffer.py)

### D) Target Network
Why it helps:
- In DQN, the target depends on network predictions. If you bootstrap from the *same* fast-changing network, training can become unstable.

How it’s used:
- Online network learns: $Q_{\theta}(s,a)$
- Target network provides bootstrapping targets: $Q_{\theta^-}(s', a')$
- Periodically copy $\theta \to \theta^-$ every `target_update_every_steps`

---

## 3) Training Loop Walkthrough

### A) High-level pseudo-code
```text
initialize Q_online with params θ
initialize Q_target with params θ− = θ
initialize replay buffer D

for episode in 1..N:
  s = env.reset()
  for t in 1..T:
    with probability ε: a = random action
    else: a = argmax_a Q_online(s, a)

    s', r, done = env.step(a)
    store (s, a, r, s', done) in D

    if len(D) >= min_buffer_size and every train_every_steps:
      sample minibatch from D
      y = r + γ * max_a' Q_target(s', a') * (1 - done)
      loss = huber( Q_online(s,a), y )
      gradient step on θ

    every target_update_steps:
      θ− = θ

    s = s'
    if done: break
```

### B) Key steps explained

**Exploration vs exploitation (epsilon-greedy)**
- Start with high $\epsilon$ (more random actions)
- Decay $\epsilon$ over time

**Sampling from replay buffer**
- Randomly sample a minibatch to reduce temporal correlations

**Q-loss**
We want $Q_{\theta}(s,a)$ close to the target:

$$
 y = r + \gamma \max_{a'} Q_{\theta^-}(s', a') (1 - done)
$$

Loss used here: **Huber loss** (`SmoothL1Loss`) which is often more stable than MSE.

**Target network update**
- Copy online net weights into target net every N environment steps.

In this repo, the full training loop is in [train.py](train.py)

---

## 4) Hyperparameter Suggestions (good starting points)

| Hyperparameter | Typical start | Notes |
|---|---:|---|
| Learning rate | `1e-3` | Try `5e-4` if unstable |
| Discount $\gamma$ | `0.99` | Standard for control |
| Batch size | `128` | 64–256 works |
| Replay buffer size | `100_000` | Bigger helps but uses RAM |
| Min buffer size | `5_000` | Warm-up before learning |
| Target update freq | `1_000` steps | Too frequent can destabilize |
| Epsilon start/end | `1.0 → 0.05` | Lower end if you want more exploration |
| Epsilon decay steps | `200_000` | Slower decay = more exploration |
| Max steps per episode | `1000` | Safety cap |

---

## 5) Visual Aids (ASCII diagrams)

### A) Neural Network Diagram (conceptual)
```text
state (8)
  |
  v
[Linear 8 → 256] -> ReLU
  |
  v
[Linear 256 → 256] -> ReLU
  |
  v
[Linear 256 → 4]
  |
  v
Q(s, a0..a3)
```

### B) DQN architecture flowchart (learning step)
```text
            +-------------------+
 state ----> |  Online Q-Net Qθ  | ----> argmax_a Qθ(s,a) ----> action
            +-------------------+
                      |
                      | store transition (s,a,r,s',done)
                      v
            +-------------------+
            |   Replay Buffer D |
            +-------------------+
                      |
                      | sample minibatch
                      v
            +-------------------+
 next_state ->| Target Q-Net Qθ- | -> max_a' Qθ-(s',a')
            +-------------------+
                      |
                      v
          target y = r + γ * maxQ * (1-done)
                      |
                      v
   loss = huber(Qθ(s,a), y) -> backprop -> update θ

   periodically: θ- ← θ
```

### C) Lunar Lander environment (conceptual sketch)
```text
            (velocity, angle, legs contact are in state)

                 /\
                /  \        <- lander body
               |____|
                |  |
              __|  |__
                 /\
                /  \      <- legs

   -----------------------------------------  <- ground
                 [ landing pad ]
```

(For an actual animation, run evaluation with `--render`.)

---

## 6) Code Snippets (where each component lives)

- `QNetwork`: [src/network.py](src/network.py)
- `ReplayBuffer`: [src/replay_buffer.py](src/replay_buffer.py)
- `DQNAgent`: [src/agent.py](src/agent.py)
- Training loop: [train.py](train.py)
- Evaluation loop: [eval.py](eval.py)

---

## 7) Running: training and evaluation

### Install deps
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

If `gymnasium[box2d]` fails on Windows, the fix is usually installing build tools / wheel compatibility. If you hit that, paste the error and I’ll tailor the steps.

### Train
```powershell
python train.py --episodes 2000
```

### Visualize learning (training curve)
This shows a live-updating plot during training (episode return, avg(100), and loss) and saves it at the end.

```powershell
python train.py --episodes 2000 --plot --plot-every 10
```

Default output image: `plots/training_curve.png`

### Watch the agent while training (periodic rendering)
This periodically runs a short **greedy** evaluation episode with `render_mode="human"`.

```powershell
python train.py --episodes 2000 --render --render-every 100 --render-episodes 1
```

Notes:
- Rendering will slow training when it runs.
- If you want continuous visuals, use [eval.py](eval.py) with `--render`.

---

## Record a LinkedIn demo video (MP4)

Use [record_demo.py](record_demo.py) to generate a single MP4 that:
- Runs many greedy eval episodes (no render), **sorts by return**, and records **every 5th** episode (progression)
- Overlays **current score** each step and **final score** at the end of each recorded segment
- Uses a speed ramp: early segments fast, mid segments medium, and the best segment at normal speed

Example (recommended):
```powershell
python record_demo.py --model checkpoints\dqn_lunarlander.pt --out demo.mp4 --episodes 50 --select-every 5 --include-best
```

### 5-stage demo: worst → lower-mid → average → upper-mid → best
This records 5 segments total to show a smooth progression.

```powershell
python record_demo.py --model checkpoints\dqn_lunarlander.pt --out demo_five_points.mp4 --episodes 300 --select five-points --min-return-gap 50 --skip-first-steps 30 --fps 24 --duplicate-worst 1 --duplicate-mid 1 --duplicate-best 2 --best-final-seconds 3
```

### 30-second “progression” demo (worst → avg → best)
This makes a short clip with exactly 3 segments to clearly show improvement:

- Worst episode (fast)
- Avg-ish episode (medium)
- Best episode (normal speed)

```powershell
python record_demo.py --model checkpoints\dqn_lunarlander.pt --out demo_30s.mp4 --episodes 60 --select worst-avg-best --fast-factor 4 --mid-factor 2
```

Notes:
- The recorder captures the full episode (no trimming), so exact duration depends on how long the lander takes.
- To make it shorter, increase `--fast-factor` / `--mid-factor`, or reduce `--fps`.

Tip:
- Avoid setting `--max-steps` unless you really want to truncate. The default is `0` (run until the episode ends).

### Progression demo: 4 worst → 4 middle → best
This records 9 segments total to show improvement more gradually.

```powershell
python record_demo.py --model checkpoints\dqn_lunarlander.pt --out demo_progress.mp4 --episodes 120 --select worst-mid-best --worst-count 4 --mid-count 4 --min-return-gap 50 --fps 24
```

Notes:
- This mode records every environment step (no skipped steps). Speed differences are achieved by slowing down later segments (frame duplication) rather than dropping frames.
- Best segment holds the final score longer by default (`--best-final-seconds 3`).
- You can skip the first part of each episode with `--skip-first-steps 30` (default).

Speed defaults match the description:
- First 10 recorded segments: `4x`
- Segments 11..15: `2x`
- Remaining: `1x`
- Best segment (last) forced to `1x`

You can tune it:
```powershell
python record_demo.py --model checkpoints\dqn_lunarlander.pt --out demo.mp4 --fast-factor 6 --mid-factor 3 --fast-segments 8 --mid-until 12
```

A checkpoint is saved to `checkpoints/dqn_lunarlander.pt` when the moving average improves.

### Evaluate (greedy policy)
```powershell
python eval.py --model checkpoints/dqn_lunarlander.pt --episodes 10
```

### Evaluate with rendering
```powershell
python eval.py --model checkpoints/dqn_lunarlander.pt --episodes 5 --render
```

---

## 8) Evaluation & Testing

Recommended evaluation practice:
- Run 10–100 eval episodes with `epsilon=0.0`
- Report mean/median return and variance
- Optionally evaluate across multiple seeds

Model persistence:
- `DQNAgent.save_model(path)` stores: model weights + target weights + optimizer + step counter
- `DQNAgent.load_model(path)` restores them

---

## 9) Potential Challenges & Debugging Tips

**1) Divergence / exploding Q-values**
- Symptoms: loss becomes huge, returns collapse, Q-values grow without bound
- Fixes:
  - Lower learning rate (`1e-3 → 5e-4` or `1e-4`)
  - Increase target update interval (e.g., `1000 → 2000`)
  - Use gradient clipping (enabled here)

**2) Learning is very slow**
- Ensure you actually start learning after `min_buffer_size`
- Try smaller network (e.g., 128/128) to speed up
- Increase training frequency (but don’t overdo it)

**3) Too much exploration too long**
- If epsilon decays too slowly, the agent may not exploit enough.
- Reduce `eps_decay_steps` or increase `eps_end` slightly.

**4) Box2D / rendering issues on Windows**
- If `--render` fails, it may be a backend/driver issue.
- Test without rendering first; only enable render for short eval.

---

## Notes
- This is **vanilla DQN** (not Double DQN / Dueling / PER). Those are great next steps once the baseline is working.
