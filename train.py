from __future__ import annotations

import argparse
import os
from dataclasses import asdict

import numpy as np
import torch
import gymnasium as gym

from src.agent import DQNAgent, DQNHyperParams

"""Train a DQN agent on Gymnasium LunarLander.

This script is intentionally "educational": it keeps the algorithm vanilla and readable.

Key moving parts:
- Epsilon-greedy exploration (epsilon decays over environment steps)
- Replay buffer (store transitions, sample random batches)
- Target network (stabilizes bootstrapped targets)
"""


def linear_epsilon(step: int, start: float, end: float, decay_steps: int) -> float:
    # Linear epsilon schedule: starts high (explore), then decreases toward end (exploit more).
    if step >= decay_steps:
        return end
    frac = step / float(decay_steps)
    return start + frac * (end - start)


def run_render_eval(
    env_id: str,
    agent: DQNAgent,
    seed: int,
    episodes: int,
    max_steps: int,
) -> None:
    """Run a few greedy episodes with rendering enabled.

    This is kept separate from the training env so training stays fast.
    """
    render_env = gym.make(env_id, render_mode="human")
    try:
        for ep in range(episodes):
            obs, _info = render_env.reset(seed=seed + ep)
            state = np.asarray(obs, dtype=np.float32)

            ep_return = 0.0
            # Greedy (epsilon=0) episode, purely to watch behavior.
            for _t in range(max_steps):
                action = agent.choose_action(state, epsilon=0.0)
                next_obs, reward, terminated, truncated, _info = render_env.step(action)
                ep_return += float(reward)
                state = np.asarray(next_obs, dtype=np.float32)
                if terminated or truncated:
                    break
            print(f"[render] eval return={ep_return:.2f}")
    finally:
        render_env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="LunarLander-v3")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--save-path", type=str, default="checkpoints/dqn_lunarlander.pt")

    # Visualization
    parser.add_argument("--plot", action="store_true", help="Live plot training rewards and save a PNG")
    parser.add_argument("--plot-every", type=int, default=10, help="Update plot every N episodes")
    parser.add_argument("--plot-path", type=str, default="plots/training_curve.png")

    # Rendered previews (slows training when it runs)
    parser.add_argument(
        "--render",
        action="store_true",
        help="Periodically run a greedy rendered episode so you can watch learning",
    )
    parser.add_argument("--render-every", type=int, default=100, help="Render every N episodes")
    parser.add_argument("--render-episodes", type=int, default=1, help="How many rendered eval episodes to run")

    # Epsilon schedule
    parser.add_argument("--eps-start", type=float, default=1.0)
    parser.add_argument("--eps-end", type=float, default=0.05)
    parser.add_argument("--eps-decay-steps", type=int, default=200_000)

    # Hyperparams
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--min-buffer-size", type=int, default=5_000)
    parser.add_argument("--target-update-steps", type=int, default=1_000)

    args = parser.parse_args()

    if args.plot_every <= 0:
        raise ValueError("--plot-every must be > 0")

    if args.render_every <= 0:
        raise ValueError("--render-every must be > 0")
    if args.render_episodes <= 0:
        raise ValueError("--render-episodes must be > 0")

    # Use GPU if available; LunarLander is small so CPU is also fine.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Training env has no rendering (fast). Rendering is handled separately.
    env = gym.make(args.env)
    assert isinstance(env.observation_space, gym.spaces.Box)
    assert isinstance(env.action_space, gym.spaces.Discrete)

    # LunarLander observations are a vector (typically length 8).
    obs_dim = int(np.prod(env.observation_space.shape))
    n_actions = int(env.action_space.n)

    hparams = DQNHyperParams(
        gamma=args.gamma,
        lr=args.lr,
        batch_size=args.batch_size,
        buffer_size=args.buffer_size,
        min_buffer_size=args.min_buffer_size,
        target_update_every_steps=args.target_update_steps,
    )

    # Agent owns: online Q-net, target Q-net, replay buffer, optimizer.
    agent = DQNAgent(
        state_dim=obs_dim,
        action_dim=n_actions,
        device=device,
        hparams=hparams,
        seed=args.seed,
    )

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    if args.plot:
        os.makedirs(os.path.dirname(args.plot_path), exist_ok=True)
        import matplotlib.pyplot as plt

        plt.ion()
        fig, ax = plt.subplots(figsize=(8, 4))
        ax2 = ax.twinx()
        (line_reward,) = ax.plot([], [], label="Episode return")
        (line_avg100,) = ax.plot([], [], label="Avg(100)")
        (line_loss,) = ax2.plot([], [], label="Loss", alpha=0.7)
        ax.set_title("DQN on LunarLander")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Return")
        ax2.set_ylabel("Loss")

        # Two axes => two legends
        ax.legend(loc="upper left")
        ax2.legend(loc="upper right")

    print(f"Env: {args.env} | obs_dim={obs_dim} actions={n_actions} | device={device}")
    print(f"Hyperparams: {asdict(hparams)}")

    reward_window = []
    best_avg = -1e9

    episode_returns: list[float] = []
    avg100_history: list[float] = []
    loss_history: list[float] = []

    for episode in range(1, args.episodes + 1):
        obs, _info = env.reset(seed=args.seed + episode)
        state = np.asarray(obs, dtype=np.float32)

        episode_reward = 0.0
        losses = []

        # One episode = run until done (or until max_steps safety cap).
        for _t in range(args.max_steps):
            # Epsilon is based on global environment steps (not episode count).
            eps = linear_epsilon(agent.global_step, args.eps_start, args.eps_end, args.eps_decay_steps)
            action = agent.choose_action(state, epsilon=eps)

            next_obs, reward, terminated, truncated, _info = env.step(action)
            done = bool(terminated or truncated)

            next_state = np.asarray(next_obs, dtype=np.float32)
            agent.store(state, action, reward, next_state, done)

            # maybe_learn() updates the network only after the buffer is warm.
            learn_out = agent.maybe_learn()
            if learn_out is not None:
                losses.append(learn_out["loss"])

            state = next_state
            episode_reward += float(reward)

            if done:
                break

        reward_window.append(episode_reward)
        if len(reward_window) > 100:
            reward_window.pop(0)

        avg_100 = float(np.mean(reward_window))
        mean_loss = float(np.mean(losses)) if losses else float("nan")

        episode_returns.append(episode_reward)
        avg100_history.append(avg_100)
        loss_history.append(mean_loss)

        # Save a checkpoint when moving average improves (after some warm-up episodes).
        if avg_100 > best_avg and episode >= 50:
            best_avg = avg_100
            agent.save_model(args.save_path)

        if (episode % 10) == 0 or episode == 1:
            print(
                f"Ep {episode:4d} | R={episode_reward:8.2f} | avg100={avg_100:8.2f} | "
                f"eps={eps:5.3f} | loss={mean_loss:8.4f} | steps={agent.global_step}"
            )

        if args.render and ((episode % args.render_every) == 0):
            run_render_eval(
                env_id=args.env,
                agent=agent,
                seed=args.seed + 10_000 + episode,
                episodes=args.render_episodes,
                max_steps=args.max_steps,
            )

        if args.plot and ((episode % args.plot_every) == 0 or episode == 1):
            x = np.arange(1, len(episode_returns) + 1)
            line_reward.set_data(x, np.asarray(episode_returns))
            line_avg100.set_data(x, np.asarray(avg100_history))
            line_loss.set_data(x, np.asarray(loss_history))
            ax.relim()
            ax.autoscale_view()
            ax2.relim()
            ax2.autoscale_view()
            fig.canvas.draw()
            fig.canvas.flush_events()

        # Classic "solved" threshold used by LunarLander is around 200 average reward.
        if avg_100 >= 200.0 and episode >= 100:
            print(f"Solved! avg100={avg_100:.2f} at episode {episode}")
            agent.save_model(args.save_path)
            break

    env.close()

    if args.plot:
        import matplotlib.pyplot as plt

        plt.ioff()
        plt.savefig(args.plot_path, dpi=150, bbox_inches="tight")
        print(f"Saved training curve to {args.plot_path}")

    print(f"Done. Best avg100={best_avg:.2f}. Model saved to {args.save_path}")


if __name__ == "__main__":
    main()
