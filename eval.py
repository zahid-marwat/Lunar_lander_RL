from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym

from src.agent import DQNAgent

"""Evaluate a trained DQN checkpoint.

This runs a greedy policy (epsilon=0) for N episodes and prints returns.
Use --render to watch the agent in the environment.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="LunarLander-v3")
    parser.add_argument("--model", type=str, default="checkpoints/dqn_lunarlander.pt")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(
            f"Model file not found: {model_path}\n"
            "Train first (example): python train.py --episodes 2000\n"
            "Or pass an existing checkpoint via --model PATH"
        )

    # Use the same device logic as training; inference works on CPU too.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Render mode must be set at env creation time in Gymnasium.
    render_mode = "human" if args.render else None
    env = gym.make(args.env, render_mode=render_mode)

    assert isinstance(env.observation_space, gym.spaces.Box)
    assert isinstance(env.action_space, gym.spaces.Discrete)

    obs_dim = int(np.prod(env.observation_space.shape))
    n_actions = int(env.action_space.n)

    # Create an agent with the correct input/output sizes and load weights.
    agent = DQNAgent(state_dim=obs_dim, action_dim=n_actions, device=device)
    agent.load_model(str(model_path))

    returns = []

    for ep in range(1, args.episodes + 1):
        obs, _info = env.reset(seed=args.seed + ep)
        state = np.asarray(obs, dtype=np.float32)

        done = False
        ep_return = 0.0

        while not done:
            # Greedy action selection (no exploration)
            action = agent.choose_action(state, epsilon=0.0)
            next_obs, reward, terminated, truncated, _info = env.step(action)
            done = bool(terminated or truncated)

            state = np.asarray(next_obs, dtype=np.float32)
            ep_return += float(reward)

        returns.append(ep_return)
        print(f"Episode {ep}: return={ep_return:.2f}")

    env.close()

    print(f"Mean return over {args.episodes} episodes: {float(np.mean(returns)):.2f}")


if __name__ == "__main__":
    main()
