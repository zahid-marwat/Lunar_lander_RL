from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .network import QNetwork
from .replay_buffer import ReplayBuffer


@dataclass
class DQNHyperParams:
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 128
    buffer_size: int = 100_000
    min_buffer_size: int = 5_000
    target_update_every_steps: int = 1_000
    train_every_steps: int = 1
    grad_clip_norm: float = 10.0


class DQNAgent:
    """Vanilla DQN with experience replay + target network.

    High-level idea:
    - We approximate the action-value function Q(s, a) with a neural network (the "online" Q-net).
    - We store transitions (s, a, r, s', done) into a replay buffer.
    - We periodically sample random mini-batches from the buffer and do gradient descent.
    - We stabilize learning by using a separate "target" network for bootstrap targets.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        device: torch.device,
        hparams: DQNHyperParams | None = None,
        seed: int | None = None,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.device = device

        self.hparams = hparams or DQNHyperParams()

        self.q_net = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_q_net = QNetwork(self.state_dim, self.action_dim).to(self.device)
        self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.target_q_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=self.hparams.lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss is usually more stable than MSE

        self.replay = ReplayBuffer(capacity=self.hparams.buffer_size, seed=seed)

        self._rng = np.random.default_rng(seed)
        self._global_step = 0

    @property
    def global_step(self) -> int:
        return self._global_step

    def choose_action(self, state: np.ndarray, epsilon: float) -> int:
        """Epsilon-greedy action selection.

        With probability epsilon: explore (random action)
        Otherwise: exploit (argmax_a Q(s,a))
        """
        if self._rng.random() < float(epsilon):
            return int(self._rng.integers(self.action_dim))

        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_t)
            action = int(torch.argmax(q_values, dim=1).item())
        return action

    def store(self, state, action, reward, next_state, done) -> None:
        # Store one transition into the replay buffer.
        self.replay.push(state, action, reward, next_state, done)

    def maybe_learn(self) -> dict[str, float] | None:
        """Run one gradient update if conditions are met.

        This is called every environment step.
        It returns training metrics (e.g., loss) when an update happens, else None.
        """
        self._global_step += 1

        if len(self.replay) < self.hparams.min_buffer_size:
            return None

        if (self._global_step % self.hparams.train_every_steps) != 0:
            return None

        # Sample a random batch. Randomization breaks temporal correlation.
        states, actions, rewards, next_states, dones = self.replay.sample(self.hparams.batch_size)

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device).unsqueeze(1)
        next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Q(s,a) from online network.
        # q_net(states_t) -> [B, action_dim], gather selects the chosen actions -> [B, 1]
        q_sa = self.q_net(states_t).gather(1, actions_t)

        # Target: r + gamma * max_a' Q_target(s', a') * (1 - done)
        # done==1.0 turns off bootstrapping at terminal states.
        with torch.no_grad():
            max_next_q = self.target_q_net(next_states_t).max(dim=1, keepdim=True).values
            target = rewards_t + self.hparams.gamma * max_next_q * (1.0 - dones_t)

        loss = self.loss_fn(q_sa, target)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if self.hparams.grad_clip_norm is not None and self.hparams.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), self.hparams.grad_clip_norm)

        self.optimizer.step()

        if (self._global_step % self.hparams.target_update_every_steps) == 0:
            self.update_target()

        return {"loss": float(loss.item())}

    def update_target(self) -> None:
        # Hard update: copy online weights -> target weights.
        self.target_q_net.load_state_dict(self.q_net.state_dict())

    def save_model(self, path: str) -> None:
        # We save enough to resume training (optimizer + step counter), not just inference weights.
        payload = {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "q_net": self.q_net.state_dict(),
            "target_q_net": self.target_q_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "global_step": self._global_step,
            "hparams": self.hparams.__dict__,
        }
        torch.save(payload, path)

    def load_model(self, path: str) -> None:
        # Loads weights + optimizer state (so you can keep training if you want).
        payload = torch.load(path, map_location=self.device)

        if payload.get("state_dim") != self.state_dim or payload.get("action_dim") != self.action_dim:
            raise ValueError("Loaded model dimensions do not match current agent")

        self.q_net.load_state_dict(payload["q_net"])
        self.target_q_net.load_state_dict(payload["target_q_net"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self._global_step = int(payload.get("global_step", 0))
