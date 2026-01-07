from __future__ import annotations

from dataclasses import dataclass
from typing import Deque, Tuple
from collections import deque
import random

import numpy as np


@dataclass(frozen=True)
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """Fixed-size FIFO buffer for experience replay."""

    def __init__(self, capacity: int, seed: int | None = None) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self._buffer: Deque[Transition] = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self._buffer)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        # Store transitions as float32 arrays to keep memory usage reasonable.
        # (Gym returns float64 by default in some envs.)
        self._buffer.append(
            Transition(
                state=np.asarray(state, dtype=np.float32),
                action=int(action),
                reward=float(reward),
                next_state=np.asarray(next_state, dtype=np.float32),
                done=bool(done),
            )
        )

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if batch_size > len(self._buffer):
            raise ValueError("Not enough samples in buffer to sample the requested batch_size")

        batch = self._rng.sample(self._buffer, k=batch_size)

        states = np.stack([t.state for t in batch], axis=0)
        actions = np.asarray([t.action for t in batch], dtype=np.int64)
        rewards = np.asarray([t.reward for t in batch], dtype=np.float32)
        next_states = np.stack([t.next_state for t in batch], axis=0)
        # Convert done to float32 because we use it in the Bellman target:
        # target = r + gamma * maxQ(next) * (1 - done)
        # So done=1.0 cancels the bootstrapped term.
        dones = np.asarray([t.done for t in batch], dtype=np.float32)  # 1.0 if done else 0.0

        return states, actions, rewards, next_states, dones
