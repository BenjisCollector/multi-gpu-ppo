"""
Rank-agnostic PPO math.

These functions contain the parts of the PPO algorithm that have nothing to do
with distributed training, torch, or environments: turning a sequence of
rewards into discounted returns / GAE advantages, and normalising advantages.

They are written against the array protocol that both ``numpy.ndarray`` and
``torch.Tensor`` implement (indexing, arithmetic, ``.mean()``, ``.std()``), so
the exact same code path runs under the torch training loop *and* under the
pure-numpy unit test in ``tests/test_core.py``. No torch import lives here, so
the core logic is testable on a machine with only numpy installed.
"""

from __future__ import annotations

from typing import Sequence


def discounted_returns(
    rewards: Sequence[float],
    dones: Sequence[bool],
    gamma: float,
) -> list[float]:
    """
    Monte-Carlo discounted return for each timestep.

    ``return_t = r_t + gamma * return_{t+1} * (1 - done_t)``

    The ``done`` flag stops the discounted sum from bleeding rewards across an
    episode boundary: when ``done_t`` is true the bootstrap from the next step
    is zeroed.

    Pure Python/float math -- works without numpy or torch.
    """
    if len(rewards) != len(dones):
        raise ValueError("rewards and dones must be the same length")

    returns: list[float] = [0.0] * len(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        not_done = 0.0 if dones[t] else 1.0
        running = float(rewards[t]) + gamma * running * not_done
        returns[t] = running
    return returns


def gae_advantages(
    rewards: Sequence[float],
    values: Sequence[float],
    dones: Sequence[bool],
    gamma: float,
    lam: float,
    last_value: float = 0.0,
) -> list[float]:
    """
    Generalised Advantage Estimation (Schulman et al., 2016).

    ``delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)``
    ``A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1}``

    ``last_value`` is the critic's estimate of the state *after* the final
    collected step, used to bootstrap the truncated tail of the rollout.

    Pure Python/float math -- works without numpy or torch.
    """
    n = len(rewards)
    if not (len(values) == len(dones) == n):
        raise ValueError("rewards, values and dones must be the same length")

    advantages: list[float] = [0.0] * n
    gae = 0.0
    next_value = last_value
    for t in reversed(range(n)):
        not_done = 0.0 if dones[t] else 1.0
        delta = float(rewards[t]) + gamma * next_value * not_done - float(values[t])
        gae = delta + gamma * lam * not_done * gae
        advantages[t] = gae
        next_value = float(values[t])
    return advantages


def normalize(x, eps: float = 1e-8):
    """
    Zero-mean, unit-variance normalisation.

    Accepts anything implementing ``.mean()`` / ``.std()`` -- a numpy array, a
    torch tensor, or (via the fallback below) a plain Python sequence. This is
    the per-rank advantage whitening used inside the PPO update.

    NOTE: normalisation here is intentionally *local* to the caller's batch. In
    the distributed trainer each rank normalises its own advantages; the
    gradients (not the advantages) are what get all-reduced across ranks.
    """
    if hasattr(x, "mean") and hasattr(x, "std"):
        mean = x.mean()
        std = x.std()
        return (x - mean) / (std + eps)

    # Pure-Python fallback for plain lists/tuples.
    seq = [float(v) for v in x]
    n = len(seq)
    if n == 0:
        return seq
    mean = sum(seq) / n
    var = sum((v - mean) ** 2 for v in seq) / n
    std = var ** 0.5
    return [(v - mean) / (std + eps) for v in seq]
