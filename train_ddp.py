"""
Multi-GPU PPO training scaffold using PyTorch DistributedDataParallel (DDP).

Launch (multi-GPU):
    torchrun --nproc_per_node=2 train_ddp.py

Smoke run (single process, no torchrun needed):
    python train_ddp.py --updates 2

The RL logic here is a deliberately minimal PPO so the focus stays on the
distributed-training wiring. The DDP plumbing is real:
  * init_process_group / destroy_process_group lifecycle
  * per-rank device selection
  * env-step sharding across ranks (DistributedSampler-style data sharding)
  * model wrapped in DistributedDataParallel so gradients all-reduce
  * the script degrades cleanly to a single process when launched without
    torchrun (RANK/WORLD_SIZE unset), so it runs for a smoke test on CPU or
    a single GPU.
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

from ppo_core import gae_advantages, normalize

try:
    import gymnasium as gym
except ImportError as exc:  # pragma: no cover - dependency guard
    raise SystemExit(
        "gymnasium is required. Install with: pip install -r requirements.txt"
    ) from exc


# --------------------------------------------------------------------------- #
# Distributed setup
# --------------------------------------------------------------------------- #
def is_distributed() -> bool:
    """True when launched under torchrun (env vars set and world_size > 1)."""
    return "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1


def setup_distributed() -> tuple[int, int, int, torch.device]:
    """
    Initialise the process group and pick this rank's device.

    Returns (rank, world_size, local_rank, device).

    When not launched under torchrun this is a no-op that returns a
    single-process configuration so the script still runs for a smoke test.
    """
    if not is_distributed():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return 0, 1, 0, device

    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    # nccl on GPU, gloo as a CPU-friendly fallback so multi-process CPU
    # smoke runs still work.
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    return rank, world_size, local_rank, device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int) -> bool:
    return rank == 0


# --------------------------------------------------------------------------- #
# Minimal actor-critic
# --------------------------------------------------------------------------- #
class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.policy = nn.Linear(hidden, n_actions)
        self.value = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(obs)
        return self.policy(h), self.value(h).squeeze(-1)


# --------------------------------------------------------------------------- #
# Rollout + PPO update (minimal, single-env per rank)
# --------------------------------------------------------------------------- #
def collect_rollout(env, model, device, steps, gamma, lam):
    """
    Collect `steps` transitions from this rank's own environment instance.

    Each rank rolls its own env with a rank-offset seed, so the workers see
    disjoint trajectories -- DistributedSampler-style sharding of the data
    that feeds the gradient.
    """
    obs_buf, act_buf, logp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []

    obs, _ = env.reset()
    for _ in range(steps):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        with torch.no_grad():
            logits, value = model(obs_t.unsqueeze(0))
            dist_pi = torch.distributions.Categorical(logits=logits)
            action = dist_pi.sample()
            logp = dist_pi.log_prob(action)

        next_obs, reward, terminated, truncated, _ = env.step(int(action.item()))
        done = terminated or truncated

        obs_buf.append(obs_t)
        act_buf.append(action.squeeze(0))
        logp_buf.append(logp.squeeze(0))
        val_buf.append(value.squeeze(0))
        rew_buf.append(float(reward))
        done_buf.append(done)

        obs = next_obs
        if done:
            obs, _ = env.reset()

    # Bootstrap value for the (possibly truncated) tail of the rollout.
    with torch.no_grad():
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        _, last_value = model(obs_t.unsqueeze(0))
        last_value = float(last_value.squeeze(0).item())

    # GAE advantages + returns are computed by the rank-agnostic core module
    # (see ppo_core.py). It is plain float math, so the identical code is
    # covered by the pure-numpy unit test in tests/test_core.py.
    values_list = [float(v.item()) for v in val_buf]
    adv_list = gae_advantages(
        rew_buf, values_list, done_buf, gamma=gamma, lam=lam, last_value=last_value
    )
    # Return target = advantage + value baseline (the GAE return).
    returns_list = [a + v for a, v in zip(adv_list, values_list)]

    return {
        "obs": torch.stack(obs_buf),
        "actions": torch.stack(act_buf),
        "logp_old": torch.stack(logp_buf),
        "values": torch.stack(val_buf),
        "advantages": torch.as_tensor(adv_list, dtype=torch.float32, device=device),
        "returns": torch.as_tensor(returns_list, dtype=torch.float32, device=device),
    }


def ppo_update(model, optimizer, batch, clip=0.2, epochs=4, vf_coef=0.5, ent_coef=0.01):
    """
    Standard clipped-objective PPO. When `model` is a DDP instance the
    backward pass triggers gradient all-reduce across ranks automatically,
    so every worker ends an update with identical synchronised weights.
    """
    obs = batch["obs"]
    actions = batch["actions"]
    logp_old = batch["logp_old"].detach()
    returns = batch["returns"]
    # Advantages were computed (via GAE) in collect_rollout; whiten them here.
    # normalize() is the rank-agnostic core helper, shared with the numpy test.
    adv = normalize(batch["advantages"].detach())

    last_loss = 0.0
    for _ in range(epochs):
        logits, values = model(obs)
        dist_pi = torch.distributions.Categorical(logits=logits)
        logp = dist_pi.log_prob(actions)
        entropy = dist_pi.entropy().mean()

        ratio = torch.exp(logp - logp_old)
        unclipped = ratio * adv
        clipped = torch.clamp(ratio, 1 - clip, 1 + clip) * adv
        policy_loss = -torch.min(unclipped, clipped).mean()
        value_loss = F.mse_loss(values, returns)

        loss = policy_loss + vf_coef * value_loss - ent_coef * entropy

        optimizer.zero_grad()
        loss.backward()  # DDP all-reduces grads here when distributed
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()
        last_loss = float(loss.item())

    return last_loss


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def train(args) -> None:
    rank, world_size, local_rank, device = setup_distributed()

    if is_main_process(rank):
        mode = f"distributed (world_size={world_size})" if world_size > 1 else "single-process"
        print(f"[rank {rank}] running in {mode} on {device}")

    # Each rank gets a distinct seed -> disjoint trajectories (data sharding).
    env = gym.make(args.env)
    seed = args.seed + rank
    env.reset(seed=seed)
    torch.manual_seed(seed)

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    model = ActorCritic(obs_dim, n_actions).to(device)

    if world_size > 1:
        ddp_kwargs = {}
        if device.type == "cuda":
            ddp_kwargs["device_ids"] = [local_rank]
            ddp_kwargs["output_device"] = local_rank
        model = DDP(model, **ddp_kwargs)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for update in range(args.updates):
        batch = collect_rollout(
            env, model, device, args.rollout_steps, args.gamma, args.gae_lambda
        )
        loss = ppo_update(model, optimizer, batch)

        # Aggregate the mean return across ranks just for logging.
        mean_return = batch["returns"].mean()
        if world_size > 1:
            dist.all_reduce(mean_return, op=dist.ReduceOp.SUM)
            mean_return = mean_return / world_size

        if is_main_process(rank):
            print(
                f"[update {update + 1}/{args.updates}] "
                f"loss={loss:.4f} mean_return={float(mean_return):.3f}"
            )

    # Only rank 0 persists the checkpoint; unwrap DDP first.
    if is_main_process(rank) and args.save_path:
        state = model.module.state_dict() if world_size > 1 else model.state_dict()
        torch.save(state, args.save_path)
        print(f"[rank {rank}] saved checkpoint to {args.save_path}")

    env.close()
    cleanup_distributed()


def parse_args():
    p = argparse.ArgumentParser(description="Multi-GPU PPO (DDP) scaffold")
    p.add_argument("--env", default="CartPole-v1", help="Gymnasium env id")
    p.add_argument("--updates", type=int, default=10, help="PPO update iterations")
    p.add_argument("--rollout-steps", type=int, default=256, help="steps per rollout per rank")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-path", default="", help="optional checkpoint path (rank 0 only)")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
