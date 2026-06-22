# multi-gpu-ppo

Demonstrates: distributed RL training (PyTorch DDP / torchrun).

A minimal PPO agent wired for multi-GPU data-parallel training with PyTorch
`DistributedDataParallel`, launched via `torchrun`. The reinforcement-learning
core is intentionally small; the point of the project is correct, real
distributed-training plumbing.

**Status: scaffold (needs multi-GPU to fully run; runs single-process for smoke).**

## Launch

Multi-GPU (one process per GPU):

```bash
torchrun --nproc_per_node=2 train_ddp.py
```

Single-process smoke run (CPU or single GPU, no torchrun required):

```bash
python train_ddp.py --updates 2
```

## What DDP does here

`DistributedDataParallel` runs an identical copy of the model in each worker
process (one per GPU). Each process collects its own rollout from a separate
environment instance seeded with a rank offset, so the workers gather disjoint
trajectories — the RL equivalent of `DistributedSampler` sharding a dataset
across workers. During the backward pass, DDP all-reduces (averages) the
gradients across all processes before the optimizer step, so every replica
stays in sync and effectively trains on `world_size`× the data per update.

The wiring this project demonstrates:

- `init_process_group` / `destroy_process_group` lifecycle (`nccl` on GPU,
  `gloo` fallback on CPU)
- per-rank device selection from `LOCAL_RANK`
- env-step sharding across ranks via rank-offset seeds
- model wrapped in `DistributedDataParallel`
- `all_reduce` for cross-rank metric aggregation
- rank-0-only logging and checkpointing (DDP unwrapped before saving)

When launched without `torchrun` (i.e. `RANK`/`WORLD_SIZE` unset), the script
degrades to a single process and skips the DDP wrapper, so it still runs for a
smoke test.

## Install

```bash
pip install -r requirements.txt
```

## Notes

This is a scaffold. It has been smoke-tested as a single process; the
multi-GPU path requires a multi-GPU host (or multiple CPU processes via
`torchrun`) to exercise fully. No benchmark results are claimed.

## License

MIT — see [LICENSE](LICENSE).
