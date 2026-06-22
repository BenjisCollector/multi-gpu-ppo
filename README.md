# multi-gpu-ppo

Demonstrates: distributed RL training (PyTorch DDP / `torchrun`).

A compact PPO agent wired for multi-GPU **data-parallel** training with PyTorch
`DistributedDataParallel` (DDP). The reinforcement-learning algorithm
(actor-critic + clipped PPO objective + GAE) is intentionally small; the point
of the project is **correct, real distributed-training plumbing** — and a clean
separation between the rank-agnostic algorithm math and the device/process
wiring.

## Layout

| File | Role |
| --- | --- |
| `train_ddp.py` | DDP process lifecycle, rollout, PPO update, training loop |
| `ppo_core.py` | Rank-agnostic, torch-free PPO math (GAE, discounted returns, advantage normalisation) |
| `tests/test_core.py` | Pure-numpy unit tests for `ppo_core.py` — **no torch required** |
| `.github/workflows/ci.yml` | `py_compile` + numpy tests, green without torch |

## Launch

### Single-process smoke run (CPU or single GPU — no `torchrun`)

```bash
python train_ddp.py --updates 2
```

This is the fast sanity check. With `RANK`/`WORLD_SIZE` unset the script runs as
one process, skips the DDP wrapper entirely, and picks `cuda` if available else
`cpu`.

### Multi-GPU (one process per GPU)

```bash
torchrun --nproc_per_node=2 train_ddp.py --updates 10
```

`torchrun` sets `RANK`, `WORLD_SIZE`, and `LOCAL_RANK` per process; the script
detects them and switches into the distributed path. You can also exercise the
distributed path **without GPUs** by spawning multiple CPU processes — the code
falls back to the `gloo` backend:

```bash
torchrun --nproc_per_node=2 train_ddp.py --updates 2   # CPU -> gloo
```

## What DDP does here

`DistributedDataParallel` runs an identical copy of the model in each worker
process (typically one process per GPU). The lifecycle:

1. **Init.** Each process joins a process group (`init_process_group`), using
   `nccl` on GPU or `gloo` on CPU.
2. **Device.** Each process pins itself to its own GPU via `LOCAL_RANK`
   (`torch.cuda.set_device`), so rank *k* owns `cuda:k`.
3. **Data sharding.** Each process collects its own rollout from a **separate
   environment instance seeded with a rank offset** (`seed + rank`), so the
   workers gather disjoint trajectories. This is the RL equivalent of
   `DistributedSampler` sharding a dataset across workers — no two ranks train
   on the same transitions.
4. **Forward/backward.** Each replica computes its own loss on its own shard.
5. **Gradient all-reduce.** During `loss.backward()`, DDP averages the
   gradients across all processes (see below) before the optimizer step.
6. **Teardown.** `destroy_process_group()` on exit.

Net effect: every replica steps the optimizer with the *same* averaged gradient,
so the weights stay bit-for-bit in sync and the effective batch per update is
`world_size`× a single worker's rollout.

### The gradient all-reduce, explained

This is the heart of data-parallel training. Each of the `N` processes holds the
same parameters θ but a different data shard, so each computes a different local
gradient `gᵢ = ∂Lᵢ/∂θ`. To behave like one big batch, every process needs the
**average** gradient `ḡ = (1/N) Σ gᵢ` before stepping the optimizer.

DDP achieves this with an **all-reduce** collective: a sum-reduction whose result
is delivered back to *every* participant (not just rank 0). DDP registers
autograd hooks on the parameters, so as gradients become ready during the
backward pass it buckets them and fires `all_reduce(SUM)` in the background,
overlapping communication with the rest of backprop. It then divides by
`world_size` to get the mean. Because all ranks start from identical weights and
apply the identical averaged gradient, they remain identical after
`optimizer.step()` — no explicit weight broadcast is needed after the initial
sync.

The same all-reduce primitive is used **explicitly** in this code for metric
logging: the per-rank mean return is `all_reduce`-summed and divided by
`world_size` so rank 0 can print a true global average rather than just its own
shard's.

### Rank-agnostic core vs. distributed wiring

The advantage/return math lives in `ppo_core.py` and never imports torch. It is
plain float arithmetic (`gae_advantages`, `discounted_returns`, `normalize`)
that operates identically on a per-rank rollout regardless of how many ranks
exist — advantages are whitened *locally* per rank; it's the **gradients**, not
the advantages, that get all-reduced. Keeping this logic torch-free is what lets
CI test the algorithm with only numpy installed.

## Test

```bash
pip install numpy pytest
pytest -q tests/test_core.py
```

The tests import only `numpy` and `ppo_core` — they verify the GAE recursion,
discounted-return boundary handling, the λ=1 ⇒ `returns − values` identity, and
advantage normalisation, all without torch.

## Install (full training)

```bash
pip install -r requirements.txt   # torch + gymnasium
```

## CI

`.github/workflows/ci.yml` installs only `numpy` + `pytest`, runs `py_compile`
on `train_ddp.py` and `ppo_core.py` (a syntax/import-structure check that does
not require torch to be importable), then runs the numpy test suite. The heavy
torch dependency and the multi-GPU path are intentionally **not** exercised in
CI — they need real GPUs or multiple processes — so CI stays fast and green.

## Notes

The single-process path has been smoke-tested; the multi-GPU path requires a
multi-GPU host (or multiple CPU processes via `torchrun`) to exercise fully. No
benchmark results are claimed — this project is about the distributed-training
mechanics, not state-of-the-art RL scores.

## License

MIT — see [LICENSE](LICENSE).
