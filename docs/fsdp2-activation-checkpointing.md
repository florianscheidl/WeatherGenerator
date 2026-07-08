# FSDP2 × activation checkpointing: boundary rules

How `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` composes with
FSDP2 (`fully_shard`), and what the relative placement of checkpoint boundaries
and FSDP unit boundaries costs. Verified against torch 2.9.1
(`torch/distributed/fsdp/_fully_shard/_fsdp_state.py`).

## FSDP2 hook model

`fully_shard(module)` makes `module` an FSDP *unit* and installs four hooks:

| Hook | Fires | Does |
|---|---|---|
| pre-forward | before `module.forward` | all-gather the unit's params |
| post-forward | after `module.forward` | reshard (if `reshard_after_forward`), register pre-backward hook on the output tensors |
| pre-backward | when grads reach the unit's *original forward output tensors* | all-gather again, set state `PRE_BACKWARD` |
| post-backward | after the unit's grads are computed | reduce-scatter grads, reshard |

Checkpointing never changes *what* is sharded or gathered — only small
per-unit param groups are ever materialized, one unit at a time. What it
changes is *how often* the hooks fire, because backward replays the forward.

## The composition escape hatch

During a checkpoint recompute, the unit's forward hooks fire again. FSDP2
short-circuits them **only if that unit's pre-backward hook has already
fired** (state == `PRE_BACKWARD`):

```python
# _fsdp_state.py (torch 2.9.1)
def _pre_forward(self, module, args, kwargs):
    # When composing with module-hook-based activation checkpointing, the
    # the pre-backward hook is responsible for the unshard
    if self._training_state == TrainingState.PRE_BACKWARD:
        return args, kwargs          # skip all-gather: params already unsharded
    ...

def _post_forward(self, module, input, output):
    # When composing with module-hook-based activation checkpointing, the
    # post-backward hook is responsible for the reshard
    if self._training_state == TrainingState.PRE_BACKWARD:
        return output                # skip reshard: backward needs params next
    ...
```

Whether a unit is in `PRE_BACKWARD` when its recompute runs depends entirely
on where the checkpoint boundary sits relative to the unit boundary.

## The three boundary cases

**1. Aligned — checkpoint region == FSDP unit** (e.g.
`fully_shard(checkpoint_wrapper(block))`, or `checkpoint(fsdp_module, ...)`):
the region's output *is* the unit's output, so the unit's pre-backward hook
fires (all-gather) *before* the recompute is triggered. The recomputed forward
then hits the escape hatch: pre-forward skips the all-gather, post-forward
skips the reshard. **Comm per unit per step: 2 all-gathers + 1 reduce-scatter —
identical to no checkpointing.** Only recompute FLOPs are extra. If wrapping
modules, apply the checkpoint wrapper first and `fully_shard` on top (AC
inside, FSDP outside), so the pre-backward hook lands on the wrapper output.

**2. Checkpoint region *inside* an FSDP unit**: the unit's pre-backward fires
at the unit output, outside the region, before backward descends to the
recompute — params are already unsharded when the recompute runs. Also 2
all-gathers. Fine.

**3. Checkpoint region *spanning multiple* FSDP units** (one big
`checkpoint()` around a function that calls many small sharded modules): the
recompute of the whole region is triggered when backward first needs a saved
tensor from it — *before* grads have propagated to the inner units' outputs.
So the inner units recompute in `IDLE` state: pre-forward all-gathers,
post-forward reshards, and then the pre-backward hook all-gathers a third
time when grads finally reach that unit. **Comm per inner unit per step: 3
all-gathers + 1 reduce-scatter** — one wasted all-gather/reshard pair each.
Still *correct* (gradients and sharding are fine), and no parameter-memory
spike (the recompute reshards each unit right away). Purely a communication
overhead, partially hidden by FSDP2's implicit prefetching.

## Requirements for the hooks to behave

1. **`use_reentrant=False` — mandatory.** Reentrant checkpointing recomputes
   under a nested backward with detached inputs; FSDP2's pre/post-backward
   hooks misfire (missing reduce-scatters, errors). FSDP2 only supports
   non-reentrant AC.
2. **At least one checkpoint input must `requires_grad`** and the region
   output must reach the loss, else the recompute (and the units' backward
   hooks) never trigger and post-backward only runs via the root final
   callback.
3. **For zero comm overhead, align boundaries** (case 1): checkpoint exactly
   the modules that are `fully_shard`ed, or shard exactly what you
   checkpoint. Coarser checkpoint regions trade +1 all-gather per inner unit
   for larger activation-memory savings — a legitimate trade, just a
   conscious one.

## Dtype conflicts: MixedPrecisionPolicy × recompute

FSDP2's mixed precision is implemented *inside the same hooks* that the
`PRE_BACKWARD` escape hatch short-circuits: `_pre_forward` casts inputs to
`param_dtype` (`cast_forward_inputs=True` by default) and `_post_forward`
casts outputs to `output_dtype` — both **after** the early return. So during
an aligned recompute (unit already in `PRE_BACKWARD`), FSDP performs **no
input or output cast**; it assumes the recompute already sees inputs in
`param_dtype`.

Whether that assumption holds depends on *where the checkpoint stashes its
replay inputs* relative to FSDP's cast:

- **Composable / wrapper AC on the same module** (`checkpoint_wrapper` /
  `torch.distributed._composable.checkpoint`, then `fully_shard` on that
  module): safe. FSDP registers its pre-forward hook with `prepend=True`
  (`_fsdp_state.py:105`), so it always runs outermost — inputs are cast to
  bf16 *before* the AC hook stashes them. The recompute replays with bf16
  inputs and reproduces identical dtypes. Apply AC first, `fully_shard`
  second (the torchtitan order).
- **Functional `checkpoint(fsdp_module, x)` wrapped around a unit from
  outside**: broken with a casting `mp_policy`. The checkpoint stashes the
  *uncast* (e.g. fp32) inputs; in backward the unit's pre-backward fires
  first (all-gather bf16 params, state → `PRE_BACKWARD`), then the recompute
  runs — and the escape hatch skips the input cast. fp32 inputs meet bf16
  params: either a matmul dtype `RuntimeError` in backward only, or type
  promotion changes recomputed dtypes and non-reentrant checkpoint's
  metadata check fails with
  `CheckpointError: Recomputed values ... have different metadata than
  during the forward pass`. Fix: cast inputs to `param_dtype` before the
  `checkpoint()` call, or switch to composable AC on the module.
- **Coarse functional regions spanning many units** (the develop-branch
  encoder): dtype-safe. Inner units recompute in `IDLE` state, so the full
  pre-forward — including the input cast — re-runs and the replay matches
  the original forward. The cost is the extra all-gather (case 3 above),
  not correctness.

Two related sharp edges in this codebase:

- **Mixed policies across units**: `target_token_engines` shards with
  fp32 `param_dtype` while everything else uses bf16, so tensor dtypes
  change at unit boundaries and glue ops between units don't self-heal.
  Manual `.to(...)` casts patching this must live *inside* the checkpoint
  region so they replay identically (any cast whose target dtype differs
  between forward and recompute recreates the metadata mismatch).
- **Non-`forward` methods bypass all FSDP hooks** — no unshard, no input
  cast. `EmbeddingEngine`'s `forward_channels`/`forward_columns` needed
  `register_fsdp_forward_method` (`model_interface.py`) for exactly this
  reason; calling an unregistered method on a sharded unit inside a
  checkpoint region fails with dtype/DTensor errors.

History: this was fought empirically on the
`exp/dtype-casting-ablation-follow-up` branch (commits "parameter dtype
whackamole", "Align checkpointing and reintroduce dtype cast at end of
forward columns" 60fe91eb, "Experimental dtype fix" f0881789) when composable
AC was aligned with FSDP units — i.e. exactly the configuration where FSDP's
skipped recompute-cast becomes observable.

## Where WeatherGenerator stands

Sharding (`model_interface.py`): `fully_shard` is applied per
MLP/attention-head module inside `ae_local_blocks`, `ae_adapter`,
`ae_global_blocks`, `fe_blocks` (with `reshard_after_forward=False`),
`latent_heads`, `target_token_engines`, plus the root `fully_shard(model)`.

Checkpointing (`encoder.py::forward`): three coarse regions —
`embed_engine`, `assimilate_local`, `ae_global_engine` — each spanning many
FSDP units. That is **case 3**: every unit inside these regions pays one
extra all-gather + reshard per training step during backward recompute, in
exchange for dropping all activations of the region. Correctness is
unaffected.

Additional multiplier: `assimilate_local_project_chunked` runs
`ae_local_engine` once per chunk, so its units all-gather/reshard once per
chunk in forward — and again per chunk in the recompute. This chunk-loop comm
cost exists without AC; checkpointing doubles it.

`fe_blocks` use `reshard_after_forward=False`, so their post-forward reshard
is a no-op regardless; the extra recompute all-gather is skipped there too
(params stay unsharded until post-backward).

## Measuring it

In an nsys/torch-profiler trace, count `nccl AllGather` (or
`FSDP::all_gather`, `FSDP::pre_forward` record_function ranges) per unit per
step: 2 means aligned/no-AC behavior, 3 means the wasted recompute gather.
`FSDP::post_forward` appearing inside the backward pass is the recompute
reshard from case 3.
