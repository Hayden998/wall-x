# Scripts

This directory contains the public Wall-X command-line helpers. Run commands
from the repository root unless noted otherwise.

## Inference smoke test

Use `fake_inference.py` to verify that a checkpoint can be loaded and can
produce one action chunk from a synthetic LIBERO-style observation.

```bash
python scripts/fake_inference.py \
  --checkpoint-path /path/to/checkpoint
```

If the training config is not stored next to the checkpoint as `config.yml` or
`config.yaml`, pass it explicitly:

```bash
python scripts/fake_inference.py \
  --checkpoint-path /path/to/checkpoint \
  --train-config-path /path/to/config.yml
```

## LIBERO evaluation

`run_libero.sh` is a small shell wrapper around `infer_libero.py`.

```bash
bash scripts/run_libero.sh /path/to/checkpoint
```

Useful environment variables:

```bash
CHECKPOINT_PATH=/path/to/checkpoint
TRAIN_CONFIG_PATH=/path/to/config.yml
TASK_SUITE_NAME=libero_spatial
TASK_INDICES=0,1,2
NUM_TRIALS_PER_TASK=50
CUDA_ID=0
SMOKE=1
MAX_INFER_TIMES=52
```

`MAX_INFER_TIMES` is optional. When omitted, the launcher uses suite-specific
defaults aligned with the LIBERO evaluator: spatial 22, object 28, goal 30,
libero_10 52, and libero_90 40 action chunks.

For full control, call the Python entry directly:

```bash
python scripts/infer_libero.py \
  --checkpoint-path /path/to/checkpoint \
  --task-suite-name libero_spatial \
  --num-trials-per-task 50 \
  --driver-mode in_process
```

You can also pass a complete harrix eval config:

```bash
python scripts/infer_libero.py --config /path/to/eval_config.yml
```

## WebSocket serving

The existing checkpoint-based launcher remains available:

```bash
bash scripts/run_serving.sh \
  --checkpoint-path /path/to/checkpoint \
  --port 43810 --serialize-actions
```

For the synchronous dual-head engine, use its reviewed JSON/YAML configuration:

```bash
bash scripts/run_serving.sh \
  --engine-config /path/to/engine.json \
  --cuda-id 0 --host 0.0.0.0 --port 43810 \
  --report /tmp/wallx-startup-check.json
```

This routes to the same unified engine used by the SDK validation workflow:
checkpoint/calibration fingerprints and the existing golden must pass before
the WebSocket server opens. The engine config selects `off`, `prepared` or
`cuda_graph` acceleration and returns serialized desktop actions.
No checkpoint path or `--serialize-actions` flag is needed in this mode.

Host and port come from the engine config unless overridden explicitly by
`--host` / `--port` or the `HOST` / `PORT` environment variables; CLI values
take precedence. The launcher's legacy address defaults do not override the
engine config. `--cuda-id` (or `CUDA_ID`, default 0) sets CUDA visibility;
the config's `device` refers to that visible device list, normally `cuda:0`.
`PYTHON_BIN` selects the interpreter. `ENGINE_CONFIG` and `ENGINE_REPORT`
are environment alternatives to `--engine-config` and `--report`.

Model settings, preprocessing and calibration come from the engine config.
Legacy model environment variables such as `CHECKPOINT_PATH` are ignored
in engine mode. Explicit legacy CLI options, including `--checkpoint-path`,
`--train-config-path`, `--serialize-actions` and arguments after `--`, are
rejected rather than silently ignored. Put those settings in the engine config.
`--report` is supported only with `--engine-config`; its parent directory
must exist.

Add `--dry-run` to print the resolved command without importing Python,
checking assets, loading the model or opening a socket. Relative engine asset
paths resolve against the config file. Use the actual robot's reviewed
calibration and matching golden, not another robot's example offsets.

See [the engine guide](../docs/cerebellum_engine.md) and
[the acceleration guide](../docs/inference_acceleration.md) for configuration,
golden lifecycle and deployment requirements.

## RoboDojo serving

`run_robodojo_serving.sh` serves a flow checkpoint over the RoboDojo
(XPolicyLab) WebSocket protocol, including batched requests from parallel
simulator environments.

```bash
CUDA_ID=0 bash scripts/run_robodojo_serving.sh \
  --checkpoint-path /path/to/checkpoint \
  --norm-key ex_normal \
  --port 19000 \
  --replan-steps 16
```

Each request returns `--replan-steps` actions as
`{left,right}_ee_pose` (`xyz + quaternion wxyz`) and
`{left,right}_ee_joint_state`. Relative actions are composed with the observed
end-effector pose in the frame recorded in the checkpoint config. The first
request for each new batch size is slower while kernels autotune.

### Keyframe memory

Checkpoints trained with the `keyframe_memory_packing` epilogue are detected
from their config (`--memory auto`, the default) and served in two passes per
request: every `--memory-select-stride` frames (default 48) a selection pass
decides which recent head-camera frames to keep, and the action pass sees the
kept frames in its prompt. The memory is held by the client: each observation
carries the state returned by the previous response (`kfmem_client_state_v1`,
documented in `wall_x/serving/robodojo/memory_protocol.py`), so the server
keeps no per-episode state and does not batch requests. Observations need a
`task_id`; `--memory-tasks` restricts memory to a list of tasks.

### Residual refiner

A checkpoint whose `vla_config.refiner` is enabled carries a second set of
action-branch weights (`*_refiner`) that run once after flow sampling and add a
residual to the sampled chunk. Nothing needs to be configured at serving time,
but `--num-inference-timesteps` must equal the refiner's `num_steps`; any other
value, an enabled refiner without weights, or refiner weights in a checkpoint
whose config has it disabled, is refused at load or first request.

## Dataset and checkpoint utilities

- `compute_norm_stats.py`: compute action normalization statistics for a
  LeRobot dataset.
- `merge_sharded_weights.py`: merge FSDP sharded checkpoint files into a single
  checkpoint directory.
- `normalize.py`: helper for generating normalization files from dataset
  statistics.

Most scripts support `--help` for their command-line options.
