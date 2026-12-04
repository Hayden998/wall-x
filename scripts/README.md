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

Use the same checkpoint argument for ordinary models and dual-head deployments:

```bash
bash scripts/run_serving.sh \
  --checkpoint-path /path/to/checkpoint \
  --cuda-id 0 --host 0.0.0.0 --port 43810
```

When `deployment/engine.json` exists inside the checkpoint, the launcher
automatically uses the unified synchronous engine. That config selects
`off`, `prepared` or `cuda_graph` acceleration; the engine verifies assets
and the reviewed golden before opening the WebSocket server. Desktop actions
are already serialized; `--serialize-actions` is accepted but unnecessary.
Without deployment settings, ordinary models keep the legacy launcher and
return raw actions by default; use `--serialize-actions` if needed.

A portable dual-head checkpoint has this layout:

```text
checkpoint/
  model.safetensors
  config.json
  config.yml
  serving_assets/
  ... tokenizer and normalizer assets ...
  deployment/
    engine.json
    golden_selfcheck.npz
```

Set `checkpoint_dir: ".."` and `golden_path: "golden_selfcheck.npz"` in the
deployment config, along with the actual robot's reviewed calibration.
Paths resolve against the config file, so copying the complete directory
preserves them. Existing exported bundles with `golden_path:
"../golden_selfcheck.npz"` are also supported. Model maintainers must supply
the existing reviewed golden; startup never generates or replaces it.

A recognized dual-head model without deployment settings is rejected rather
than silently falling back to a service without selfcheck. Malformed configs,
checkpoint mismatches and missing golden files also fail startup. A directory,
a checkpoint file within it, or a symlink can be passed to `--checkpoint-path`.

For an explicit JSON/YAML deployment override, use `--engine-config`.
If an explicit `--checkpoint-path` is also supplied, the config must resolve
to that checkpoint. This supports robot-specific configs without editing the
shared model directory. A `CHECKPOINT_PATH` environment value does not override
an explicitly selected engine config.

Host/port use the deployment config unless overridden by `--host` /
`--port` or `HOST` / `PORT`; CLI values take precedence. `--cuda-id`
(or `CUDA_ID`, default 0) sets CUDA visibility; the engine's `device`
refers to that visible list, normally `cuda:0`. `PYTHON_BIN` selects Python.
`ENGINE_CONFIG` and `ENGINE_REPORT` are environment alternatives to
`--engine-config` and `--report`.

Model settings, preprocessing and calibration come from the engine config.
Other legacy model environment variables are ignored in engine mode.
Explicit model overrides such as `--train-config-path`, `--raw-actions`
and arguments after `--` are rejected; put supported settings in the config.
`--report /tmp/startup-check.json` writes the engine selfcheck report; its
parent directory must exist. It is not supported by the legacy launcher.

Add `--dry-run` to perform lightweight config discovery and print the command,
without loading models, hashing assets or opening sockets. It is not a
replacement for startup validation.

Serving logs are enabled at INFO level by both launch paths. After a successful
socket bind, the service-ready message prints the listening address and indicates
that the server is waiting for clients. Connection and disconnection logs include
a connection ID. Every received inference request logs its start, completion or
failure, with a per-connection request ID and elapsed time. Completion is logged
after sending the response; it does not imply that a robot executed the actions.
Image, state, instruction and action payloads are not included in these lifecycle
messages. Unified startup also reports asset validation, model loading and golden
checking stages. Existing processes require a restart to pick up log changes.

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
