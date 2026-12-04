# Unified Cerebellum inference configuration and numerical self-check

This entry point targets the migrated TR-063 2B dual-head checkpoint, synchronous
Flow inference, and the desktop client protocol. It does not enable training,
fine-tuning, RTC, or robot actuation. Supported acceleration modes are described
in [the acceleration guide](inference_acceleration.md). The legacy serving CLI
remains available for existing deployments.

## One configuration for checking and serving

Copy `inference_configs/tr063_55k_desktop.example.json` to
`<checkpoint>/deployment/engine.json`, and place the reviewed
`golden_selfcheck.npz` beside it. The template uses `checkpoint_dir: ".."`
and `golden_path: "golden_selfcheck.npz"`. Relative paths resolve against the
configuration file, not the working directory. Quote the robot ID as a string.
The supplied gripper offsets and robot ID belong to the previously validated
10070 spoon replay; they are not calibration defaults for every robot.

The recommended serving launcher is the existing public shell script:

```bash
bash scripts/run_serving.sh \
  --checkpoint-path /path/to/checkpoint \
  --cuda-id 0 --host 0.0.0.0 --port 43810 \
  --report /tmp/wallx-startup-check.json
```

Without explicit host/port arguments or HOST/PORT environment settings, the
engine config's address is preserved. These deployment-only overrides do not
change golden semantics. The config's device index is relative to
`--cuda-id` / `CUDA_ID`. `PYTHON_BIN` selects the interpreter; `--dry-run`
prints the command without loading the model. Legacy model flags cannot be
mixed with engine mode: the JSON/YAML owns model, calibration and output
settings. `--serialize-actions` is accepted because serialization is already on.
The report's parent directory must exist.

The launcher detects `deployment/engine.json` automatically. Ordinary checkpoints
without it use the legacy path; recognized dual-head checkpoints without it
fail with instructions to supply a deployment config. `--engine-config` remains
available as an explicit robot-specific override. If both paths are explicit,
the config must target the selected checkpoint. Existing exported bundles use
the same deployment layout and are discovered automatically.

For configuration inspection, standalone checks or direct Python serving,
run from the repository root in the inference environment:

```bash
python -m scripts.cerebellum_inference show-config --config /path/to/engine.json
python -m scripts.cerebellum_inference selfcheck --config /path/to/engine.json --report /path/to/check.json
python -m scripts.cerebellum_inference serve --config /path/to/engine.json --report /path/to/startup-check.json
```

The server opens its socket only after the golden check passes. A missing golden,
checkpoint/calibration hash mismatch, configuration mismatch, invalid output, or
numerical drift fails startup. The default binding is loopback. Choose the
deployment address explicitly and an available port; the launcher example uses 43810.

The typed `WallXEngineConfig` validates the supported mode, normalization identity,
horizon, denoising steps, history limit, calibration, and client override policy.
The engine reuses `WallXPolicy`, existing preprocessing, action restoration,
serialization, and MsgPack transport. Full 32-row desktop serialization contains
one current-state anchor and 31 predicted command rows. Predictions are not
automatically treated as acknowledged history.

This is a one-engine-per-process adapter. Construct it before importing the
legacy model wrapper. Configuration replaces the legacy environment settings
for preprocessing, autocast, vision attention, gripper calibration, control
context, and related runtime switches before model imports; later changes are
rejected. This avoids import-time environment caching. Fast preprocessing/GPU
resize are disabled in this validated path. Precision is the existing selected
bfloat16-parameter plus autocast behavior, not a blanket conversion of all tensors.
Unsupported precision/RTC/compile modes fail explicitly. CUDA visibility and
package installation remain deployment concerns.

## Baseline lifecycle

The model maintainer records a baseline once, after reviewing the implementation:

```bash
python -m scripts.cerebellum_inference record-golden --config /path/to/engine.json --report /path/to/record.json
```

Recording refuses to overwrite an existing file. Normal checks and server startup
never regenerate it. Do not resolve a failing check by recording a fresh baseline
without reviewing the change. Distribute the reviewed golden file alongside its
configuration and checkpoint. The artifact can live beside the checkpoint or in
a separate deployment bundle; the tools do not modify checkpoint weights or its
existing manifests.

`golden_selfcheck.npz` uses no pickle. It stores exact JPEG request inputs,
state, history, control context, and initial noise, plus reference arrays for:

- normalized predicted actions;
- decoded physical actions;
- valid-row counts and horizon;
- both serialized arm trajectories.

Cases cover L=0, L=2, and L=4 when permitted by `max_history_steps`. Images and
states are synthetic fixtures, not private dataset samples. Both raw and serialized
inference paths receive identical fixed noise. The check also exercises MsgPack
round-trip equality. Fingerprints cover model weights, tokenizer/configuration,
normalizers, serving assets, and an optional external control-context file.
Deployment paths, device index, host, and port may change; inference settings and
asset contents must match.

Float comparison is elementwise `abs(actual-reference) <= 1e-5 + 1e-4*abs(reference)`.
Counts are exact; shapes and finiteness must match. Reports include per-output
maximum/mean absolute errors, dependency versions, GPU identity, checkpoint audit,
and the golden file SHA256. These tolerances are regression thresholds in each
array's own units, not a task-success or physical safety criterion. Different GPU
architectures or kernels still require validation; a tolerance increase needs
review rather than automatic acceptance.

The generated artifact is labeled `current_port_regression_baseline`. It detects
regressions from this reviewed port; it does **not** establish independent parity
with the unpublished original implementation, prove task success, or replace
recorded-data replay and hardware validation.

## CPU tests

```bash
python -m unittest discover -s tests -p test_cerebellum_engine.py -v
```

Tests cover configuration parsing, portable paths, configuration/asset mismatch,
numerical corruption, non-finite outputs, exact counts, and history/environment
guards. Full checkpoint checking additionally requires the inference dependencies
and sufficient CUDA memory.
