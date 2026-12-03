# Cerebellum dual-head inference

This inference-only port supports Qwen3.5 dual-head checkpoints such as TR-063
2B at step 55,000. It uses the standard Wall-X wrapper and WebSocket policy.

## Supported contract

- Task B, 26D actions, 39D controller context and dual S/M tokens.
- Block attention, rotary positions and per-field time conditioning.
- Checkpoint-owned per-offset statistics, zero-centered smoothing, body-frame
  relative arm poses, and the saved tokenizer/image processor.
- Synchronous 10-step flow sampling with 0–4 explicit history rows.
- Strict learned-weight matching. An omitted tied LM head is accepted only when
  the runtime parameters really are shared. The active action/proprioception
  normalizer tensors must match those saved in the weights.

S predicts follow state. The code's R field is configured as `r_repr=master`
for this checkpoint: it predicts commands, not residuals. Arm commands come from
M; velocity3, height1 and head2 come from S. No RVQ neural tokenizer is needed for
this flow-only path.

At H=32 there are **31 valid future commands**. The raw tensor is `[1,32,26]`;
its last row holds the previous command. Use `valid_rows` and do not execute the
padding row. Only valid rows enter serialization. Existing serializer conventions
apply: desktop/turtle prepend the current-state anchor (32 rows before trimming);
EX001 omits that anchor (31 rows before trimming). The server CLI defaults to `robot_action_end_ratio=1.0` (the full window).
Direct `InferConfig` construction defaults to 0.8, which trims the desktop
result to 25 rows, including the anchor when the start ratio is zero. To select
this explicitly on the server, pass `--model-config.robot-action-end-ratio 0.8`. Serialized responses expose `model_valid_rows=31`, which describes the
model's command count before trimming; use the returned array lengths for the
serialized trajectory length.

## Portable checkpoint assets

Keep weights, `config.yml`, normalizers, tokenizer/processor files,
`serving_assets/` and `PARITY_MANIFEST.json` together. Asset paths are relocated
to the checkpoint's own `serving_assets` directory and declared statistics hashes
are checked. Use the embedded effective dataset configuration; do not substitute
a different run's YAML or statistics.

The loader reads saved `x2robot_v2` inference settings without installing the
internal training dataset backend. This does not add Cerebellum training support.

## Validate offline

From the repository root in the Qwen3.5 environment:

```bash
export ENABLE_FAST_PREPROCESS=false
export WALLX_VISION_ATTN_IMPLEMENTATION=sdpa
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python scripts/validate_cerebellum_checkpoint.py \
  --checkpoint-path /path/to/tr063_2b_55k/0_55000 \
  --device cuda:0 \
  --output /tmp/cerebellum-validation.json
```

No robot connection is opened. Synthetic observations test loading and execution,
not task success. The script checks 0/4-row history inference, full-window
desktop serialization, optional 80% trimming and a MsgPack wire round trip.
It also checks free GPU
memory and caps its own allocation.

## Start serving

For deployments with a reviewed engine config and golden, prefer the unified
path through the same shell launcher:

```bash
bash scripts/run_serving.sh \
  --engine-config /path/to/engine.json \
  --cuda-id 0 --host 0.0.0.0 --port 43810 \
  --report /tmp/wallx-startup-check.json
```

This includes mandatory numerical selfcheck and the config's acceleration
mode. See [the engine guide](cerebellum_engine.md). The checkpoint-based
baseline launcher below remains supported:

```bash
export ENABLE_FAST_PREPROCESS=false
export WALLX_VISION_ATTN_IMPLEMENTATION=sdpa
bash scripts/run_serving.sh \
  --checkpoint-path /path/to/tr063_2b_55k/0_55000 \
  --port 43801 --cuda-id 0 --robot-type desktop --action-horizon 32 \
  --serialize-actions -- \
  --model-config.norm-key ex_normal \
  --model-config.end-effector-type gripper-G
```

Choose an available port and the actual robot embodiment/end effector. The example
is for an EX desktop embodiment. This baseline reruns the full model each flow
step; it is not a low-latency native runtime.

## History and calibration

Normal requests contain `views`, `state` and `instruction`. An optional
`cerebellum` mapping accepts:

| Field | Meaning |
| --- | --- |
| `hist_follow` | `[L,26]` measured states, oldest first |
| `hist_cmd` | Matching commands actually sent to the controller |
| `ctrl_id` | 0 unknown, 1 Cartesian (default), 2 RL teleoperation |
| `init_noise` | Finite `[1,32,26]` noise for reproducible evaluation |
| `control_context` | Controller parameters, subject to the override setting |

Provide both histories together. They use physical, unnormalized model
coordinates: left position3 + rotation6D + gripper1, right arm10, then velocity3
+ height1 + head2. Arm poses are absolute in the same neutral frame as the current
state. These are not wire-format Euler poses or relative model predictions.
The builder rebases to the current follow pose and normalizes with saved
statistics. Command-history tail values are unused. Requests without history
use L=0; the server does not infer executed history from its previous predictions.

Startup calibration uses SERVE_CONTROL_CONTEXT_FILE and
SERVE_FOLLOW_GRIPPER_ZERO_LEFT / SERVE_FOLLOW_GRIPPER_ZERO_RIGHT. Request
overrides require SERVE_CONTROL_CONTEXT_CLIENT=1 or
SERVE_FOLLOW_GRIPPER_ZERO_CLIENT=1, respectively. Controller codes are seven
normalized values (or null) per arm; only calibrated kept parameters may be set.

Controller context and follow-gripper zero calibration use the portable
`control_context.py` and `gripper_zero.py` contracts. Select calibration for the
actual robot. When enabled, history follow grippers must use the same uncorrected
physical units as incoming state; the policy corrects each once. Command
grippers are not shifted.

## Exclusions

AR actions, language-generation modes, RTC/prefix commitment, prefix-KV reuse,
server-inferred executed history, 62D unified state and Cerebellum training are
not included. CUDA Graph acceleration is available through the unified engine
entry point described below, not the checkpoint-based baseline launcher.
Unsupported policy modes fail explicitly.
Non-Cerebellum inference retains its original dispatch.

## LeRobot open-loop evaluation with the repository metric

Use scripts/draw_openloop_plot.py against a raw-action WebSocket server.
Its Mean L1 remains the elementwise absolute error averaged over all evaluated
frames and active action dimensions. Position is in meters, rotation uses row-6D
components, and grippers retain their native units; this mixed-coordinate score
is neither a position error in centimeters nor a percentage.

For a dual-arm 20D LeRobot export, use a client evaluation YAML containing the
ordered pos3/row6d6/gripper1 layout for each arm, followed by action_padding: 6
in dof_config. Set data.relative_action_frame: body for Cerebellum's decoded
master-command output. The client config describes dataset coordinates; it must
not replace the checkpoint's saved training/processor configuration on the server.

The optional openloop.cerebellum mapping accepts history_length (0, 2, or 4),
action_time_offset, ctrl_id, noise_seed, and control_context. The offset declares
the export convention: action[j] is the command at time j+offset. With offset=1,
history at t-L through t-1 uses action[t-L-1:t-1], while the first predicted
command is compared with action[t]. Verify this convention against the source
export rather than selecting an offset to minimize error. Histories are omitted
when insufficient recorded past context exists.

Set camera key mappings to the server's wire names (for desktop: camera_front,
camera_left, camera_right). Supply robot-specific gripper zero calibration on the
server and optional encoded controller context through the documented serving
contract. Follow history and current state must both be uncorrected on the wire.

Use --stride 31 for a 32-row dual-head model with 31 valid command rows. The
evaluator honors valid_rows from raw responses, omits padded dimensions, and
preserves its original complete-window stopping rule. Each episode produces
epN_summary.json (mean_l1 and evaluated_frames), epN.jpg (the original plot), and
epN_aligned.npz (the exact scored arrays). Do not compare scores across action
layouts, coordinate conventions, observation protocols, or frame selections
without aligning those settings first.

## Desktop client and recorded-control replay

The client adapter is `wall_x.serving.cerebellum_client.CerebellumDesktopClient`.
It speaks the existing metadata-first, MsgPack-over-WebSocket policy protocol
used by `scripts/run_serving.sh`. It is separate from the Robodojo evaluation
envelope protocol. This adapter currently supports the desktop Cartesian
`follow1_pos` / `follow2_pos` contract, not joint control or mobile EX001.

The server still calls `RobotStateActionData.save_action_data` and the existing
`get_serialized_actions` implementation. No action restoration or trajectory
interpolation is implemented in the client. Cerebellum serialized responses
add `cerebellum_protocol` version 1 with representation, returned row count,
state-anchor count, robot type, and model-valid-row count. Existing action
fields are unchanged. At H=32 with full-window desktop serialization there
are 32 returned rows: one current-state anchor and 31 future commands.
`trajectory.command_at(0)` returns the first future command, skipping the
explicit anchor; it never silently treats the anchor as a prediction.
Trimmed output can contain fewer rows and may omit the anchor.

### Observation and history contract

- Views: RGB uint8 arrays named camera_front, camera_left, camera_right.
- Current state and acknowledged command: absolute follow1_pos / follow2_pos,
  each pos3 in meters + Euler roll/pitch/yaw3 in radians + gripper1 in the
  controller's native calibrated action scale. Both use the same robot frame.
- Measured follow grippers enter the client uncorrected. The server applies its
  configured follow-zero correction once, to current and historical states.
  Command grippers are not shifted.
- Call record_control_tick for each synchronized control sample, pairing the
  measured follow state with the command accepted by the controller at that
  sample time. An acknowledgement means command acceptance, not proof that
  the physical arm reached its target. Store the final command after any
  controller-side clipping/interpolation, not the original model proposal.
- A prediction response never commits history. Unsent/cancelled rows and rejected
  commands must not be acknowledged. If execution feedback is unavailable,
  use cold-start inference instead of inventing history.
- Timestamps must be finite, strictly ordered, and share the observation clock.
  Configure sample_period_s for the incoming control samples. The cache uses
  only contiguous past samples, omits incomplete/stale context, and restarts
  after a timing gap. This cadence check does not change the checkpoint's
  internal time encoding or define a robot execution schedule.
- Connect before collecting feedback. Reset at task/episode boundaries or after
  changing calibration/robot identity. Disconnect and timeout discard the
  cache; reconnect starts cold. A response arriving after a session reset is
  rejected. Requests are serialized and ambiguous requests are not retried.
- Use one client per robot/session on one asyncio event-loop thread. Marshal
  controller feedback callbacks onto that loop; do not share the cache across
  robots or write it concurrently from controller threads.

Example for an observation-only integration:

```python
from wall_x.serving.cerebellum_client import CerebellumDesktopClient

client = CerebellumDesktopClient(
    "ws://127.0.0.1:43806", history_length=4, sample_period_s=0.05, ctrl_id=0
)
await client.connect()
try:
    # Invoke for actual acknowledged past control samples, when available:
    # client.record_control_tick(tick_time, measured_state, accepted_command,
    #                            acknowledged=True)
    trajectory = await client.infer(
        timestamp=observation_time,
        state=measured_state,
        views=rgb_views,
        instruction="Put the spoon into the bowl",
    )
    log_for_inspection(trajectory.response)  # No robot dispatch in this example.
finally:
    await client.close()
```

### Replay without a robot

`scripts/replay_cerebellum_client.py` reuses the repository LeRobot reader and
state adapter. It advances the history cache one recorded controller tick at a
time and requests serialized predictions over a real WebSocket. It never
imports or opens a robot-controller transport. The recording adapter explicitly
requires the verified export convention action[t] = source master[t+1], so
history command at tick t comes from action[t-1]. Recorded commands remain the
history source; generated commands are written to artifacts only. This is
recorded-observation replay, not a simulated or physical closed-loop rollout.

Start the ordinary server with `--serialize-actions`, the checkpoint's own
assets, and the correct normalization/calibration. Then run:

```bash
python scripts/replay_cerebellum_client.py \
  --uri ws://127.0.0.1:43806 \
  --dataset-root /path/to/lerobot_dataset \
  --client-config /path/to/openloop_config.yml \
  --output /path/to/new_replay_results \
  --episodes all
```

Use the client YAML described above with history_length=4 and
action_time_offset=1. The output directory must be new. Outputs include each
returned trajectory and history snapshot, requests.jsonl with exact source
indices and timing, and summary.json. A real reconnect is exercised after the
first episode. Optional same-run raw-output audit files enable independent
SE(3) verification of every serialized position, rotation and gripper, including
the current-state anchor; the normal production client does not require them.
This validation does not establish real-time execution latency or task success.

## Unified deployment entry point

See [Unified configuration and numerical self-check](cerebellum_engine.md) for the shared inference/checking configuration and mandatory pre-serving golden regression.

## Acceleration and SDK distribution

See [the acceleration and deployment guide](inference_acceleration.md) for
request-local preparation, bounded CUDA Graph buckets, the standalone
WallXDualHeadPolicy SDK, and immutable-golden model bundle export.
