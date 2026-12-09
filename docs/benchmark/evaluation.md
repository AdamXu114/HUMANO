# Policy Integration and Evaluation

Complete [installation](../install.md), download the [assets](../data/resources.md) and [dataset](../../data/README.md), and prepare a compatible checkpoint. Run evaluation commands from the HUMANO repository root. The launcher requires tmux; the direct evaluator used for full-dataset runs does not.

[Protocols](#evaluation-protocols) · [Prepare a policy](#prepare-a-policy) · [Choose suite and condition](#choose-suite-and-condition) · [Single task](#single-task-evaluation) · [Suite](#run-a-complete-suite) · [Full dataset](#evaluate-the-full-dataset) · [Policy interface](#observation-and-action-interface) · [Scores](#success-rate) · [Troubleshooting](#troubleshooting)

## Evaluation protocols

| Protocol | Checkpoints | Evaluation |
| --- | --- | --- |
| **Per-Suite Protocol (default)** | A separate checkpoint trained independently on each suite's ID demonstrations, without prior training on other HUMANO suites | Test each checkpoint on its own suite's ID and seven OOD sets |
| **Joint Protocol** | One checkpoint trained on demonstrations from all eight suites | Test the same checkpoint on all suites and conditions |

The [published results](../../README.md#leaderboard) use the Per-Suite Protocol. Reference results for the Joint Protocol are forthcoming. Keep the checkpoint fixed across ID and OOD within each suite.

## Prepare a policy

### Built-in policies

ACT, Diffusion, Flow Matching, Pi0.5, GR00T N1.7, and Psi0 use the bundled inference runtimes in `baselines/` and HUMANO's `.venv`. Provide a compatible checkpoint with its processor, normalization statistics, and model configuration. The examples below use GR00T; supported policy names are `act`, `diffusion`, `flow_matching`, `pi05`, `gr00t_n17`, and `psi0`.

The launcher starts both policy inference and simulation. Set the checkpoint once:

```bash
export RUN_DIR=/path/to/gr00t-checkpoint
export POLICY=gr00t_n17
```

If a model needs different dependencies, add `--server-python /path/to/model-env/bin/python` to the launcher. See the [deployment module list](../../baselines/examples/README.md#built-in-policies-humano-environment) for model-specific options.

### Your own policy

Copy the [adapter template](../../baselines/examples/policy_adapter.py) into your model repository as `my_adapter.py` and implement:

- `load_policy(checkpoint)`: return the loaded policy.
- `predict(observation)`: return an unnormalized action chunk using the [interface below](#observation-and-action-interface).
- `reset()`: clear history, queued actions, and other episode state.

Keep preprocessing, normalization, and model sampling in the adapter. Apply `inference_seed` when provided. Start the service in your **model environment**, replacing the example paths:

```bash
PYTHONPATH=/path/to/HUMANO/src:/path/to/my_model \
python -m humano.policy.server \
  --adapter my_adapter:load_policy --checkpoint /path/to/checkpoint \
  --host 127.0.0.1 --port 22085
```

The shared server needs Python 3.10+, NumPy, and your model dependencies; it does not require HUMANO's simulator packages. Keep this terminal running. From a second terminal, check `curl http://127.0.0.1:22085/health` before evaluation.

Use `127.0.0.1` on one machine. Across machines, bind the service to a reachable interface and use that address in the evaluator. One stateful service serves one evaluation session at a time. HUMANO calls `/reset` at startup and episode boundaries. The evaluator connects to this running service without a checkpoint path.

## Choose suite and condition

```bash
SUITE=basic
CONDITION=id
export HUMANO_EVAL_INSTRUCTION_SOURCE=data
```

`SUITE` selects `configs/suites/<suite>.json`: `basic`, `advanced`, `spatial`, `object`, `movement`, `goal`, `long`, or `condition`. `CONDITION` selects the evaluation data root:

| Evaluation set | CONDITION | Data root |
| --- | --- | --- |
| HUMANO ID | `id` | `data/eval/id` |
| HUMANO-Plus | `ood/<dimension>` | `data/eval/ood/<dimension>` |

OOD dimensions are `background`, `camera`, `distractor`, `language`, `lighting`, `robot_initial`, and `sensor_noise`. For example, set `SUITE=spatial` and `CONDITION=ood/lighting` to evaluate Spatial under Lighting OOD. Use the same checkpoint and execution settings across conditions, with separate output directories.

Each task has **25 episodes per condition**. Basic ID has 10 tasks and 250 episodes; Spatial and Long have 20 tasks each and 500 episodes per condition. All eight suites contain 100 task entries: **2,500 ID episodes + 17,500 OOD episodes = 20,000 evaluation episodes**. Demonstration data under `data/train/` is not an evaluation set. Spatial and Movement may reuse environment IDs; keep the suite-specific dataset paths and manifests.

Evaluation episodes contain frozen initial states and scene configurations. After initialization, observations come from the running policy-driven simulation. Keep `data/cache/bindings/eval/<suite>/<task>/` with the downloaded data; seeds do not resample these states. Use a fresh output directory for each checkpoint and repeat.

## Single-task evaluation

For a built-in policy, run one Basic `GroundBoxPick` episode to check the integration:

```bash
HUMANO_EVAL_INSTRUCTION_SOURCE=data .venv/bin/python scripts/run/launch_evaluation.py \
  --policy "$POLICY" --run-dir "$RUN_DIR" \
  --env-id humano/G1WholebodyGroundBoxPickTeleop-v0 \
  --data-dir data/eval/id/basic/G1WholebodyGroundBoxPickTeleop \
  --num-episodes 1 --eval-dir runs/evals/builtin/ground-box-pick/id
```

For your own running service, replace `--policy "$POLICY" --run-dir "$RUN_DIR"` with `--external-server --policy remote --host 127.0.0.1 --port 22085`. Change `--env-id` and `--data-dir` together for another task; use `data/eval/ood/<dimension>/<suite>/<task>` for OOD.

Use `--num-episodes 25` for the full task result. A one-episode run checks connectivity and execution, not benchmark performance. Inspect `eval_metrics.jsonl` and logs for steps, success, termination reason, and initialization errors. The suite/task path selects the task's standard time budget automatically. A timeout can be a valid failed episode. For your own running policy service, this direct command runs one episode without tmux:

```bash
source .venv/bin/activate
HUMANO_EVAL_INSTRUCTION_SOURCE=data python -m humano.cli.eval_task \
  humano/G1WholebodyGroundBoxPickTeleop-v0 remote \
  --host 127.0.0.1 --port 22085 \
  --data-format lerobot --sim-mode mujoco_isaac \
  --data-dir data/eval/id/basic/G1WholebodyGroundBoxPickTeleop \
  --eval-dir runs/evals/my_policy/ground_box_pick \
  --num-episodes 1 --episode-start 0 --num-workers 1 \
  --headless --no-save-video
```

Before a full run, check that consecutive episodes reset policy history and queued actions correctly.

## Run a complete suite

With `SUITE=basic` and `CONDITION=id`, these commands evaluate **Basic ID: 10 tasks × 25 episodes**.

**Built-in policy:**

```bash
export HUMANO_EVAL_ROOT="$PWD/data/eval/$CONDITION"
bash scripts/run/evaluate_suite.sh "$SUITE" \
  --num-episodes 25 --eval-dir "runs/evals/builtin/$CONDITION/$SUITE"
```

**Your own policy**, with its service still running in the first terminal:

```bash
HUMANO_EVAL_INSTRUCTION_SOURCE=data .venv/bin/python scripts/run/launch_evaluation.py \
  --external-server --policy remote --host 127.0.0.1 --port 22085 \
  --suite-config "configs/suites/$SUITE.json" --data-root "data/eval/$CONDITION" \
  --num-episodes 25 --eval-dir "runs/evals/my-policy/$CONDITION/$SUITE"
```

Change `SUITE` and `CONDITION` as described above, then rerun the relevant command. For the Per-Suite Protocol, switching suites also requires the matching checkpoint: update `RUN_DIR` for a built-in policy, or restart your custom policy service with that checkpoint. `--data-root` ends at the condition, not the suite. Append `--dry-run` to inspect launch commands without starting evaluation.

### HUMANO-Plus

For one OOD set, use a condition such as `CONDITION=ood/lighting`. Evaluate all seven OOD conditions with the same checkpoint for HUMANO-Plus. Each Basic OOD condition has 250 episodes; all seven have 1,750.

The default launcher opens a tmux session. Detaching does not wait for evaluation to finish, and a later launch can replace the existing session. Finish one run before starting another; use the foreground loop below for automatic whole-dataset evaluation.

## Evaluate the full dataset

The loop below evaluates **one checkpoint across all suites**, suitable for the Joint Protocol. To reproduce Per-Suite Protocol results, use the suite commands above with each suite's own checkpoint; rerun each suite for ID and all seven OOD conditions.

For the full-dataset loop, keep one policy service running. For your own policy, use the service started above and `POLICY=remote` in the evaluator terminal. For a built-in policy, start its deployment module in a separate terminal; for example, GR00T:

```bash
PYTHONPATH="$PWD:$PWD/src" .venv/bin/python -m baselines.gr00t_n17.deploy.gr00t_serve \
  --run-dir /path/to/gr00t-checkpoint --policy gr00t_n17 \
  --host 127.0.0.1 --port 22085 --device cuda:0
```

For that GR00T service, use `POLICY=gr00t_n17` below. Do not run another evaluator against the same stateful service. In the HUMANO terminal, run:

```bash
POLICY=remote  # Set gr00t_n17 for the GR00T service above
OUTPUT_ROOT=runs/evals/my-policy/full
CONDITIONS=(id ood/background ood/camera ood/distractor ood/language ood/lighting ood/robot_initial ood/sensor_noise)
export HUMANO_EVAL_INSTRUCTION_SOURCE=data
export HUMANO_SONIC_MODE=native
export HUMANO_SONIC_PROVIDER=cpu

for CONDITION in "${CONDITIONS[@]}"; do
  for SUITE in basic advanced spatial object movement goal long condition; do
    .venv/bin/python -m humano.cli.eval_suite \
      --policy "$POLICY" --host 127.0.0.1 --port 22085 \
      --suite-config "configs/suites/$SUITE.json" --data-root "data/eval/$CONDITION" \
      --num-episodes 25 --episode-start 0 --num-workers 1 \
      --sim-mode mujoco_isaac --wbc-controller sonic --hand-type dex3 \
      --success-criteria 0.9 --headless \
      --eval-dir "$OUTPUT_ROOT/$CONDITION/$SUITE" || exit 1
  done
done
```

This evaluates **64 suite/condition combinations and 20,000 episodes**, waiting for each suite to finish before starting the next. To run only the complete ID benchmark, set `CONDITIONS=(id)` for eight suites and 2,500 episodes. To run only HUMANO-Plus, omit `id`. The direct evaluator connects to the existing service and returns a nonzero status for failed task runs; the loop stops on that error. A completed task with zero successful episodes is a valid result, not a process failure.

Each condition/suite directory contains `summary.json`, `summary.csv`, `evaluation_health.json`, and per-task results. Check completeness before aggregating; this loop does not produce a combined benchmark score. Follow [Success rate](#success-rate) below, keeping ID and each OOD condition separate.

## Success rate

An episode succeeds when it satisfies the task's success condition without a recorded fall or execution-ending collision. Reaching the time limit before success counts as failure.

### Task, suite and benchmark scores

| Scope | Score (%) |
| --- | --- |
| Task | `100 × successful episodes / evaluated episodes`; normally 25 episodes |
| Suite | Equal-weight mean of its task scores |
| HUMANO ID | Equal-weight mean of the eight suite scores |
| OOD condition | Equal-weight mean of the eight suite scores under that condition |
| HUMANO-Plus | Equal-weight mean of the seven OOD condition scores |

Under the Per-Suite Protocol, each suite score comes from that suite's checkpoint. Under the Joint Protocol, all scores come from one checkpoint. Aggregate unrounded values, then round for display.

Single-task runs write `eval_metrics.jsonl` and `eval_stats.txt`. Suite runs add `summary.json`, per-task `summary.csv`, and `evaluation_health.json`. Check completeness before aggregation. A completed unsuccessful episode is a policy failure; a service or initialization error is an incomplete evaluation.

`success_rate` in the JSON/CSV outputs is a fraction; multiply by 100 for percentages. The top-level `summary.json` pools returned episodes and equals a suite macro average only when task episode counts are equal. The headline weights all eight suites equally, so pooling all 100 tasks would give Spatial and Long twice the intended weight.

### Time budgets

`configs/suites/<suite>.json` defines each task's budget as `max_steps_200hz`. The evaluator converts it to environment steps; timing begins when the policy takes control. ID and OOD use the same budget for each suite/task. Single-task runs infer the suite from the dataset path. `--max-episode-steps` overrides the budget in environment steps.

## Observation and action interface

The default interface supports G1 with 7-DoF hands and SONIC token actions. Other hands or action spaces require an adapter beyond changing array dimensions.

`predict` receives a dictionary:

| Field | Shape / type | Meaning |
| --- | --- | --- |
| `image.ego_view` | `(360, 640, 3)` RGB | Egocentric HWC image; handle uint8 or normalized floating-point inputs without dividing by 255 twice |
| `state.left_leg` / `right_leg` | `(6,)` each | Measured joint angles, rad |
| `state.waist` | `(3,)` | Measured joint angles, rad |
| `state.left_arm` / `right_arm` | `(7,)` each | Measured joint angles, rad |
| `state.left_hand` / `right_hand` | `(7,)` each | Measured joint angles, rad; ordering below |
| `state.projected_gravity` | `(3,)` | World downward unit vector in the robot body frame, dimensionless |
| `instruction` | `str` | Task instruction |
| `inference_seed` | Optional integer | Inference seed for the model to apply |

Concatenate joint state in this order: left leg, right leg, waist, left arm, left hand, right arm, right hand (**43 dimensions**). Within each group, use the corresponding left/right prefix:

- Legs: hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll.
- Waist: waist_yaw, waist_roll, waist_pitch.
- Arms: shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, wrist_roll, wrist_pitch, wrist_yaw.
- **Hand state**: index_0, index_1, middle_0, middle_1, thumb_0, thumb_1, thumb_2.

The shared server and current LeRobot integration require a finite NumPy `float32` array of shape **`(40, 78)`**. GR00T uses the horizon configured for its checkpoint.

| Slice | Meaning |
| --- | --- |
| `[:, :64]` | Continuous SONIC motion latent; neither discrete token IDs nor joint angles |
| `[:, 64:71]` | Absolute left-hand joint targets, rad |
| `[:, 71:78]` | Absolute right-hand joint targets, rad |

**Hand actions** use thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1. This differs from hand-state order. Return unnormalized predictions in this order, including both hands; do not fill missing predictions with zeros.

HUMANO queues actions, decodes SONIC tokens, and executes robot commands. The 40-row prediction horizon is not necessarily the number of rows executed per request. Keep execution length, token rate, and control timestep fixed when comparing models.

Match the checkpoint's image preprocessing and normalization in the adapter, apply `inference_seed` for stochastic models, and clear all episode history in `reset()`. The default interface omits world root orientation and end-effector state; models requiring these inputs or different action spaces need an explicit integration.

See [Data Format and Splits](../data/format.md#dataset-to-policy-mapping) for stored fields and their mapping to this interface.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Cannot import the server or adapter | Model terminal's `PYTHONPATH` includes HUMANO/src and the adapter directory |
| `/health` works but inference fails | Input preprocessing, checkpoint statistics, finite `(40, 78)` outputs |
| Incorrect image colors or scale | RGB/BGR, HWC/CHW, uint8/float, duplicate division by 255 |
| Incorrect hand motion | State/action hand orders differ; actions must be unnormalized absolute rad targets |
| Problems after reset or task changes | History and action queues are cleared; clients do not share a stateful instance concurrently |
| HTTP 409 for stale requests | Old-session requests or concurrent clients; keep session validation enabled |
| Missing scenes or caches | Install the scene resources and extract the task ZIP with its frozen placement bindings |

## Advanced runtime options

SONIC uses the native CPU backend by default. Select GPU decoding with launcher option `--sonic-provider gpu` or `HUMANO_SONIC_PROVIDER=gpu` for direct evaluator commands; see [optional installation](../install.md#gpu-sonic-decoding). Policy inference and rendering use separate device settings. `--fast` skips unnecessary Isaac rendering steps and is off by default. Keep runtime settings fixed across comparisons.

### Parallel evaluation

`--gpu-ids` is an **ordered process-to-GPU mapping**, not a list of distinct GPUs. Each entry creates one evaluation process group (a policy service and simulator); the value assigns that group to a physical GPU. Repeated IDs run multiple independent groups on the same card. The process-group count is the number of entries, not the number of distinct GPU IDs.

| `GPU_IDS` / `--gpu-ids` | Evaluation process groups | Physical GPUs | Assignment |
| --- | --- | --- | --- |
| `0,1` | 2 | 2 | One group on each GPU |
| `0,0` | 2 | 1 | Both groups on GPU 0 |
| `0,0,1,1` | 4 | 2 | Two groups on each GPU |
| `0,0,0,0` | 4 | 1 | Four groups on GPU 0 |
| `0,1,2,3` | 4 | 4 | One group on each GPU |
| `0,1,2,3,4,5,6,7` | 8 | 8 | One group on each GPU |

Each group runs its own policy and simulator, with policy inference, Isaac rendering and Kit assigned to the same GPU. Sharing a card increases memory usage because each group loads its own model and simulation instance.

The launcher splits episode indices within **every task** in the selected suite. With 25 episodes and two groups, one group runs episodes 0–12 and the other runs 13–24 for each task. It does not assign different tasks or suites to different GPUs. `--num-episodes 25` means 25 episodes per task across all groups, not 25 per group.

The list length sets the parallel job count when `--parallel-jobs` is omitted. If both options are given, `--parallel-jobs` must match the list length. With at least two groups, the managed launcher waits for completion and stops its services before the next suite starts. Use `--gpu-id` for a single-group tmux launch, which has a different lifecycle.

The launcher supports independent local policy services with `--parallel-jobs N`. For example, split 25 episodes across two GPUs:

```bash
MUJOCO_GL=egl HUMANO_EVAL_INSTRUCTION_SOURCE=data .venv/bin/python scripts/run/launch_evaluation.py \
  --policy act --run-dir /path/to/checkpoint \
  --env-id humano/G1WholebodyGroundBoxPickTeleop-v0 \
  --data-dir data/eval/id/basic/G1WholebodyGroundBoxPickTeleop \
  --eval-dir runs/evals/act_parallel --num-episodes 25 --episode-start 0 \
  --parallel-jobs 2 --gpu-ids 0,1 --no-save-video
```

- `--num-episodes` is the total per task, not per worker. Workers use non-overlapping episode ranges and separate services/ports. Shared `--external-server` mode is unsupported; native SONIC is required.
- Use `--gpu-ids 0,0` to share a GPU, or `--gpu-id 1` for a single job. Each pinned policy process sees its assigned GPU as `cuda:0`. If Isaac's graphics indices differ from CUDA PCI order, set `HUMANO_ISAAC_GPU_MAP` (for example, `1,0`). External services select their own GPU.
- For a managed custom policy, use `--policy remote --server-module MODULE --run-dir PATH`; the module must accept the server arguments and implement health, action and reset endpoints.
- Add `--dry-run` to inspect commands. Parallel runs execute in the foreground. `parallel_manifest.json` records ranges, ports, status and outputs; merge results by task and original episode ID, checking missing/duplicate episodes. It does not compute an aggregate score.
