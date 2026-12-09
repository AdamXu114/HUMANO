# Data Format and Splits

Download instructions are in [Dataset Download](../../data/README.md). Keep metadata, Parquet files, videos and scene bindings from the same dataset revision.

## Splits and layout

| Split | Path under the checkout | Episodes per task |
| --- | --- | ---: |
| Demonstrations | `data/train/<suite>/<task>/` | 50 |
| ID evaluation | `data/eval/id/<suite>/<task>/` | 25 |
| OOD evaluation | `data/eval/ood/<dimension>/<suite>/<task>/` | 25 per condition |

The release contains 100 task entries across eight suites: 5,000 demonstrations and 20,000 evaluation episodes (2,500 ID and 17,500 OOD). OOD dimensions are `background`, `camera`, `distractor`, `language`, `lighting`, `robot_initial`, and `sensor_noise`.

Demonstrations use LeRobot v2.1 at 50 FPS. Each evaluation episode contains one frozen initialization frame; subsequent observations come from the running simulation. Keep formal ID/OOD episodes reserved for testing.

| File or directory within a task | Contents |
| --- | --- |
| `meta/info.json` | Format version, FPS, feature shapes and file paths |
| `meta/modality.json` | Modality slices and field mapping |
| `meta/tasks.jsonl` | Task-index to instruction mapping |
| `meta/episodes.jsonl` | Episode metadata and evaluation configuration |
| `data/` | Parquet records |
| `videos/` | Camera videos |

## Scenes and evaluation bindings

The eight suites use iTHOR kitchens, living rooms and bedrooms. The FloorPlan split assigns 60 physical FloorPlans to the training pool and 30 to the evaluation pool. Individual tasks use a subset of rooms. ID episodes can use rooms from the training pool with different placements.

Each evaluation episode supplies its scene configuration and placement. Retain `data/cache/bindings/eval/<suite>/<task>/` when extracting task archives; the simulator restores these bindings on reset. Seeds do not resample the saved initial states. Task names can recur across suites, so retain the suite directory.

## Task instructions

Each task directory has its own `meta/tasks.jsonl` mapping from `task_index` to instruction text. Resolve indices within the same task directory and split.

### Demonstration instructions

LeRobot resolves each Parquet row's `task_index` through `meta/tasks.jsonl` and returns the text as `sample["task"]`. For Goal and Object tasks it identifies the selected target. For Conditional tasks it preserves the full conditional rule. For Long-Horizon tasks it preserves the required action order.

### Evaluation instructions

Set `HUMANO_EVAL_INSTRUCTION_SOURCE=data` when launching evaluation. For ID and non-language OOD episodes, the evaluator reads the episode instruction from `tasks[0]` in `meta/episodes.jsonl`. For Language OOD it reads the saved paraphrase from `environment_config.dr_state_dict.language`. A generic task description or a fixed training prompt loses this episode-specific information.

When reading evaluation metadata yourself, parse the JSON string in `environment_config` before accessing its nested fields. For Language OOD, `environment_config.ood.params.source_instruction` records the original wording when present.

## Dataset-to-policy mapping

| Dataset field | Online interface | Adapter responsibility |
| --- | --- | --- |
| `observation.images.ego_view` | `image.ego_view`, HWC RGB | Match training channel order, resize/crop, and normalization |
| `observation.state` | Seven joint groups in `state` | Concatenate in the [observation interface](../benchmark/evaluation.md#observation-and-action-interface) order, 43 dimensions |
| `observation.projected_gravity` | `state.projected_gravity` | Append if used in training, giving 46 dimensions |
| LeRobot `task` | `instruction` | Use the matching tokenizer/text preprocessing |
| `action.motion_token` | Output `[:, 0:64]` | Unnormalize the 64-dimensional continuous SONIC latent |
| `teleop.left_hand_joints` | Output `[:, 64:71]` | Absolute left-hand targets in rad and action joint order |
| `teleop.right_hand_joints` | Output `[:, 71:78]` | Absolute right-hand targets in rad and action joint order |

For the default 7-DoF hands, split `observation.state` as follows:

| Stored slice | Online field |
| --- | --- |
| `[0:6]` | `state.left_leg` |
| `[6:12]` | `state.right_leg` |
| `[12:15]` | `state.waist` |
| `[15:22]` | `state.left_arm` |
| `[22:29]` | `state.left_hand` |
| `[29:36]` | `state.right_arm` |
| `[36:43]` | `state.right_hand` |

For a 46-dimensional input, `[43:46]` comes from the separate `observation.projected_gravity` field.

## Stored fields

Each demonstration Parquet has 25 columns. The additional video feature `observation.images.ego_view` is stored as MP4 and declared in `meta/info.json`. Use a reader compatible with the declared LeRobot version. Recorded FPS, action prediction horizon and physics control rate are distinct.

| Parquet column | Stored dtype | Elements per row |
|---|---|---:|
| `observation.state` | float64 | 43 |
| `action.wbc` | float64 | 43 |
| `observation.root_orientation` | float64 | 4 |
| `observation.projected_gravity` | float64 | 3 |
| `observation.cpp_rotation_offset` | float64 | 4 |
| `observation.init_base_quat` | float64 | 4 |
| `action.motion_token` | float64 | 64 |
| `teleop.left_hand_joints` | float32 | 7 |
| `teleop.right_hand_joints` | float32 | 7 |
| `sim.time` | float64 | 1 |
| `sim.nq` | int64 | 1 |
| `sim.nv` | int64 | 1 |
| `sim.nu` | int64 | 1 |
| `sim.qpos` | float64 | 4096 |
| `sim.qvel` | float64 | 4096 |
| `sim.qacc` | float64 | 4096 |
| `sim.ctrl` | float64 | 4096 |
| `sim.robot_qpos` | float64 | 50 |
| `sim.robot_qvel` | float64 | 49 |
| `timestamp` | float32 | 1 |
| `frame_index` | int64 | 1 |
| `episode_index` | int64 | 1 |
| `index` | int64 | 1 |
| `task_index` | int64 | 1 |
| `hand_type` | string | 1 |

For the padded simulation arrays, read the first `sim.nq` values of `sim.qpos`, the first `sim.nv` values of `sim.qvel` and `sim.qacc`, and the first `sim.nu` values of `sim.ctrl`. `action.wbc` stores low-level commands. When present in episode metadata, `trajectory_physics_path` locates the 200 Hz physics trajectory used for terminal-success replay.
