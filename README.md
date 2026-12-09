<h1 align="center">HUMANO：A Large-Scale Benchmark for Generalist Humanoid Loco-Manipulation
</h1>

<div align="center">

[Quick Start](#quick-start) · [Benchmark](#benchmark) · [Leaderboard](#leaderboard) · [Sim-to-Real](#sim-to-real) · [WeChat](#community)

</div>

<p align="center">
  <a href="https://arxiv.org/pdf/2611.41337">
    <img src="https://img.shields.io/badge/arXiv-2611.41337-b31b1b.svg" alt="arXiv: 2611.41337">
  </a>
  <a href="https://symbiosis-robotics.github.io/HUMANO/">
    <img src="https://img.shields.io/badge/Project-Page-2f80ed.svg" alt="Project Page">
  </a>
  <a href="docs/README.md">
    <img src="https://img.shields.io/badge/Documentation-Guide-brightgreen.svg" alt="Documentation">
  </a>
  <a href="https://www.modelscope.cn/datasets/SymbiosisRobotics/HUMANO">
    <img src="https://img.shields.io/badge/ModelScope-Data-ffcc4d.svg" alt="ModelScope Data">
  </a>
  <a href="https://huggingface.co/datasets/Symbiosis-Robotics/HUMANO">
    <img src="https://img.shields.io/badge/Hugging%20Face-Data-ffcc4d.svg" alt="Hugging Face Data">
  </a>
  </a>
  <a href="license.md">
    <img src="https://img.shields.io/badge/License-MIT-2f80ed.svg" alt="MIT License">
  </a>
</p>

<p align="center">
  <img src="assets/images/teaser.png" width="100%" alt="HUMANO teaser">
</p>

HUMANO evaluates generalist humanoid loco-manipulation on the Unitree G1. It provides demonstration data, policy adapters, and standardized evaluation on fixed initial states. HUMANO-Plus measures generalization under seven controlled distribution shifts.

## News

- **[2026-11-30]** Our [technical report](https://arxiv.org/pdf/2611.41337) is available. We release the HUMANO dataset ([Hugging Face](https://huggingface.co/datasets/Symbiosis-Robotics/HUMANO) · [ModelScope](https://www.modelscope.cn/datasets/SymbiosisRobotics/HUMANO)), policy integration, and evaluation code.

## Benchmark Updates

Track new results and revisions by submitting team, model, protocol, and evaluation split. See the [benchmark page](https://symbiosis-robotics.github.io/HUMANO/benchmark.html) for the interactive leaderboard.

| Date | Team / Institution | Update | Protocol | Split | Source |
| --- | --- | --- | --- | --- | --- |
| 2026-11-30 | Symbiosis Robotics Team | Initial six-baseline results | Per-Suite | ID + OOD | [Technical report, Tables 2–3](https://arxiv.org/pdf/2611.41337) |

New submissions and corrected results will be recorded here with their source. See [maintaining benchmark results](docs/benchmark/updates.md) for the required metadata.

## Roadmap

- [ ] StarVLA intergration.
- [ ] OOD Demonstrations.
- [ ] Per-Suite Protocol baseline checkpoints.
- [ ] Joint Protocol baseline results & checkpoints.

## Quick Start

### 1. Installation

Requires Linux x86_64, an NVIDIA GPU with an Isaac Sim-compatible driver, a CUDA toolkit, a C++ compiler, Git LFS, and uv.

```bash
git clone --recurse-submodules https://github.com/Symbiosis-Robotics/HUMANO.git
cd HUMANO
git lfs pull

# Create the Python environment and build cuRobo
uv sync --locked --python 3.10 --no-install-package nvidia-curobo
source .venv/bin/activate
bash scripts/setup/install_curobo.sh

# Configure local paths and rendering; edit .env for your machine
cp .env.sample .env

# Download SONIC models
python scripts/setup/download_model.py

# Check the evaluation entry point
humano-eval --help
```

See [Installation](docs/install.md) for environment details and optional configuration.

### 2. Download Assets and Dataset

Run in the installed HUMANO environment to download and extract from Hugging Face:

```bash
# Simulation assets: robots, scenes, objects, and materials → data/resources/
bash scripts/setup/download_data.sh

# Full dataset: all 100 tasks, including demonstrations and ID/OOD evaluation data → data/
bash scripts/download_dataset.sh
```

See [Asset Installation](docs/data/resources.md) and [Dataset Download](data/README.md) for details, ModelScope downloads, and suite/task selection.

### 3. Evaluate a Policy

Use two terminals: **Terminal 1 runs the policy server; Terminal 2 runs the evaluation.** Run the commands from the HUMANO repository root.

**Terminal 1 — Start a policy server**

Choose **one** of the following options and keep this terminal running.

**Built-in policy (GR00T example).** The integrated policies use HUMANO's default `.venv`; no separate baseline environment is needed. Provide a compatible checkpoint:

```bash
PYTHONPATH="$PWD:$PWD/src" .venv/bin/python -m baselines.gr00t_n17.deploy.gr00t_serve \
  --run-dir /path/to/gr00t-checkpoint --policy gr00t_n17 \
  --host 127.0.0.1 --port 22085 --device cuda:0
```

**Your own policy.** Implement `load_policy`, `predict`, and `reset` using the [adapter template](baselines/examples/policy_adapter.py). In your model's Python environment, start:

```bash
PYTHONPATH=/path/to/HUMANO/src:/path/to/my_model \
python -m humano.policy.server \
  --adapter my_adapter:load_policy --checkpoint /path/to/checkpoint \
  --host 127.0.0.1 --port 22085
```

**Terminal 2 — Evaluate the running policy**

After the server is ready, open a second terminal in the HUMANO repository. Set `POLICY=gr00t_n17` for the GR00T server above, or `POLICY=remote` for your own policy. This example evaluates **Basic ID: 10 tasks × 25 episodes**.

```bash
POLICY=gr00t_n17  # Use remote for your own policy
SUITE=basic
CONDITION=id
HUMANO_EVAL_INSTRUCTION_SOURCE=data .venv/bin/python scripts/run/launch_evaluation.py \
  --external-server --policy "$POLICY" --host 127.0.0.1 --port 22085 \
  --suite-config "configs/suites/$SUITE.json" --data-root "data/eval/$CONDITION" \
  --num-episodes 25 --eval-dir "runs/evals/$POLICY/$CONDITION/$SUITE"
```

Change `SUITE` to another suite (for example, `spatial`); use `CONDITION=id` or `ood/<dimension>` (for example, `ood/lighting`). See the [policy integration and evaluation guide](docs/benchmark/evaluation.md) for other built-in models, single-task evaluation, complete suites, and full-dataset runs.

## Benchmark

**100 tasks · 8 suites · 5,000 ID demonstrations · 7 OOD shifts**

### Task Suites

| Suite        | Tasks | Capability                                                    |
| ------------ | ----: | ------------------------------------------------------------- |
| Basic        |    10 | Fundamental whole-body skills.                                |
| Advanced     |    10 | Goal-directed loco-manipulation.                              |
| Spatial      |    20 | Generalization across target layouts and interaction heights. |
| Object       |    10 | Skill transfer across object categories and geometries.       |
| Movement     |    10 | Robustness to varying whole-body movement requirements.       |
| Goal         |    10 | Generalization across target goals and destinations.          |
| Long-Horizon |    20 | Sequential composition of locomotion and manipulation skills. |
| Conditional  |    10 | State-dependent action selection.                             |

<details>
<summary>View examples from 8 suites</summary>

<table>
<tr>
  <th align="center" width="50%">Basic</th>
  <th align="center" width="50%">Advanced</th>
</tr>
<tr>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/036f9e5f-7ec7-498a-90c4-c24fe07adec7" controls preload="none" width="100%"></video></td>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/6cdb3c02-10d1-4bf2-a4a6-c20b9536a8d3" controls preload="none" width="100%"></video></td>
</tr>
</table>

<table>
<tr>
  <th align="center" width="50%">Spatial</th>
  <th align="center" width="50%">Object</th>
</tr>
<tr>
  <td align="center" width="50%"><strong>High table</strong><br><video src="https://github.com/user-attachments/assets/5283e1b5-5f18-429e-8136-f4c1785714a3" controls preload="none" width="100%"></video><br><strong>Low table</strong><br><video src="https://github.com/user-attachments/assets/bb74400d-7e68-4819-bc0d-a07cc02f4fc4" controls preload="none" width="100%"></video></td>
  <td align="center" width="50%"><strong>Plate</strong><br><video src="https://github.com/user-attachments/assets/25cb3114-97f9-4e0f-9f28-2caeabf0763c" controls preload="none" width="100%"></video><br><strong>Tray</strong><br><video src="https://github.com/user-attachments/assets/d52f5959-ba54-48d2-9135-5829bf96b55e" controls preload="none" width="100%"></video></td>
</tr>
</table>

<table>
<tr>
  <th align="center" width="50%">Movement</th>
  <th align="center" width="50%">Long-Horizon</th>
</tr>
<tr>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/ba10acd1-b3e4-44a8-b9f3-fa277c081768" controls preload="none" width="100%"></video></td>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/17a68820-350b-43d2-90d1-af6056ccb1b3" controls preload="none" width="100%"></video></td>
</tr>
</table>

<table>
<tr>
  <th align="center" width="50%">Goal</th>
  <th align="center" width="50%">Conditional</th>
</tr>
<tr>
  <td align="center" width="50%"><strong>Cabinet</strong><br><video src="https://github.com/user-attachments/assets/c46de942-dd61-46ba-b85e-b31adb60f4a1" controls preload="none" width="100%"></video><br><strong>Shelf</strong><br><video src="https://github.com/user-attachments/assets/f8dfb1f8-3441-4640-bfb2-93448f2dd354" controls preload="none" width="100%"></video></td>
  <td align="center" width="50%"><strong>Closed drawer</strong><br><video src="https://github.com/user-attachments/assets/26246d19-0b68-44cf-b78a-398a78ee12e8" controls preload="none" width="100%"></video><br><strong>Open drawer</strong><br><video src="https://github.com/user-attachments/assets/d95af755-4aad-4e62-a15e-cb0c83dc5b51" controls preload="none" width="100%"></video></td>
</tr>
</table>

</details>

[Explore more examples on the project website](https://symbiosis-robotics.github.io/HUMANO/tasks.html).

### HUMANO-Plus

HUMANO-Plus evaluates robustness under seven controlled distribution shifts.

| OOD condition       | What changes                                                   |
| ------------------- | -------------------------------------------------------------- |
| Distractor          | Add task-irrelevant objects.                                   |
| Lighting            | Change workspace illumination.                                 |
| Background          | Replay the same task in a held-out room.                       |
| Camera              | Change the head-camera viewpoint.                              |
| Language            | Replace the canonical instruction with an equivalent phrasing. |
| Sensor Noise        | Blur RGB observations while retaining the simulator state.     |
| Robot Initial State | Change the robot's starting position and orientation.          |

<details>
<summary>View the 7 ID/OOD comparison examples</summary>

Examples use the same apple-to-basket task. **ID is on the left; OOD is on the right.**

**Distractor**

![Distractor comparison](assets/videos/readme-ood/distractor.gif)

**Lighting**

![Lighting comparison](assets/videos/readme-ood/lighting.gif)

**Background**

![Background comparison](assets/videos/readme-ood/background.gif)

**Camera**

![Camera comparison](assets/videos/readme-ood/camera.gif)

**Language**

- ID: “pick up the apple on the low table and place it in the basket”
- OOD: “The robot uses its right hand to pick up the apple from the low table and place it inside the basket.”

**Sensor Noise**

![Sensor noise comparison](assets/videos/readme-ood/sensor.gif)

**Robot Initial State**

![Robot initial state: ID left, OOD right; top view above, first-person view below](assets/videos/readme-ood/robot-initial.png)

</details>

[Explore more OOD comparisons on the project website](https://symbiosis-robotics.github.io/HUMANO/#humano-plus).

### Baselines

HUMANO integrates **GR00T N1.7, ACT, Diffusion Policy, Flow Matching, Pi0.5, and Psi0**. See the [evaluation guide](docs/benchmark/evaluation.md) to run an integrated model or connect your own policy.

### Evaluation Protocols

HUMANO defines 2 evaluation protocols to benchmark policies under different training scopes and adaptation strategies. All protocols evaluate policies on individual task suites using the same evaluation settings and metrics.

| Protocol         |  Training Data   | Policy Scope  |
| :--------------- | :--------------: | :-----------: |
| **Per-Suite** ⭐ | Individual Suite | One per Suite |
| **Joint**        |    All Suites    |  One for All  |

⭐ **Per-Suite** is the default evaluation protocol used in HUMANO. See the [evaluation protocol](docs/benchmark/evaluation.md) for details.

## Leaderboard

Compare results within the same protocol and split. [Open the interactive benchmark page](https://symbiosis-robotics.github.io/HUMANO/benchmark.html).

### Per-Suite Protocol

#### HUMANO (ID)

| Method           |    Basic | Advanced |  Spatial |   Object | Movement |     Goal |     Long | Conditional |     Avg. |
| ---------------- | -------: | -------: | -------: | -------: | -------: | -------: | -------: | ----------: | -------: |
| Diffusion Policy |      2.8 |      0.4 |      4.6 |     12.4 |     11.6 |      3.6 |      0.6 |         0.4 |      4.6 |
| Flow Matching    |      2.0 |      1.2 |      9.8 |     26.4 |     20.0 |      4.4 |      3.2 |         6.8 |      9.2 |
| ACT              |      4.0 |      2.4 |      9.8 |     32.0 |     29.6 |      3.6 |      1.2 |         7.2 |     11.2 |
| π0.5             |     20.4 | **37.6** |     27.0 | **41.6** | **38.4** |      8.8 |      3.8 |        13.6 |     23.9 |
| GR00T N1.7       | **21.6** |     34.0 | **35.8** | **41.6** |     36.4 | **19.2** | **14.6** |    **24.8** | **28.5** |
| Ψ0               |      8.8 |     17.6 |     12.6 |     31.6 | **38.4** |      4.8 |      1.0 |         6.4 |     15.2 |

#### HUMANO-Plus (OOD)

| Method           | Distractor | Lighting | Background |   Camera | Language |   Sensor | Robot Init. | Avg. |
| ---------------- | ---------: | -------: | ---------: | -------: | -------: | -------: | ----------: | -------------: |
| Diffusion Policy |        3.9 |      1.7 |        4.8 |      0.2 |      4.3 |      0.4 |         2.1 |            2.5 |
| Flow Matching    |        5.9 |      3.6 |        9.5 |      2.4 |      9.3 |      1.6 |         7.7 |            5.7 |
| ACT              |        5.5 |      2.5 |       10.0 |      0.8 |     11.3 |      0.6 |         7.6 |            5.4 |
| π0.5             |       21.1 |     20.1 |       22.0 | **14.3** |     23.0 |      8.1 |        15.7 |           17.8 |
| GR00T N1.7       |   **21.8** | **24.7** |   **28.5** |     11.0 | **26.9** | **10.3** |    **17.0** |       **20.0** |
| Ψ0               |       10.4 |     12.3 |       12.8 |      6.8 |     13.2 |      2.5 |         9.1 |            9.6 |

### Joint Protocol

#### HUMANO (ID)

No published results yet.

#### HUMANO-Plus (OOD)

No published results yet.

## Sim-to-Real

<details>
<summary>Apple Picking</summary>

<table>
<tr>
  <th align="center" width="50%">Simulation</th>
  <th align="center" width="50%">Real Robot</th>
</tr>
<tr>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/35c66e50-741c-4c4b-bcbe-e503329ebc6e" controls preload="none" width="100%"></video></td>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/e4cf9f8a-8422-4a8d-96df-efdfc81776c7" controls preload="none" width="100%"></video></td>
</tr>
</table>

</details>

<details>
<summary>Chair Pushing</summary>

<table>
<tr>
  <th align="center" width="50%">Simulation</th>
  <th align="center" width="50%">Real Robot</th>
</tr>
<tr>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/06216aa4-683e-4b79-9e3a-b8386ce12cf2" controls preload="none" width="100%"></video></td>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/aeacb13d-cb0d-446f-aab1-c823df0465f2" controls preload="none" width="100%"></video></td>
</tr>
</table>

</details>

<details>
<summary>Banana Placement</summary>

<table>
<tr>
  <th align="center" width="50%">Simulation</th>
  <th align="center" width="50%">Real Robot</th>
</tr>
<tr>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/93d04732-6589-4a5e-a70f-42ef9f8ea440" controls preload="none" width="100%"></video></td>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/58e43b21-6869-49cd-b477-8e778cac1aa5" controls preload="none" width="100%"></video></td>
</tr>
</table>

</details>

<details>
<summary>Basket Moving</summary>

<table>
<tr>
  <th align="center" width="50%">Simulation</th>
  <th align="center" width="50%">Real Robot</th>
</tr>
<tr>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/8f6d80cc-e29d-4b69-85fd-850f0b9c5fdc" controls preload="none" width="100%"></video></td>
  <td align="center" width="50%"><video src="https://github.com/user-attachments/assets/717a7a2c-1908-44e2-aef3-597e033a4f4c" controls preload="none" width="100%"></video></td>
</tr>
</table>

</details>

## Community

Join the **HUMANO benchmark 测试群 2** on WeChat to discuss the benchmark and share feedback.

<table align="center">
  <tr>
    <td align="center"><img src="assets/images/wechat-group.jpg" width="220" alt="WeChat QR code for HUMANO benchmark 测试群 1"></td>
    <td align="center"><img src="assets/images/wechat-group-2.png" width="220" alt="WeChat QR code for HUMANO benchmark 测试群 2"></td>
  </tr>
</table>

## Citation

If you use HUMANO in your research, please cite our [technical report](https://arxiv.org/abs/2611.41337).

```bibtex
@article{fu2026humano,
  title         = {{HUMANO}: A Large-Scale Benchmark for Generalist Humanoid Loco-Manipulation},
  author        = {Jiajun Fu and Shuanghao Bai and Youyi Kou and Changjing He and
                   Baohua Yin and Hengtao Li and Jiacheng Liu and Peiyang Li and
                   Yulong Wu and Zijian Yang and Qishen Wang and Mingyang Sun and
                   Junyu Wu and Yao Mu and Badong Chen and Pengxiang Ding},
  year          = {2026},
  journal       = {CoRR},
  volume        = {abs/2611.41337},
  eprint        = {2611.41337},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2611.41337},
  url           = {https://arxiv.org/abs/2611.41337}
}
```

## License & Acknowledgements

HUMANO code is distributed under the [MIT License](license.md). Some parts are derive from [SIMPLE](https://github.com/physical-superintelligence-lab/SIMPLE). See the [third-party notices](docs/third-party-notices.md) and the terms supplied with the datasets, assets and model weights.

We thank the authors and contributors of the open-source projects, datasets, and models that made HUMANO possible.
