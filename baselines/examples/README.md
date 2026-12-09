# Policy Deployment Modules

Built-in policies use HUMANO's `.venv`. The evaluation launcher starts the selected module; provide a compatible checkpoint and its model files.

## Built-in policies: HUMANO environment

| Model         | Deployment module                                      |
| --------------- | -------------------------------------------------------- |
| ACT           | `baselines.lerobot_runtime.deploy.act_serve`           |
| Diffusion     | `baselines.lerobot_runtime.deploy.diffusion_serve`     |
| Pi0.5         | `baselines.lerobot_runtime.deploy.pi05_serve`          |
| Flow Matching | `baselines.lerobot_runtime.deploy.flow_matching_serve` |
| GR00T N1.7    | `baselines.gr00t_n17.deploy.gr00t_serve`               |
| Psi0          | `baselines.psi0.deploy.psi0_serve`                     |

Use `--help` for module-specific options:

```bash
PYTHONPATH="$PWD:$PWD/src" .venv/bin/python -m baselines.lerobot_runtime.deploy.act_serve --help
```

For a custom policy, copy [policy_adapter.py](policy_adapter.py) and implement `load_policy`, `predict` and `reset`. Follow [Policy Integration and Evaluation](../../docs/benchmark/evaluation.md) for service startup, observation/action formats and evaluation commands.
