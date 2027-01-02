# Reinforcement learning on Regelum

Reinforcement-learning algorithms written as phased reactive systems: the plant,
the task, the replay buffer, the networks, the learner steps and the loggers are
nodes, and the guarded branches between them are phases. One tick is one
environment step; every algorithm runs a short smoke run by default and saves
its figure, structure graph and greedy-rollout GIF to `outputs/rl_<algorithm>`
(git-ignored). The page assets under `docs/assets/examples/` are rebuilt only by
`examples.rl.report` from the saved JSON logs in
`docs/assets/examples/rl_benchmarks/runs/`.

The implementations follow the single-file algorithms of CleanRL and the
conventions of Stable-Baselines3; the seven control problems are those of the
Critic Monotone Envelope paper (`aidagroup/calf-envelope`).

```sh
uv run --group torch python -m examples.rl.td3
uv run --group torch python -m examples.rl.sac
uv run --group torch python -m examples.rl.ppo
uv run --group torch python -m examples.rl.calf
uv run --group jax python -m examples.rl.td3_jax
uv run --group torch --group jax python -m examples.rl.report
```

The algorithm modules are `td3.py`, `td3_jax.py`, `sac.py`, `ppo.py` and
`calf.py` (TD3 on top of the Critic Monotone Envelope); `nominal.py` ports the
nominal policies of the seven benchmarks, `presets.py` holds the per-benchmark
budgets and hyperparameters selected by `--benchmark`, the shared nodes,
networks, evaluation and drawing live in `common/`, the still numpy benchmark
problems in `benchmarks/`, and the report in `report.py`. Documentation:
`docs/examples/rl.md` (overview), `rl_td3.md`, `rl_sac.md`, `rl_ppo.md`,
`rl_calf.md` and `rl_benchmarks.md`.
