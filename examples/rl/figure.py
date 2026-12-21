"""Redraw the figure of a training run from its saved episode records.

    uv run --group torch python -m examples.rl.figure docs/assets/examples/rl/runs/td3_pendulum.json \
        --output docs/assets/examples/rl/td3_pendulum.svg

The phase graph in the figure comes from the system that the algorithm module
builds for the benchmark of the run; the curves come from the JSON file.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from examples.rl.training import draw_training, load_result
from examples.utils import figstyle

MODULES = {"TD3": "td3", "SAC": "sac", "PPO": "ppo", "TD3-JAX": "td3_jax"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="JSON file written with --log")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    result = load_result(args.run)
    module = importlib.import_module(f"examples.rl.{MODULES[result.algorithm]}")
    system = module.build_system(result.benchmark, seed=result.seed)
    written = figstyle.save(
        lambda: draw_training(system, result, graph=module.graph_style(system)), args.output
    )
    print("figure -> " + ", ".join(str(path) for path in written))


if __name__ == "__main__":
    main()
