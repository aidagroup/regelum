# Paper Benchmarks

The measurements of the paper *Regelum: A Framework for Declarative Modeling and
Simulation of Control Systems*: the comparison of the two-inverter example with
OpenModelica, the growth of a microgrid to 64 inverters, and the cost of
compile-time checks and of one tick.

```sh
cd examples/paper_benchmarks
uv run reproduce.py              # everything, about 13 minutes
uv run reproduce.py --quick --skip-omg   # reduced sizes, about 1 minute
```

The command creates the environment from `uv.lock`, runs the measurements, writes
them to `artifacts/`, and checks them: deterministic results by their SHA-256 in
`expected/`, timing results by the set of configurations and the structure of the
data. The numbers printed in the paper are stored in `results/`.

| File | Measurement |
| --- | --- |
| [`scripts/benchmark.py`](scripts/benchmark.py) | Compile time and tick time for models with up to 3000 nodes, 256 phases, a cycle of 64 phases, and 256 continuous states, compared with a hand-written Python loop. |
| [`scripts/microgrid_scaling.py`](scripts/microgrid_scaling.py) | A microgrid with 2 to 64 inverters: compile time, tick time, and memory for CVODES and LSODA. |
| [`scripts/stiffness.py`](scripts/stiffness.py) | Time constants of the electrical subsystem of the two-inverter example. |
| [`scripts/algebraic_loop.py`](scripts/algebraic_loop.py) | The algebraic-loop example: the C1 diagnostic, the two-phase model, and the node that solves the equations. |
| [`omg/compare.py`](omg/compare.py) | The two-inverter example against the OpenModelica Microgrid Gym, sample by sample. |

## Comparison with OpenModelica

`omg/setup.sh` downloads the
[OpenModelica Microgrid Gym](https://github.com/upb-lea/openmodelica-microgrid-gym)
at commit `a81e522` and creates two environments, one for each tool.
`reproduce.py` calls it on the first run. Both models run 6000 steps of 50 µs with
a load step from 20 to 40 Ohm; [`omg/PARAMETERS.md`](omg/PARAMETERS.md) lists the
correspondence of all parameters.

`omg/omg_worker.py` is adapted from an example of that project and is distributed
under its license, GPL-3.0. All other files are under the MIT license of Regelum.

## Versions

Python 3.13, Regelum 0.5.0, NumPy 2.5.5, SciPy 1.18.1, CasADi 3.8.2, Z3 5.5.0,
Matplotlib 3.11.2; `uv.lock` pins all transitive dependencies. The stored results
were measured on an AMD Ryzen Threadripper 3990X with 128 GB of memory. The package
code (`src/regelum`) of release 0.5.1 is identical to that of 0.5.0, so the results
apply to both releases.
