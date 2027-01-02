# Paper Benchmarks

The measurements of the paper *Regelum: A Framework for Declarative Modeling and Simulation of Control Systems*, in one directory with pinned versions: [`examples/paper_benchmarks`](https://github.com/aidagroup/regelum/tree/main/examples/paper_benchmarks).

## Run

```sh
cd examples/paper_benchmarks
uv run reproduce.py
```

The command creates the environment from the lock file, runs all measurements in about 13 minutes, and checks them against the stored results. `uv run reproduce.py --quick --skip-omg` runs reduced sizes in about one minute.

## Comparison with OpenModelica

The [two-inverter example](two_inverter_static_droop.md) is compared with the same example of the [OpenModelica Microgrid Gym](https://github.com/upb-lea/openmodelica-microgrid-gym) on 6001 common samples: 0.3 s, a tick of 50 µs, and a load step from 20 to 40 Ohm.

| Regelum solver | Largest error of voltages and currents | Largest relative RMS error | Run time | Reference |
| --- | --- | --- | --- | --- |
| LSODA, tolerances of the reference | \(1.8 \cdot 10^{-6}\) V, A | \(5.4 \cdot 10^{-10}\) | 9.30 s | 7.00 s |
| CVODES, \(10^{-9}\) and \(10^{-8}\) | 1.07 V, 0.11 A | \(7.5 \cdot 10^{-4}\) | 7.99 s | 7.00 s |

## Growth to many inverters

Every additional inverter is a new set of the same nodes; the phase graph remains the same.

| Inverters | Nodes | Continuous states | Compile, ms | Tick with CVODES, ms | Tick with LSODA, ms |
| --- | --- | --- | --- | --- | --- |
| 2 | 15 | 24 | 19.6 | 1.42 | 1.74 |
| 8 | 45 | 78 | 49.5 | 3.56 | 3.56 |
| 64 | 325 | 582 | 346 | 40.7 | 24.2 |

## Cost of checks and ticks

The tick is compared with a hand-written Python loop that calls the same nodes in the same order.

| Model | Size | Compile, ms | Tick, µs | Loop, µs |
| --- | --- | --- | --- | --- |
| Nodes in one phase | 3000 | 1317 | 119 347 | 4163 |
| Chain of phases | 256 | 2420 | 10 332 | 298 |
| Cycle of phases | 64 | 24 453 | 2314 | 49.4 |
| Continuous states | 256 | 3.75 | 913 | 762 |
