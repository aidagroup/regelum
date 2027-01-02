# Regelum Examples

These examples are local repository examples. They are not packaged into the
PyPI distribution; run them from a checkout of the repository.

Regelum targets feedback systems where the next step depends on state produced
by previous steps. The paper motivation is that this structure is common in
closed-loop control, robotics, power systems, autonomous driving, and industrial
automation. The same flexibility also creates verification obligations before
runtime: a model author can write mutually dependent nodes in one phase,
overlapping or incomplete guarded transitions, or a phase graph that never
reaches termination. Regelum therefore compiles and checks the PRS structure
before simulation.

At compile time, Regelum checks node and phase consistency, phase-local
schedulability, guarded-transition determinism, and tick termination or
cycle-resolution conditions. See the documentation for the corresponding
[node model](../docs/concepts/nodes.md), [phase model](../docs/concepts/phases.md),
and [compile report](../docs/concepts/compilation.md).

| Example | What it shows |
| --- | --- |
| [`free_pendulum`](free_pendulum/) | A torque-free continuous pendulum, observer, logger, and response plot. |
| [`controlled_pendulum`](controlled_pendulum/) | Closed-loop pendulum stabilization with sampled controller torque and a response plot. |
| [`robots`](robots/) | Parking of a three-wheeled robot with four guarded controller modes, an omnibot waypoint mission with a drift observer, a fleet of robots that swap places under a safety monitor, and an underwater vehicle that detours around a contaminated zone. |
| [`two_inverter_static_droop`](two_inverter_static_droop/) | A larger three-phase microgrid simulation with static droop control and SVG output. |
| [`rl`](rl/) | TD3, SAC, and PPO as phased reactive systems on seven control benchmarks; PyTorch and JAX are optional dependency groups. |
| [`ddos_detection`](ddos_detection/) | A DDoS detection and mitigation pipeline on synthetic flow statistics: MLP detectors per access point, an LSTM correlator, and a mitigation phase behind an alarm guard. |
| [`cluster_autoscaling`](cluster_autoscaling/) | A cluster under load: load balancer, workers with bounded queues, an autoscaler, and an overload controller with scale-out and shed-load phases. |
| [`paper_benchmarks`](paper_benchmarks/) | The measurements of the paper with pinned versions: the comparison with OpenModelica, the growth to 64 inverters, and the cost of checks and ticks. |
| [`video_player`](video_player/) | A discrete adaptive-bitrate feedback loop with conditional phase branching. |
| [`instance_connect`](instance_connect/) | Post-instantiation port connections for multiple instances of the same node class. |
| [`xcos_loop_resolving`](xcos_loop_resolving/) | Algebraic-loop rejection and phase-based resolution of a Scilab/Xcos-style diagram. |
| [`compile_checks`](compile_checks/) | Minimal positive and negative examples for C1, C3, and C2* compile checks. |

Every example draws its figure with the shared style module
[`utils/figstyle.py`](utils/figstyle.py): the phase graph in a figure is rendered from the
compiled system, and each figure is saved in a light and a dark variant.
Each example has a page in the documentation under
[`docs/examples/`](../docs/examples/index.md).
