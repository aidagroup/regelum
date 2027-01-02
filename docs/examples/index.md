# Examples

Every example is a runnable module of the repository under `examples/`.
It builds a phased reactive system from a list of nodes, prints the compile
report and the node schedule of every phase, runs the system, and writes the
figures and the animation of its page.

Every page tells the same story in the same order:

1. **What this example shows**: what we do and what result we want.
2. **Where it comes from**: the papers and code the model, environment or algorithm follows.
3. **Structure**: the phase graph drawn from the compiled system, with the nodes of every phase.
4. **Steps**: the plant and the controller, or the environment and the training, one subsection per section of the code.
5. **Result**: the animation, the figure and the numbers of a stated run.

Run an example from a checkout of the repository; the options are listed on its
page and by `--help`:

```sh
uv run python -m examples.robots.three_wheeled_robot
uv run python -m examples.robots.three_wheeled_robot --help
```

The examples that train neural networks use the optional dependency groups
`torch` and `jax` (`uv run --group torch ...`); the Regelum library itself
imports neither. Shared helpers (figure style, animations, command line) live
in `examples/utils/`.

## First steps

<div class="grid cards" markdown>

-   [![Free pendulum](../assets/examples/free_pendulum/free_pendulum.gif#only-light)![Free pendulum](../assets/examples/free_pendulum/free_pendulum-dark.gif#only-dark)](free_pendulum.md)

    **[Free pendulum](free_pendulum.md)**

    A pendulum without torque: a continuous plant, an observer and a logger, the smallest system with a continuous phase.

-   [![Controlled pendulum](../assets/examples/controlled_pendulum/controlled_pendulum.gif#only-light)![Controlled pendulum](../assets/examples/controlled_pendulum/controlled_pendulum-dark.gif#only-dark)](controlled_pendulum.md)

    **[Controlled pendulum](controlled_pendulum.md)**

    A sampled PD controller with a torque limit swings the pendulum up and holds it upright.

</div>

## Control and robotics

<div class="grid cards" markdown>

-   [![Three-wheeled robot parking](../assets/examples/three_wheeled_robot/three_wheeled_robot.gif#only-light)![Three-wheeled robot parking](../assets/examples/three_wheeled_robot/three_wheeled_robot-dark.gif#only-dark)](three_wheeled_robot.md)

    **[Three-wheeled robot parking](three_wheeled_robot.md)**

    A mode supervisor selects one of four controller phases in every tick and parks the robot at the origin.

-   [![Omnibot waypoint mission](../assets/examples/omnibot/omnibot.gif#only-light)![Omnibot waypoint mission](../assets/examples/omnibot/omnibot-dark.gif#only-dark)](omnibot.md)

    **[Omnibot waypoint mission](omnibot.md)**

    An omnidirectional robot visits four waypoints in a constant drift; a disturbance observer compensates the drift.

-   [![Multi-robot position swap](../assets/examples/multi_robot/multi_robot.gif#only-light)![Multi-robot position swap](../assets/examples/multi_robot/multi_robot-dark.gif#only-dark)](multi_robot.md)

    **[Multi-robot position swap](multi_robot.md)**

    Three robots swap places across a ring; a safety monitor switches the whole fleet to the avoidance phase.

-   [![Underwater vehicle](../assets/examples/underwater_vehicle/underwater_vehicle.gif#only-light)![Underwater vehicle](../assets/examples/underwater_vehicle/underwater_vehicle-dark.gif#only-dark)](underwater_vehicle.md)

    **[Underwater vehicle](underwater_vehicle.md)**

    A vehicle with two thrusters goes around a contaminated zone and surfaces under a boat; guards select the guidance law.

-   [![Two-inverter static droop control](../assets/examples/two_inverter_static_droop/two_inverter_static_droop.gif#only-light)![Two-inverter static droop control](../assets/examples/two_inverter_static_droop/two_inverter_static_droop-dark.gif#only-dark)](two_inverter_static_droop.md)

    **[Two-inverter static droop control](two_inverter_static_droop.md)**

    A three-phase microgrid with two inverters, LCL filters and droop control under load steps.

</div>

## Reinforcement learning

<div class="grid cards" markdown>

-   [![TD3](../assets/examples/rl_td3/rl_td3.gif#only-light)![TD3](../assets/examples/rl_td3/rl_td3-dark.gif#only-dark)](rl_td3.md)

    **[TD3](rl_td3.md)**

    Twin Delayed DDPG in PyTorch and in JAX; the delayed policy update is a guarded branch.

-   [![SAC](../assets/examples/rl_sac/rl_sac.gif#only-light)![SAC](../assets/examples/rl_sac/rl_sac-dark.gif#only-dark)](rl_sac.md)

    **[SAC](rl_sac.md)**

    Soft Actor-Critic with automatic entropy temperature.

-   [![PPO](../assets/examples/rl_ppo/rl_ppo.gif#only-light)![PPO](../assets/examples/rl_ppo/rl_ppo-dark.gif#only-dark)](rl_ppo.md)

    **[PPO](rl_ppo.md)**

    Proximal Policy Optimization; the update epochs are a bounded loop unrolled into phases.

-   [![CALF](../assets/examples/rl_calf/rl_calf.gif#only-light)![CALF](../assets/examples/rl_calf/rl_calf-dark.gif#only-dark)](rl_calf.md)

    **[CALF](rl_calf.md)**

    Critic Monotone Envelope on top of TD3: a nominal policy, a critic certificate and a guarded choice of the applied action.

-   [![Benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks.gif#only-light)![Benchmarks](../assets/examples/rl_benchmarks/rl_benchmarks-dark.gif#only-dark)](rl_benchmarks.md)

    **[Benchmarks](rl_benchmarks.md)**

    Seven control problems and the runs of the four algorithms on them. Start with the [overview](rl.md).

</div>

## Networks and clusters

<div class="grid cards" markdown>

-   [![DDoS detection and mitigation](../assets/examples/ddos_detection/ddos_detection.gif#only-light)![DDoS detection and mitigation](../assets/examples/ddos_detection/ddos_detection-dark.gif#only-dark)](ddos_detection.md)

    **[DDoS detection and mitigation](ddos_detection.md)**

    An MLP detector per access point, an LSTM correlator and a mitigation phase behind an alarm guard, on synthetic traffic.

-   [![Cluster autoscaling with admission control](../assets/examples/cluster_autoscaling/cluster_autoscaling.gif#only-light)![Cluster autoscaling with admission control](../assets/examples/cluster_autoscaling/cluster_autoscaling-dark.gif#only-dark)](cluster_autoscaling.md)

    **[Cluster autoscaling with admission control](cluster_autoscaling.md)**

    A load balancer, workers with bounded queues, an autoscaler and an overload controller under a load surge.

-   [![Adaptive-bitrate video player](../assets/examples/video_player/video_player.gif#only-light)![Adaptive-bitrate video player](../assets/examples/video_player/video_player-dark.gif#only-dark)](video_player.md)

    **[Adaptive-bitrate video player](video_player.md)**

    A discrete feedback loop that lowers the bitrate through a guarded phase when the buffer would stall.

</div>

## Language and compile checks

<div class="grid cards" markdown>

-   [![Instance connections](../assets/examples/instance_connect/instance_connect.gif#only-light)![Instance connections](../assets/examples/instance_connect/instance_connect-dark.gif#only-dark)](instance_connect.md)

    **[Instance connections](instance_connect.md)**

    Ports connected after instantiation, for several instances of one node class.

-   [![Xcos algebraic-loop resolution](../assets/examples/xcos_loop_resolving/xcos_loop_resolving.gif#only-light)![Xcos algebraic-loop resolution](../assets/examples/xcos_loop_resolving/xcos_loop_resolving-dark.gif#only-dark)](xcos_loop_resolving.md)

    **[Xcos algebraic-loop resolution](xcos_loop_resolving.md)**

    The compiler rejects an algebraic loop, and phases resolve it.

-   [![Compile checks](../assets/examples/compile_checks/compile_checks.gif#only-light)![Compile checks](../assets/examples/compile_checks/compile_checks-dark.gif#only-dark)](compile_checks.md)

    **[Compile checks](compile_checks.md)**

    Minimal accepted and rejected models for the conditions C1, C3 and C2\*.

</div>

## Paper benchmarks

The [paper benchmarks](paper_benchmarks.md) reproduce the measurements of the paper with pinned versions: the comparison with OpenModelica, the growth to 64 inverters, and the cost of checks and ticks.
