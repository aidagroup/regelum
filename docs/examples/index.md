# Examples

Every example is a runnable module of the repository under `examples/`.
It builds a phased reactive system, prints the compile report and the node
schedule of every phase, runs the system, and draws its own figure.
The phase graph in a figure is rendered from the compiled system, so the
picture and the model are the same object.
A coloured phase is a branch that a guard selects, and the same colour marks
the ticks in which the branch ran.

Run an example from a checkout of the repository:

```sh
uv run python -m examples.cluster_autoscaling.cluster_autoscaling
```

The examples that train neural networks use the optional dependency groups
`torch` and `jax`; the Regelum library itself imports neither.

## First steps

<div class="grid cards" markdown>

-   [![Free pendulum](../assets/examples/pendulum/free_pendulum_response.svg#only-light)![Free pendulum](../assets/examples/pendulum/free_pendulum_response-dark.svg#only-dark)](free_pendulum.md)

    **[Free pendulum](free_pendulum.md)**

    A continuous plant, an observer and a logger: the smallest system with a
    continuous phase.

-   [![Controlled pendulum](../assets/examples/pendulum/controlled_pendulum_response_torque4.svg#only-light)![Controlled pendulum](../assets/examples/pendulum/controlled_pendulum_response_torque4-dark.svg#only-dark)](controlled_pendulum.md)

    **[Controlled pendulum](controlled_pendulum.md)**

    A sampled controller closes the loop around the continuous plant.

</div>

## Control and robotics

<div class="grid cards" markdown>

-   [![Three-wheeled robot parking](../assets/examples/robots/three_wheeled_robot.svg#only-light)![Three-wheeled robot parking](../assets/examples/robots/three_wheeled_robot-dark.svg#only-dark)](three_wheeled_robot.md)

    **[Three-wheeled robot parking](three_wheeled_robot.md)**

    A mode supervisor selects one of four controller phases in every tick.

-   [![Omnibot waypoint mission](../assets/examples/robots/omnibot.svg#only-light)![Omnibot waypoint mission](../assets/examples/robots/omnibot-dark.svg#only-dark)](omnibot.md)

    **[Omnibot waypoint mission](omnibot.md)**

    A disturbance observer and a waypoint ledger that advances through a
    guarded phase.

-   [![Multi-robot position swap](../assets/examples/robots/multi_robot.svg#only-light)![Multi-robot position swap](../assets/examples/robots/multi_robot-dark.svg#only-dark)](multi_robot.md)

    **[Multi-robot position swap](multi_robot.md)**

    Three robots swap places across a ring; a safety monitor switches the
    whole fleet to the avoidance phase.

-   [![Two-inverter microgrid](../assets/examples/two_inverter_static_droop/lcl1_capacitor_voltages.svg#only-light)![Two-inverter microgrid](../assets/examples/two_inverter_static_droop/lcl1_capacitor_voltages-dark.svg#only-dark)](two_inverter_static_droop.md)

    **[Two-inverter static droop control](two_inverter_static_droop.md)**

    A three-phase microgrid with two inverters, LCL filters and droop control.

</div>

## Reinforcement learning

<div class="grid cards" markdown>

-   [![TD3 on the pendulum](../assets/examples/rl/td3_pendulum.svg#only-light)![TD3 on the pendulum](../assets/examples/rl/td3_pendulum-dark.svg#only-dark)](rl_td3.md)

    **[TD3](rl_td3.md)**

    Twin Delayed DDPG in PyTorch and in JAX; the delayed policy update is a
    guarded branch.

-   [![SAC on the pendulum](../assets/examples/rl/sac_pendulum.svg#only-light)![SAC on the pendulum](../assets/examples/rl/sac_pendulum-dark.svg#only-dark)](rl_sac.md)

    **[SAC](rl_sac.md)**

    Soft Actor-Critic; the policy and temperature updates alternate in a
    chain of phases.

-   [![PPO on the omnibot](../assets/examples/rl/ppo_omnibot.svg#only-light)![PPO on the omnibot](../assets/examples/rl/ppo_omnibot-dark.svg#only-dark)](rl_ppo.md)

    **[PPO](rl_ppo.md)**

    Proximal Policy Optimization; the update epochs are a bounded loop
    unrolled into phases.

-   [![Learning curves on the seven benchmarks](../assets/examples/rl/benchmarks.svg#only-light)![Learning curves on the seven benchmarks](../assets/examples/rl/benchmarks-dark.svg#only-dark)](rl_benchmarks.md)

    **[Benchmarks](rl_benchmarks.md)**

    The seven control problems of the CALF papers and the runs of the three
    algorithms on them. Start with the [overview](rl.md).

</div>

## Networks and clusters

<div class="grid cards" markdown>

-   [![DDoS detection pipeline](../assets/examples/ddos_detection/ddos_detection.svg#only-light)![DDoS detection pipeline](../assets/examples/ddos_detection/ddos_detection-dark.svg#only-dark)](ddos_detection.md)

    **[DDoS detection and mitigation](ddos_detection.md)**

    Flow features, an MLP detector per access point, an LSTM correlator and a
    mitigation phase behind an alarm guard.

-   [![Cluster under load](../assets/examples/cluster_autoscaling/cluster_autoscaling.svg#only-light)![Cluster under load](../assets/examples/cluster_autoscaling/cluster_autoscaling-dark.svg#only-dark)](cluster_autoscaling.md)

    **[Cluster autoscaling with admission control](cluster_autoscaling.md)**

    A load balancer, workers with bounded queues, an autoscaler and an
    overload controller.

-   [![Adaptive-bitrate video player](../assets/examples/video_player/video_player.svg#only-light)![Adaptive-bitrate video player](../assets/examples/video_player/video_player-dark.svg#only-dark)](video_player.md)

    **[Adaptive-bitrate video player](video_player.md)**

    A discrete feedback loop that drops the quality through a guarded phase.

</div>

## Language and compile checks

<div class="grid cards" markdown>

-   [![Instance connections](../assets/examples/instance_connect/instance_connect.svg#only-light)![Instance connections](../assets/examples/instance_connect/instance_connect-dark.svg#only-dark)](instance_connect.md)

    **[Instance connections](instance_connect.md)**

    Ports connected after instantiation, for several instances of one node
    class.

-   [![Algebraic-loop resolution](../assets/examples/xcos_loop_resolving/xcos_loop_resolving.svg#only-light)![Algebraic-loop resolution](../assets/examples/xcos_loop_resolving/xcos_loop_resolving-dark.svg#only-dark)](xcos_loop_resolving.md)

    **[Xcos algebraic-loop resolution](xcos_loop_resolving.md)**

    The compiler rejects an algebraic loop, and phases resolve it.

-   [![Bounded loop as a chain of phases](../assets/examples/compile_checks/bounded_loop.svg#only-light)![Bounded loop as a chain of phases](../assets/examples/compile_checks/bounded_loop-dark.svg#only-dark)](compile_checks.md)

    **[Compile checks](compile_checks.md)**

    Minimal accepted and rejected models for the conditions C1, C3 and C2\*.

</div>
