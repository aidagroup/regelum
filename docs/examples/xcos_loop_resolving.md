# Xcos Algebraic-Loop Resolution

This example reproduces the Scilab/Xcos direct-feedthrough feedback diagram:
Regelum rejects it as a C1 phase-dependency cycle and resolves it with two
phases, matching the Xcos repair with an explicit delay block.

## What this example shows

A constant, a sum block and a gain of \(-1\) in feedback form an algebraic loop
when taken as instantaneous blocks: the sum and gain need each other's current
output in the same evaluation step. Regelum's C1 check rejects the literal
one-phase model at compile time, and the two-phase model `sum -> gain` breaks
the loop with a one-tick delay. The example also states plainly that the delayed
model is a different dynamical system from the instantaneous equations. It
exercises C1, C3, an acyclic phase graph, and cross-phase state feedback.

## Where it comes from

- Scilab, "xcos - Block diagram editor and GUI for the hybrid simulator",
  Scilab Online Help, 2025.0.0.
  [https://help.scilab.org/docs/2025.0.0/en_US/xcos.html](https://help.scilab.org/docs/2025.0.0/en_US/xcos.html)
  - the Xcos block-diagram editor and compiler/simulator semantics. The two
  screenshots show the literal constant/sum/gain direct-feedthrough diagram and
  the same diagram repaired with an explicit delay block; the Regelum node
  classes and phases reproduce that structure and its one-tick delay.
- The literal and phase-scheduled Regelum systems and the comparison are written
  for this example. No algebraic-node variant or closed-form solver is included:
  the delay model is the only compiled model.

## Structure

![Phase graph of the Xcos algebraic-loop example](../assets/examples/xcos_loop_resolving/xcos_loop_resolving_graph.svg#only-light)
![Phase graph of the Xcos algebraic-loop example](../assets/examples/xcos_loop_resolving/xcos_loop_resolving_graph-dark.svg#only-dark)

One tick runs `sum` and then `gain`; `Sum` reads `Gain.State.output` from the
previous tick because `Gain` is not active in the `sum` phase.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `sum` | `Constant`, `Sum` | `Constant` publishes 1.0; `Sum` computes \(1 + g_{k-1}\) and transitions unconditionally to `gain`. |
| `gain` | `Gain`, `Trash` | `Gain` computes \(-s_k\); `Trash` records it and the phase terminates the tick. |

## Steps

### 1. The Xcos diagram

The literal diagram has a constant, a sum block and a gain block in a feedback
loop:

![Literal algebraic loop in Scilab/Xcos](../assets/examples/xcos_loop_resolving/scilab_algebraic_loop.png){ width="620" }

The four Regelum nodes correspond to the blocks: `Constant`, `Sum`, `Gain` and
`Trash` (the recorder for `Gain.State.output`). The instantaneous equations are

\[
s = 1 + g, \qquad g = -s
\quad\Rightarrow\quad s = \frac{1}{2}, \qquad g = -\frac{1}{2}.
\]

### 2. Why it is rejected (the algebraic loop)

`build_literal_system` puts `Constant`, `Sum`, `Gain` and `Trash` in the single
phase `literal-loop`. `Sum` reads `Gain.State.output` and `Gain` reads
`Sum.State.total`, so the phase dependency graph contains the cycle
`Sum -> Gain -> Sum`. C1 cannot schedule that phase and the compiler reports:

```text
literal-loop: C1 violation: phase dependency graph is cyclic (Constant->Sum, Gain->Sum, Gain->Trash, Sum->Gain)
```

The compiler is a scheduler, not an algebraic-equation solver; it refuses the
direct-feedthrough cycle instead of solving \(s = 1 - s\).

### 3. Resolution with phases

The repair puts an explicit delay in the feedback path:

![Resolved Xcos diagram with a delay block](../assets/examples/xcos_loop_resolving/scilab_resolved.png){ width="420" }

In Regelum the same structure is two phases: `sum` runs `Constant` and `Sum`,
then `gain` runs `Gain` and `Trash`. With \(g_{-1} = 0\) the tick recurrence is

\[
s_k = 1 + g_{k-1}, \qquad g_k = -s_k, \qquad k = 1, 2, \ldots
\]

This is a different system from the instantaneous equations: it has a one-tick
delay and oscillates between \(1\) and \(0\) instead of converging to
\(s = 0.5\), \(g = -0.5\). The compile report verifies both phase schedules,
`sum: ('Constant', 'Sum')` and `gain: ('Gain', 'Trash')`, with no cycles.

### 4. Result compared with Scilab

The phase-scheduled run matches the Xcos delay-block recurrence:

| Tick | `Sum.total` \(= s_k\) | `Gain.output` \(= g_k\) | `Trash.last` |
| --- | --- | --- | --- |
| 1 | 1.0 | -1.0 | -1.0 |
| 2 | 0.0 | -0.0 | -0.0 |
| 3 | 1.0 | -1.0 | -1.0 |
| 4 | 0.0 | -0.0 | -0.0 |
| 5 | 1.0 | -1.0 | -1.0 |

The `-0.0` entries come from Python floating-point multiplication
`-1.0 * 0.0`.

## Result

Command:

```bash
uv run python -m examples.xcos_loop_resolving.xcos_loop_resolving
```

Default options: 10 ticks, no randomness. The result figure shows the
`sum -> gain` phase graph and the tick signals:

![Xcos phase-scheduled loop ticks](../assets/examples/xcos_loop_resolving/xcos_loop_resolving.svg#only-light)
![Xcos phase-scheduled loop ticks](../assets/examples/xcos_loop_resolving/xcos_loop_resolving-dark.svg#only-dark)

Printed output:

```text
=== literal diagram ===
literal-loop: C1 violation: phase dependency graph is cyclic (Constant->Sum, Gain->Sum, Gain->Trash, Sum->Gain)

=== phase-scheduled feedback ===
compile_ok = True, verified = True
phase schedules: sum=('Constant', 'Sum') | gain=('Gain', 'Trash')
tick 1: sum=1.0, gain=-1.0, trash=-1.0
tick 2: sum=0.0, gain=-0.0, trash=-0.0
tick 3: sum=1.0, gain=-1.0, trash=-1.0
tick 4: sum=0.0, gain=-0.0, trash=-0.0
tick 5: sum=1.0, gain=-1.0, trash=-1.0
```

The literal phase fails C1 with the cycle listed; the two-phase model compiles
verified and reproduces the delayed recurrence \(s_k = 1 + g_{k-1}\),
\(g_k = -s_k\) with \(g_{-1} = 0\).

## Run it

```bash
uv run python -m examples.xcos_loop_resolving.xcos_loop_resolving
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--ticks` | `10` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/xcos_loop_resolving` | Where the result figure and the structure graph are written. |

The default run regenerates the result figure and the structure graph (light and
dark); the two Scilab screenshots are static PNG assets and there is no
animation.

## Source code

??? example "examples/xcos_loop_resolving/xcos_loop_resolving.py"

    ```python
    --8<-- "examples/xcos_loop_resolving/xcos_loop_resolving.py"
    ```
