# Xcos Algebraic-Loop Resolution

A constant, a sum block and a gain of \(-1\) in feedback form an algebraic loop; Regelum rejects the one-phase model at compile time and runs it once the loop is split into two phases.

![Xcos loop animation](../assets/examples/xcos_loop_resolving/xcos_loop_resolving.gif#only-light)
![Xcos loop animation](../assets/examples/xcos_loop_resolving/xcos_loop_resolving-dark.gif#only-dark)

## What this example shows

Taken as instantaneous blocks, the sum and the gain each need the other's current output in the same evaluation step. Scilab/Xcos stops on such a diagram with the message "Algebraic loop." and runs it after a delay block is inserted in the feedback path. Regelum treats the same diagram in the same two steps: the C1 check rejects the literal one-phase model, and a `sum` phase followed by a `gain` phase puts a one-tick delay in the feedback. The delayed model is a different dynamical system from the instantaneous equations, and the page states both. The example exercises C1, an unconditional phase chain and state feedback across ticks.

## Where it comes from

- Scilab, "xcos - Block diagram editor and GUI for the hybrid simulator", Scilab Online Help, 2025.0.0. [https://help.scilab.org/docs/2025.0.0/en_US/xcos.html](https://help.scilab.org/docs/2025.0.0/en_US/xcos.html) - the block-diagram editor in which the two diagrams of this page are drawn: the literal constant/sum/gain feedback with its "Algebraic loop." message, and the same diagram with a delay block in the feedback path.
- The four node classes, the literal one-phase system and the two-phase system are written for this example. It contains no algebraic-equation solver: the delayed model is the only one that compiles.

## Structure

![Phase graph of the Xcos algebraic-loop example](../assets/examples/xcos_loop_resolving/xcos_loop_resolving_graph.svg#only-light)
![Phase graph of the Xcos algebraic-loop example](../assets/examples/xcos_loop_resolving/xcos_loop_resolving_graph-dark.svg#only-dark)

Every tick runs `sum` and then `gain`, and ends. `Sum` reads the gain output of the previous tick, because `Gain` runs in a later phase. All 6 compile checks are verified.

| Phase | Nodes | What happens |
| --- | --- | --- |
| `sum` | `Constant`, `Sum` | `Constant` publishes \(1\); `Sum` computes \(s_k = 1 + g_{k-1}\). |
| `gain` | `Gain`, `Trash` | `Gain` computes \(g_k = -s_k\); `Trash` records it. |

## Steps

### 1. The Xcos diagram

The literal diagram has a constant, a sum block and a gain block in a feedback loop, and Xcos reports an algebraic loop:

![Literal algebraic loop in Scilab/Xcos](../assets/examples/xcos_loop_resolving/scilab_algebraic_loop.png){ width="620" }

Four nodes stand for the blocks: `Constant`, `Sum`, `Gain` and `Trash`, the recorder of the gain output. With \(s\) the sum and \(g\) the gain output, the instantaneous equations are

\[
s = 1 + g, \qquad g = -s
\quad\Rightarrow\quad s = \frac{1}{2}, \qquad g = -\frac{1}{2}.
\]

### 2. The algebraic loop

`build_literal_system` puts all four nodes in the single phase `literal-loop`. `Sum` reads `Gain.State.output` and `Gain` reads `Sum.State.total`, so the dependency graph of the phase contains the cycle `Sum -> Gain -> Sum`. No execution order satisfies both reads, and C1 rejects the system:

```text
literal-loop: C1 violation: phase dependency graph is cyclic (Constant->Sum, Gain->Sum, Gain->Trash, Sum->Gain)
```

The compiler orders nodes; it does not solve \(s = 1 - s\).

### 3. Resolution with phases

In Xcos the diagram runs after a delay block is placed in the feedback path:

![Resolved Xcos diagram with a delay block](../assets/examples/xcos_loop_resolving/scilab_resolved.png){ width="420" }

`build_system` expresses the delay with two phases: `sum` runs `Constant` and `Sum`, then `gain` runs `Gain` and `Trash`. With \(g_0 = 0\), tick \(k\) computes

\[
s_k = 1 + g_{k-1}, \qquad g_k = -s_k, \qquad k = 1, 2, \ldots
\]

This recurrence alternates between \(s = 1\), \(g = -1\) and \(s = 0\), \(g = 0\); it does not converge to the instantaneous solution \(s = 1/2\), \(g = -1/2\).

### 4. Run

`run` steps the two-phase system and returns `Sum.total`, `Gain.output` and `Trash.last` after every tick. `print_result` prints them and the figure path; `main` first prints the C1 violation of the literal system.

## Result

What was run: the default 10-tick run, no random seed:

```bash
uv run python -m examples.xcos_loop_resolving.xcos_loop_resolving
```

![Xcos phase-scheduled loop ticks](../assets/examples/xcos_loop_resolving/xcos_loop_resolving.svg#only-light)
![Xcos phase-scheduled loop ticks](../assets/examples/xcos_loop_resolving/xcos_loop_resolving-dark.svg#only-dark)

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
tick 6: sum=0.0, gain=-0.0, trash=-0.0
tick 7: sum=1.0, gain=-1.0, trash=-1.0
tick 8: sum=0.0, gain=-0.0, trash=-0.0
tick 9: sum=1.0, gain=-1.0, trash=-1.0
tick 10: sum=0.0, gain=-0.0, trash=-0.0
figure = docs/assets/examples/xcos_loop_resolving/xcos_loop_resolving.svg
```

The literal phase fails C1 with the cycle listed. The two-phase system compiles and follows the delayed recurrence: the sum alternates between \(1\) and \(0\), and the gain output between \(-1\) and \(0\). The `-0.0` entries are the floating-point product `-1.0 * 0.0`. Only the Regelum systems were run for this page; the Xcos diagrams are shown as screenshots.

## Run it

```bash
uv run python -m examples.xcos_loop_resolving.xcos_loop_resolving
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--steps` | `10` | Number of ticks. |
| `--output-dir` | `docs/assets/examples/xcos_loop_resolving` | Where the result figure, the structure graph and the animation are written. |

The default run regenerates `xcos_loop_resolving.svg`, `xcos_loop_resolving_graph.svg` and `xcos_loop_resolving.gif`, each with a dark twin, under the output directory. The two Scilab screenshots are static PNG files.

## Source code

??? example "examples/xcos_loop_resolving/xcos_loop_resolving.py"

    ```python
    --8<-- "examples/xcos_loop_resolving/xcos_loop_resolving.py"
    ```
