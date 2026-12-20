from __future__ import annotations

import inspect
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from typing import Annotated, Any, Iterator, cast, get_args, get_origin

import z3

from regelum.core._base import (
    _MISSING,
    SYSTEM_CLOCK,
    SYSTEM_OUTPUTS,
    BaseTimeStep,
    BinaryExpr,
    BoundVarPort,
    CompileIssue,
    CompileReport,
    Connection,
    ConstExpr,
    EffectiveTransition,
    Expr,
    Guard,
    Node,
    NodeInputs,
    NodeRef,
    NodeState,
    Phase,
    PhaseRef,
    StateSnapshot,
    TerminateTarget,
    Transition,
    UnaryExpr,
    VarExpr,
    VarPort,
    VarSource,
    Z3Context,
    _callable_globals,
    _class_output_paths,
    _evaluate_guard,
    _gcd_fraction,
    _is_enum_type,
    _node_input_path,
    _node_output_path,
    _normalize_output_path,
    _resolve_annotations,
    _resolve_class_annotations,
    _resolve_lazy_source,
    _signature,
    _source_path,
    _z3_variable_for_type,
    terminate,
)


@dataclass
class CheckResult:
    issues: list[CompileIssue] = field(default_factory=list)
    not_verified: list[CompileIssue] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.issues:
            return "failed"
        if self.not_verified:
            return "not_verified"
        return "verified"

    def add_not_verified(self, location: str, message: str) -> None:
        issue = CompileIssue(location=location, message=message)
        if issue not in self.not_verified:
            self.not_verified.append(issue)


def compile_nodes(
    nodes: Iterable[Node],
    connections: Iterable[Connection] = (),
) -> CompileReport:
    node_tuple = tuple(nodes)
    issues: list[CompileIssue] = []
    connection_map = _connection_map(connections)
    output_paths: list[str] = [
        _node_output_path(node, output)
        for node in node_tuple
        for output in node.__class__._outputs.values()
    ]
    state_vars_without_initial = tuple(
        sorted(
            _node_output_path(node, output)
            for node in node_tuple
            for output in node.__class__._outputs.values()
            if output.initial is _MISSING
        )
    )
    output_set = set(output_paths)
    class_output_paths = _class_output_paths(node_tuple)
    inputs: dict[str, str] = {}

    duplicate_state_vars = {path for path in output_set if output_paths.count(path) > 1}
    for path in sorted(duplicate_state_vars):
        issues.append(
            CompileIssue(
                location=path,
                message="state path is declared more than once",
            )
        )

    node_ids = [node.node_id for node in node_tuple]
    for node_id in sorted({node_id for node_id in set(node_ids) if node_ids.count(node_id) > 1}):
        issues.append(
            CompileIssue(
                location=node_id,
                message="node name is declared more than once",
            )
        )

    for node in node_tuple:
        if node.__class__._input_declaration_error is not None:
            issues.append(
                CompileIssue(
                    location=f"{node.__class__.__name__}.update",
                    message=node.__class__._input_declaration_error,
                )
            )
        for output in node.__class__._outputs.values():
            if output.initial is _MISSING:
                continue
            try:
                output.initial_value(node)
            except Exception as exc:
                issues.append(
                    CompileIssue(
                        location=_node_output_path(node, output),
                        message=f"state variable initial value failed: {exc}",
                    )
                )

    for node in node_tuple:
        for name, input_port in node.__class__._inputs.items():
            location = _node_input_path(node, input_port)
            source_ref = connection_map.get(location, input_port.source)
            if source_ref is None:
                issues.append(
                    CompileIssue(
                        location=location,
                        message="input source is not connected",
                    )
                )
                continue
            try:
                resolved_source_ref = _resolve_lazy_source(source_ref)
                source = _source_path(source_ref)
            except Exception as exc:
                issues.append(
                    CompileIssue(
                        location=location,
                        message=f"cannot resolve input source: {exc}",
                    )
                )
                continue
            inputs[location] = source
            candidates = class_output_paths.get(source, ())
            is_class_level_output_ref = isinstance(resolved_source_ref, VarPort)
            if len(candidates) > 1 and (is_class_level_output_ref or source not in output_set):
                issues.append(
                    CompileIssue(
                        location=location,
                        message=(
                            f"ambiguous input source {source!r}; "
                            f"candidates are {tuple(candidates)}; "
                            "use instance connection via port(...).connect(...)"
                        ),
                    )
                )
            elif source not in output_set and source not in SYSTEM_OUTPUTS:
                issues.append(
                    CompileIssue(
                        location=location,
                        message=f"unknown input source {source!r}",
                    )
                )

    return CompileReport(
        nodes=tuple(node.node_id for node in node_tuple),
        inputs=inputs,
        state_vars=tuple(sorted(output_set)),
        issues=tuple(issues),
        warnings=(),
        state_vars_without_initial=state_vars_without_initial,
    )


def _required_initial_issues(
    required_initial_state_vars: dict[str, tuple[str, ...]],
) -> list[CompileIssue]:
    return [
        CompileIssue(
            location=source_path,
            message=(
                f"state variable {source_path!r} has no initial value and is read "
                f"before it is written by {readers}; declare an initial value with "
                "rg.var(init=...) or pass initial_state"
            ),
        )
        for source_path, readers in required_initial_state_vars.items()
    ]


def _check_phase_graph_completeness(
    phases: tuple[Phase, ...],
    phase_nodes: tuple[Node, ...],
    connection_map: dict[str, VarSource[Any]],
) -> list[CompileIssue]:
    covered_node_ids = {node.node_id for node in phase_nodes}
    issues: list[CompileIssue] = []

    for node in phase_nodes:
        for input_port in node.__class__._inputs.values():
            location = _node_input_path(node, input_port)
            source_ref = connection_map.get(location, input_port.source)
            if source_ref is None:
                continue
            _append_missing_bound_source_issue(
                issues,
                location,
                source_ref,
                covered_node_ids,
            )

    for phase in phases:
        for transition in phase.transitions:
            for source_ref in _guard_sources(transition.predicate):
                _append_missing_bound_source_issue(
                    issues,
                    f"{phase.name}.{transition.name}",
                    source_ref,
                    covered_node_ids,
                )
    return issues


def _append_missing_bound_source_issue(
    issues: list[CompileIssue],
    location: str,
    source_ref: VarSource[Any],
    covered_node_ids: set[str],
) -> None:
    try:
        resolved_source_ref = _resolve_lazy_source(source_ref)
    except Exception:
        return
    if not isinstance(resolved_source_ref, BoundVarPort):
        return
    source_node = resolved_source_ref.node
    if source_node.node_id in covered_node_ids:
        return
    issues.append(
        CompileIssue(
            location=location,
            message=(
                "incomplete phase graph: "
                f"{location} reads {resolved_source_ref.path}, but node "
                f"{source_node.node_id} is not assigned to any phase"
            ),
        )
    )


def _guard_sources(guard: Guard) -> tuple[VarSource[Any], ...]:
    if isinstance(guard, VarExpr):
        var_source = cast(VarSource[Any] | None, guard.__dict__.get("var_source"))
        if var_source is not None:
            return (var_source,)
    if isinstance(guard, UnaryExpr):
        return _guard_sources(guard.operand)
    if isinstance(guard, BinaryExpr):
        return (*_guard_sources(guard.left), *_guard_sources(guard.right))
    return ()


def _check_transition_structure(phase: Phase) -> tuple[list[CompileIssue], list[CompileIssue]]:
    issues: list[CompileIssue] = []
    warnings: list[CompileIssue] = []
    transitions = phase.transitions
    if not transitions:
        return issues, warnings

    goto_transitions = [transition for transition in transitions if transition.kind == "goto"]
    if goto_transitions:
        if len(transitions) != 1:
            issues.append(
                CompileIssue(
                    location=phase.name,
                    message="Goto transitions cannot be mixed with If/ElseIf/Else chains",
                )
            )
        return issues, warnings

    has_open_chain = False
    chain_closed = False
    last_else_name: str | None = None
    for transition in transitions:
        if last_else_name is not None and transition.kind == "if":
            warnings.append(
                CompileIssue(
                    location=f"{phase.name}.{transition.name}",
                    message=(
                        f"transition follows Else {last_else_name!r}; "
                        "move it before Else or split the control flow into another phase"
                    ),
                )
            )
        if transition.kind == "if":
            has_open_chain = True
            chain_closed = False
            last_else_name = None
        elif transition.kind == "elseif":
            if not has_open_chain:
                issues.append(
                    CompileIssue(
                        location=f"{phase.name}.{transition.name}",
                        message="ElseIf must follow If or ElseIf",
                    )
                )
            elif chain_closed:
                issues.append(
                    CompileIssue(
                        location=f"{phase.name}.{transition.name}",
                        message="ElseIf must follow If or ElseIf",
                    )
                )
        elif transition.kind == "else":
            if not has_open_chain:
                issues.append(
                    CompileIssue(
                        location=f"{phase.name}.{transition.name}",
                        message="Else must follow If or ElseIf",
                    )
                )
            elif chain_closed:
                issues.append(
                    CompileIssue(
                        location=f"{phase.name}.{transition.name}",
                        message="Else must follow If or ElseIf",
                    )
                )
            chain_closed = True
            last_else_name = transition.name
    return issues, warnings


def _effective_transitions(phase: Phase) -> tuple[EffectiveTransition, ...]:
    return _effective_transition_list(phase.transitions)


def _effective_transition_list(
    transitions: tuple[Transition, ...],
) -> tuple[EffectiveTransition, ...]:
    if len(transitions) == 1:
        transition = transitions[0]
        if transition.kind == "goto":
            return (
                EffectiveTransition(
                    predicate=ConstExpr(True),
                    target=transition.target,
                    name=transition.name,
                    kind=transition.kind,
                ),
            )

    effective: list[EffectiveTransition] = []
    previous_in_chain: list[Guard] = []
    chain_closed = False
    has_open_chain = False
    for transition in transitions:
        if transition.kind == "goto":
            return (
                EffectiveTransition(
                    predicate=ConstExpr(True),
                    target=transition.target,
                    name=transition.name,
                    kind=transition.kind,
                ),
            )
        if transition.kind == "if":
            previous_in_chain = []
            chain_closed = False
            has_open_chain = True
            predicate = transition.predicate
            previous_in_chain.append(transition.predicate)
        elif transition.kind == "elseif" and has_open_chain and not chain_closed:
            predicate = _guard_after_previous_failed(
                transition.predicate,
                tuple(previous_in_chain),
            )
            previous_in_chain.append(transition.predicate)
        elif transition.kind == "else" and has_open_chain and not chain_closed:
            predicate = _all_previous_guards_failed(tuple(previous_in_chain))
            chain_closed = True
        else:
            predicate = transition.predicate

        effective.append(
            EffectiveTransition(
                predicate=predicate,
                target=transition.target,
                name=transition.name,
                callable_name=_callable_guard_name(transition.predicate),
                kind=transition.kind,
            )
        )
    return tuple(effective)


def _callable_guard_name(predicate: Guard) -> str | None:
    if isinstance(predicate, Expr):
        return None
    return getattr(predicate, "__name__", type(predicate).__name__)


def _guard_after_previous_failed(predicate: Guard, previous: tuple[Guard, ...]) -> Guard:
    if isinstance(predicate, Expr) and all(isinstance(guard, Expr) for guard in previous):
        return _all_previous_exprs_failed(cast(tuple[Expr, ...], previous)) & predicate

    def guard(state: StateSnapshot) -> bool:
        return all(
            not _evaluate_guard(previous_guard, state) for previous_guard in previous
        ) and _evaluate_guard(predicate, state)

    return guard


def _all_previous_guards_failed(previous: tuple[Guard, ...]) -> Guard:
    if all(isinstance(guard, Expr) for guard in previous):
        return _all_previous_exprs_failed(cast(tuple[Expr, ...], previous))

    def guard(state: StateSnapshot) -> bool:
        return all(not _evaluate_guard(previous_guard, state) for previous_guard in previous)

    return guard


def _all_previous_exprs_failed(previous: tuple[Expr, ...]) -> Expr:
    if not previous:
        return ConstExpr(True)
    expr = previous[0]
    for guard in previous[1:]:
        expr = expr | guard
    return ~expr


def _check_phase_guard_references(
    phase: Phase,
    outputs_by_path: dict[str, str],
    class_output_paths: dict[str, tuple[str, ...]],
) -> list[CompileIssue]:
    issues: list[CompileIssue] = []
    for transition in phase.transitions:
        if not isinstance(transition.predicate, Expr):
            continue
        for variable in sorted(transition.predicate.variables):
            try:
                _resolve_guard_variable_path(
                    variable,
                    outputs_by_path,
                    class_output_paths,
                )
            except ValueError as exc:
                issues.append(
                    CompileIssue(
                        location=f"{phase.name}.{transition.name}",
                        message=str(exc),
                    )
                )
                continue
    return issues


def _resolve_guard_variable_path(
    variable: str,
    outputs_by_path: dict[str, str],
    class_output_paths: dict[str, tuple[str, ...]],
) -> str:
    variable = _normalize_output_path(variable)
    if variable in SYSTEM_OUTPUTS:
        return variable
    try:
        return outputs_by_path[variable]
    except KeyError:
        candidates = class_output_paths.get(variable, ())
        if len(candidates) > 1:
            raise ValueError(
                f"ambiguous guard variable {variable!r}; "
                f"candidates are {tuple(candidates)}; use instance state reference"
            )
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(f"unknown guard variable {variable!r}")


def _run_requires_inputs(node: Node) -> bool:
    try:
        signature = _signature(node.update)
    except (TypeError, ValueError):
        return True
    state_parameter_names = set(node.__class__._update_state_parameter_names)
    return any(
        name not in state_parameter_names
        and parameter.default is inspect.Parameter.empty
        and parameter.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
        for name, parameter in signature.parameters.items()
    )


def _connection_map(
    connections: Iterable[Connection],
) -> dict[str, VarSource[Any]]:
    return {connection.input.path: connection.source for connection in connections}


def _node_connections(nodes: Iterable[Node]) -> tuple[Connection, ...]:
    return tuple(connection for node in nodes for connection in node._connections.values())


def _nodes_from_phases(phases: tuple[Phase, ...]) -> tuple[Node, ...]:
    nodes: list[Node] = []
    seen: set[int] = set()
    for phase in phases:
        for node in phase.nodes:
            for expanded_node in _expand_phase_node(node):
                identity = id(expanded_node)
                if identity in seen:
                    continue
                nodes.append(expanded_node)
                seen.add(identity)
    return tuple(nodes)


def _expand_phase_node(node: Node) -> tuple[Node, ...]:
    if _is_ode_system(node):
        return (node, *_ode_system_nodes(node))
    return (node,)


def _is_ode_system(node: Node) -> bool:
    return bool(getattr(node, "_is_ode_system", False))


def _ode_system_dt(node: Node) -> Fraction:
    return cast(Any, node).dt


def _ode_system_nodes(node: Node) -> tuple[Any, ...]:
    return tuple(cast(Any, node).nodes)


def _is_continuous_phase(phase: Phase) -> bool:
    return bool(phase.nodes) and all(_is_ode_system(node) for node in phase.nodes)


def _is_discrete_phase(phase: Phase) -> bool:
    return all(not _is_ode_system(node) for node in phase.nodes)


def _check_phase_kinds(phases: tuple[Phase, ...]) -> list[CompileIssue]:
    issues: list[CompileIssue] = []
    for phase in phases:
        if _is_continuous_phase(phase) or _is_discrete_phase(phase):
            continue
        issues.append(
            CompileIssue(
                location=phase.name,
                message="phase cannot mix ODESystem nodes with ordinary nodes",
            )
        )
    return issues


def _check_cross_ode_system_coupling(
    phases: tuple[Phase, ...],
    inputs: dict[str, str],
) -> list[CompileIssue]:
    issues: list[CompileIssue] = []
    for phase in phases:
        if not _is_continuous_phase(phase) or len(phase.nodes) < 2:
            continue
        ode_system_by_node_id: dict[str, str] = {}
        for ode_system in phase.nodes:
            for ode_node in _ode_system_nodes(ode_system):
                ode_system_by_node_id[ode_node.node_id] = ode_system.node_id
        for ode_system in phase.nodes:
            ode_system_id = ode_system.node_id
            for ode_node in _ode_system_nodes(ode_system):
                for input_port in ode_node.__class__._inputs.values():
                    input_path = _node_input_path(ode_node, input_port)
                    source_path = inputs.get(input_path)
                    if source_path is None:
                        continue
                    source_node_id = source_path.split(".", maxsplit=1)[0]
                    source_system_id = ode_system_by_node_id.get(source_node_id)
                    if source_system_id is None or source_system_id == ode_system_id:
                        continue
                    issues.append(
                        CompileIssue(
                            location=input_path,
                            message=(
                                "continuous phase contains coupled ODESystem nodes: "
                                f"{input_path} reads {source_path} across ODESystem "
                                f"boundary {source_system_id!r} -> {ode_system_id!r}. "
                                "Put continuously coupled ODENodes into the same ODESystem."
                            ),
                        )
                    )
    return issues


def _check_continuous_phase_contract(
    phases: tuple[Phase, ...],
    nodes: tuple[Node, ...],
    *,
    initial_phase: str,
    max_phase_steps: int,
) -> CheckResult:
    result = CheckResult()
    continuous_phases = {phase.name for phase in phases if _is_continuous_phase(phase)}
    if not continuous_phases:
        return result
    if len(continuous_phases) != 1:
        return result
    phase_map = {phase.name: phase for phase in phases}
    if initial_phase not in phase_map:
        result.add_not_verified(
            "phases",
            "continuous phase contract not verified: initial phase is not declared",
        )
        return result

    output_types = _output_types(nodes)
    output_types[f"{SYSTEM_CLOCK}.tick"] = int
    output_types[f"{SYSTEM_CLOCK}.time"] = float
    domains = _finite_domains_by_path(nodes)
    guard_vars = _phase_guard_variables(phases)
    initial_bindings: dict[str, Any] = {}
    initial_constraints: list[z3.BoolRef] = []

    stack: list[tuple[str, int, int, dict[str, Any], list[z3.BoolRef], tuple[str, ...]]] = [
        (initial_phase, 0, 0, initial_bindings, initial_constraints, ())
    ]
    while stack:
        phase_name, depth, continuous_count, bindings, constraints, path = stack.pop()
        if depth >= max_phase_steps:
            result.add_not_verified(
                "phases",
                "continuous phase contract not verified: path exploration budget "
                f"max_phase_steps={max_phase_steps} exhausted",
            )
            continue
        phase = phase_map[phase_name]
        next_count = continuous_count + int(phase.name in continuous_phases)
        next_path = (*path, phase.name)
        if next_count > 1:
            try:
                violation, unknown = _continuous_contract_issue(
                    "path can reach a continuous phase more than once",
                    next_path,
                    output_types,
                    domains,
                    bindings,
                    constraints,
                )
            except Exception as exc:
                result.add_not_verified(
                    " -> ".join(next_path),
                    f"continuous phase contract not verified: check failed: {exc}",
                )
                continue
            if violation is not None:
                result.issues.append(violation)
                return result
            if unknown is not None:
                result.add_not_verified(unknown.location, unknown.message)
            continue

        phase_bindings = dict(bindings)
        phase_constraints = list(constraints)
        try:
            _havoc_phase_writes(
                phase,
                depth=depth,
                relevant_vars=guard_vars,
                output_types=output_types,
                domains=domains,
                bindings=phase_bindings,
                constraints=phase_constraints,
            )
        except Exception as exc:
            result.add_not_verified(
                phase.name,
                f"continuous phase contract not verified: check failed: {exc}",
            )
            return result

        for transition in _effective_transitions(phase):
            if not isinstance(transition.predicate, Expr):
                result.add_not_verified(
                    f"{phase.name}.{transition.name}",
                    "continuous phase contract not verified: cannot be proven with "
                    "non-symbolic transition guards",
                )
                return result
            target = _phase_ref_name(transition.target)
            transition_bindings = dict(phase_bindings)
            transition_constraints = list(phase_constraints)
            try:
                predicate = _z3_guard_for_transition(
                    transition,
                    output_types=output_types,
                    domains=domains,
                    bindings=transition_bindings,
                    constraints=transition_constraints,
                )
            except Exception as exc:
                result.add_not_verified(
                    f"{phase.name}.{transition.name}",
                    f"continuous phase contract not verified: check failed: {exc}",
                )
                return result
            transition_constraints.append(predicate)
            try:
                constraint_status = _z3_constraints_status(transition_constraints)
            except Exception as exc:
                result.add_not_verified(
                    f"{phase.name}.{transition.name}",
                    f"continuous phase contract not verified: check failed: {exc}",
                )
                continue
            if constraint_status == "unknown":
                result.add_not_verified(
                    f"{phase.name}.{transition.name}",
                    "continuous phase contract not verified: solver UNKNOWN",
                )
                continue
            if constraint_status != "sat":
                continue
            if target is None:
                if next_count != 1:
                    try:
                        violation, unknown = _continuous_contract_issue(
                            "path can terminate without reaching a continuous phase",
                            next_path,
                            output_types,
                            domains,
                            transition_bindings,
                            transition_constraints,
                        )
                    except Exception as exc:
                        result.add_not_verified(
                            " -> ".join(next_path),
                            f"continuous phase contract not verified: check failed: {exc}",
                        )
                        continue
                    if violation is not None:
                        result.issues.append(violation)
                        return result
                    if unknown is not None:
                        result.add_not_verified(unknown.location, unknown.message)
                continue
            if target in phase_map:
                stack.append(
                    (
                        target,
                        depth + 1,
                        next_count,
                        transition_bindings,
                        transition_constraints,
                        next_path,
                    )
                )
    return result


def _havoc_phase_writes(
    phase: Phase,
    *,
    depth: int,
    relevant_vars: frozenset[str],
    output_types: dict[str, type[Any]],
    domains: dict[str, tuple[Any, ...]],
    bindings: dict[str, Any],
    constraints: list[z3.BoolRef],
) -> None:
    for path, _port in _phase_state_writes(phase):
        if path not in relevant_vars:
            continue
        output_type = output_types.get(path)
        if output_type is None:
            continue
        bindings[path] = _z3_variable_for_type(output_type, f"phase::{depth}::{phase.name}::{path}")
        ctx = Z3Context(output_types, domains=domains, bindings=bindings)
        constraints.extend(ctx.domain_constraints((path,)))


def _phase_state_writes(phase: Phase) -> Iterable[tuple[str, VarPort[Any]]]:
    for node in phase.nodes:
        for expanded_node in _expand_phase_node(node):
            yield from _node_ref_outputs(expanded_node)


def _phase_guard_variables(phases: tuple[Phase, ...]) -> frozenset[str]:
    variables: set[str] = set()
    for phase in phases:
        for transition in _effective_transitions(phase):
            if isinstance(transition.predicate, Expr):
                variables.update(transition.predicate.variables)
    return frozenset(variables)


def _z3_guard_for_transition(
    transition: EffectiveTransition,
    *,
    output_types: dict[str, type[Any]],
    domains: dict[str, tuple[Any, ...]],
    bindings: dict[str, Any],
    constraints: list[z3.BoolRef],
) -> z3.BoolRef:
    predicate = cast(Expr, transition.predicate)
    ctx = Z3Context(output_types, domains=domains, bindings=bindings)
    result = predicate.to_z3(ctx)
    bindings.update(ctx.variables)
    constraints.extend(ctx.domain_constraints(predicate.variables))
    if z3.is_bool(result):
        return result
    raise TypeError("transition guard did not compile to a z3 Bool expression")


def _z3_constraints_status(constraints: list[z3.BoolRef]) -> str:
    solver = z3.Solver()
    solver.add(*constraints)
    outcome = solver.check()
    if outcome == z3.sat:
        return "sat"
    if outcome == z3.unsat:
        return "unsat"
    return "unknown"


def _continuous_contract_issue(
    message: str,
    path: tuple[str, ...],
    output_types: dict[str, type[Any]],
    domains: dict[str, tuple[Any, ...]],
    bindings: dict[str, Any],
    constraints: list[z3.BoolRef],
) -> tuple[CompileIssue | None, CompileIssue | None]:
    solver = z3.Solver()
    solver.add(*constraints)
    outcome = solver.check()
    location = " -> ".join(path)
    if outcome == z3.unknown:
        reason = getattr(solver, "reason_unknown", lambda: "unknown")()
        return (
            None,
            CompileIssue(
                location=location,
                message=(
                    "continuous phase contract not verified: solver UNKNOWN "
                    f"while checking {message!r} ({reason})"
                ),
            ),
        )
    if outcome != z3.sat:
        return None, None
    ctx = Z3Context(output_types, domains=domains, bindings=bindings)
    return (
        CompileIssue(
            location=location,
            message=(
                f"continuous phase contract violation: {message}; "
                f"witness={_model_snapshot(solver.model(), ctx, limit=16)}"
            ),
        ),
        None,
    )


def _check_clock_name_is_reserved(nodes: tuple[Node, ...]) -> list[CompileIssue]:
    return [
        CompileIssue(
            location=node.node_id,
            message="Clock is a reserved system source name",
        )
        for node in nodes
        if node.node_id == SYSTEM_CLOCK
    ]


def _schedule_warnings(
    *,
    base_dt: Fraction,
    requested_base_dt: BaseTimeStep,
    continuous: bool,
    explicit_dts: tuple[Fraction, ...],
    has_nodes_without_dt: bool,
) -> list[CompileIssue]:
    warnings: list[CompileIssue] = []
    if requested_base_dt == "auto" and base_dt != Fraction(1, 1) and has_nodes_without_dt:
        warnings.append(
            CompileIssue(
                location="base_dt",
                message=(
                    f"nodes without dt run every base_dt={base_dt}; set dt explicitly "
                    "to keep the previous schedule"
                ),
            )
        )
        return warnings
    if continuous or not explicit_dts:
        return warnings
    # base_dt="auto" resolves to the GCD of the explicit node dt values, so only
    # an explicit base_dt can be finer than that GCD and create idle ticks.
    common = _gcd_fraction(explicit_dts)
    if requested_base_dt == "auto" or common <= base_dt:
        return warnings
    message = (
        f"explicit base_dt={base_dt} creates idle ticks because all explicit node dt "
        f'values are multiples of {common}. Set base_dt={common!s} (or base_dt="auto") '
        "if this is not intentional."
    )
    warnings.append(CompileIssue(location="base_dt", message=message))
    return warnings


def _ode_system_dt_warnings(
    nodes: tuple[Node, ...],
    *,
    base_dt: Fraction,
) -> list[CompileIssue]:
    warnings: list[CompileIssue] = []
    for node in nodes:
        if not _is_ode_system(node):
            continue
        ode_dt = _ode_system_dt(node)
        if ode_dt == base_dt:
            continue
        warnings.append(
            CompileIssue(
                location=node.node_id,
                message=(
                    f"ODESystem.dt={ode_dt} differs from base_dt={base_dt}; "
                    "ODESystem.dt only contributes to the time grid; the continuous "
                    f"phase integrates over base_dt={base_dt} every tick"
                ),
            )
        )
    return warnings


def _phase_ref_name(phase_ref: PhaseRef) -> str | None:
    if phase_ref is None or phase_ref is terminate:
        return None
    if isinstance(phase_ref, Phase):
        return phase_ref.name
    if isinstance(phase_ref, TerminateTarget):
        return None
    return phase_ref


def _phase_dependency_edges(
    phase_node_ids: tuple[str, ...],
    inputs: dict[str, str],
) -> list[tuple[str, str]]:
    active = set(phase_node_ids)
    edges: set[tuple[str, str]] = set()
    for target_node in active:
        prefix = f"{target_node}."
        for input_path, source_path in inputs.items():
            if not input_path.startswith(prefix):
                continue
            source_node = source_path.split(".", maxsplit=1)[0]
            if source_node in active and source_node != target_node:
                edges.add((source_node, target_node))
    return sorted(edges)


def _node_ref_outputs(node_ref: NodeRef) -> Iterable[tuple[str, VarPort[Any]]]:
    for output in node_ref.__class__._outputs.values():
        yield _node_output_path(node_ref, output), output


def _has_cycle(nodes: list[str], edges: list[tuple[str, str]]) -> bool:
    return _topological_order(tuple(nodes), edges) is None


def _topological_order(
    nodes: tuple[str, ...],
    edges: list[tuple[str, str]],
) -> tuple[str, ...] | None:
    node_set = set(nodes)
    order_index = {node: index for index, node in enumerate(nodes)}
    adjacency: dict[str, list[str]] = {node: [] for node in nodes}
    indegree: dict[str, int] = {node: 0 for node in nodes}
    for source, target in edges:
        if source not in node_set or target not in node_set:
            continue
        adjacency.setdefault(source, []).append(target)
        indegree[target] = indegree.get(target, 0) + 1
    for targets in adjacency.values():
        targets.sort(key=order_index.__getitem__)

    queue = [node for node in nodes if indegree.get(node, 0) == 0]
    schedule: list[str] = []
    while queue:
        node = queue.pop(0)
        schedule.append(node)
        for target in adjacency.get(node, []):
            indegree[target] -= 1
            if indegree[target] == 0:
                queue.append(target)
                queue.sort(key=order_index.__getitem__)
    if len(schedule) != len(nodes):
        return None
    return tuple(schedule)


def _check_c2star_checks(
    phases: tuple[Phase, ...],
    nodes: tuple[Node, ...],
    *,
    depth: int | None,
    max_depth: int,
) -> list[tuple[str, CheckResult]]:
    """Certify bounded residence in every cyclic phase SCC under F_max.

    Only UNSAT certifies termination. SAT at the finite stopping bound, SAT
    below it or without a bound, UNKNOWN, and unsupported encodings are
    reported as not verified. Depths count transitions, not cycle traversals.
    """
    for name, value in (("depth", depth), ("max_depth", max_depth)):
        if value is None and name == "depth":
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"C2* {name} must be a positive integer")
    phase_map = {phase.name: phase for phase in phases}
    output_types = _output_types(nodes)
    domains = _finite_domains_by_path(nodes)
    results: list[tuple[str, CheckResult]] = []
    for component in _cyclic_sccs(list(phase_map), _phase_transition_edges(phases)):
        location = "SCC {" + ", ".join(component) + "}"
        try:
            result = _check_scc_paths(
                component,
                phase_map,
                output_types,
                domains,
                depth=depth,
                max_depth=max_depth,
            )
        except (KeyError, TypeError, ValueError, z3.Z3Exception) as exc:
            result = CheckResult()
            result.add_not_verified(
                location,
                f"C2* not verified: unsupported symbolic encoding ({exc})",
            )
        check_name = "C2*:{" + ", ".join(component) + "}"
        results.append((check_name, result))
    return results


def _check_c2star(
    phases: tuple[Phase, ...],
    nodes: tuple[Node, ...],
    *,
    depth: int | None,
    max_depth: int,
) -> list[CompileIssue]:
    """Compatibility wrapper returning both failed and not-verified entries."""
    return [
        issue
        for _, result in _check_c2star_checks(
            phases,
            nodes,
            depth=depth,
            max_depth=max_depth,
        )
        for issue in (*result.issues, *result.not_verified)
    ]


def _phase_transition_edges(phases: tuple[Phase, ...]) -> list[tuple[str, str]]:
    return sorted(
        (phase.name, target)
        for phase in phases
        for transition in _effective_transitions(phase)
        for target in (_phase_ref_name(transition.target),)
        if target is not None
    )


def _check_phase_reachability(
    phases: tuple[Phase, ...],
    initial_phase: str,
) -> list[CompileIssue]:
    phase_names = {phase.name for phase in phases}
    if initial_phase not in phase_names:
        return []
    adjacency: dict[str, list[str]] = {phase.name: [] for phase in phases}
    for source, target in _phase_transition_edges(phases):
        if target in phase_names:
            adjacency[source].append(target)

    reachable: set[str] = set()
    stack = [initial_phase]
    while stack:
        phase_name = stack.pop()
        if phase_name in reachable:
            continue
        reachable.add(phase_name)
        stack.extend(adjacency.get(phase_name, ()))

    return [
        CompileIssue(
            location=phase.name,
            message=f"phase is unreachable from initial phase {initial_phase!r}",
        )
        for phase in phases
        if phase.name not in reachable
    ]


def _cyclic_sccs(
    nodes: list[str],
    edges: list[tuple[str, str]],
) -> tuple[tuple[str, ...], ...]:
    """Iterative Kosaraju traversal; include singleton self-loops only."""
    adjacency: dict[str, list[str]] = {node: [] for node in nodes}
    reverse: dict[str, list[str]] = {node: [] for node in nodes}
    edge_set = set(edges)
    for source, target in edges:
        if source in adjacency and target in adjacency:
            adjacency[source].append(target)
            reverse[target].append(source)
    seen: set[str] = set()
    order: list[str] = []
    for root in nodes:
        if root in seen:
            continue
        seen.add(root)
        stack = [(root, iter(adjacency[root]))]
        while stack:
            node, targets = stack[-1]
            target = next(targets, None)
            if target is None:
                order.append(node)
                stack.pop()
            elif target not in seen:
                seen.add(target)
                stack.append((target, iter(adjacency[target])))
    seen.clear()
    components = []
    for root in reversed(order):
        if root in seen:
            continue
        seen.add(root)
        pending = [root]
        component = []
        while pending:
            node = pending.pop()
            component.append(node)
            for target in reverse[node]:
                if target not in seen:
                    seen.add(target)
                    pending.append(target)
        if len(component) > 1 or (root, root) in edge_set:
            components.append(tuple(sorted(component)))
    return tuple(sorted(components))


def _check_scc_paths(
    component: tuple[str, ...],
    phases: dict[str, Phase],
    output_types: dict[str, type[Any]],
    domains: dict[str, tuple[Any, ...]],
    *,
    depth: int | None,
    max_depth: int,
) -> CheckResult:
    location = "SCC {" + ", ".join(component) + "}"
    result = CheckResult()
    internal = [
        (source, _phase_ref_name(t.target), t.predicate)
        for source in component
        for t in _effective_transitions(phases[source])
        if _phase_ref_name(t.target) in component
    ]
    if any(not isinstance(guard, Expr) for _, _, guard in internal):
        result.add_not_verified(
            location,
            "C2* not verified: cannot check non-symbolic internal guards",
        )
        return result
    guards = [(source, target, cast(Expr, guard)) for source, target, guard in internal]
    guard_vars = frozenset().union(*(g.variables for _, _, g in guards))
    writes = {
        name: frozenset(path for node in phases[name].nodes for path, _ in _node_ref_outputs(node))
        & guard_vars
        for name in component
    }
    relevant = frozenset().union(*writes.values())
    bound: int | None = len(component)
    for path in relevant:
        if path not in domains:
            bound = None
            break
        bound *= len(domains[path])
    limit = min(max_depth, depth if depth is not None else max_depth)
    if bound is not None:
        limit = min(limit, max(1, bound))
    solver = z3.Solver()
    state = {
        path: _z3_variable_for_type(output_types[path], f"state::0::{path}")
        for path in sorted(guard_vars)
    }
    ctx = Z3Context(output_types, domains=domains, bindings=state)
    solver.add(*ctx.domain_constraints(guard_vars))
    phase_ids = {name: i for i, name in enumerate(component)}
    current = z3.Int("phase::0")
    solver.add(z3.Or(*(current == i for i in phase_ids.values())))
    for step in range(1, limit + 1):
        following = z3.Int(f"phase::{step}")
        post = {
            path: _z3_variable_for_type(output_types[path], f"state::{step}::{path}")
            if path in relevant
            else state[path]
            for path in sorted(guard_vars)
        }
        ctx = Z3Context(output_types, domains=domains, bindings=post)
        solver.add(*ctx.domain_constraints(relevant))
        branches = []
        for source in component:
            branches.append(
                z3.And(
                    current == phase_ids[source],
                    *(post[path] == state[path] for path in sorted(relevant - writes[source])),
                    z3.Or(
                        *(
                            z3.And(following == phase_ids[cast(str, target)], guard.to_z3(ctx))
                            for origin, target, guard in guards
                            if origin == source
                        )
                    ),
                )
            )
        solver.add(z3.Or(*branches))
        outcome = solver.check()
        if outcome == z3.unsat:
            return result
        if outcome == z3.unknown:
            result.add_not_verified(
                location,
                f"C2* not verified at depth {step}: solver UNKNOWN ({solver.reason_unknown()})",
            )
            return result
        state, current = post, following
    if bound is not None and limit >= bound:
        result.add_not_verified(
            location,
            f"C2*: path of length N_S={bound} exists in the declared-interface "
            "abstraction; termination not certified",
        )
    else:
        detail = (
            f"C2* not verified: SAT through depth {limit}; "
            "checking budget exhausted, termination unproved"
        )
        result.add_not_verified(location, detail)
    return result


def _check_c3_for_phase(
    phase: Phase,
    nodes: tuple[Node, ...],
    *,
    max_states: int = 4096,
) -> CheckResult:
    result = CheckResult()
    if not phase.transitions:
        return result
    effective_transitions = _effective_transitions(phase)
    if all(isinstance(transition.predicate, Expr) for transition in effective_transitions):
        return _check_c3_for_phase_with_z3(phase, nodes, effective_transitions)
    samples, unsampled_paths = _state_samples(nodes, max_states=max_states)
    if samples is None:
        result.add_not_verified(
            phase.name,
            f"C3 not verified: callable guards need a finite state sample, but the "
            f"product of finite state domains exceeds {max_states} states",
        )
        return result

    unsampled = frozenset((*unsampled_paths, *SYSTEM_OUTPUTS))
    has_symbolic = any(
        transition.callable_name is None and transition.kind in ("if", "elseif")
        for transition in effective_transitions
    )
    has_callable = any(transition.callable_name is not None for transition in effective_transitions)
    mixed_chain = has_symbolic and has_callable
    # One entry per transition; an Else/ElseIf guard that fails only because it
    # negates an earlier guard repeats that guard's reason and is not listed again.
    reported_transitions: set[str] = set()
    reported_reasons: set[str] = set()
    for values in samples:
        enabled: list[str] = []
        unevaluable = False
        chain_failed = False
        for transition in effective_transitions:
            if transition.kind == "if":
                chain_failed = False
            context = _guard_context(transition, mixed_chain)
            state = _SampledState(values, unsampled)
            reason: str | None = None
            try:
                enabled_flag = _evaluate_guard(transition.predicate, cast(StateSnapshot, state))
            except Exception as exc:
                reason = _unevaluable_guard_message(exc, unsampled, **context)
            else:
                unsafe_read = state.first_unsafe_read()
                if unsafe_read is not None:
                    reason = _guard_read_message(unsafe_read, unsampled, **context)
                elif enabled_flag:
                    enabled.append(transition.name)
            if reason is None:
                if transition.kind in ("if", "elseif"):
                    chain_failed = False
                continue
            unevaluable = True
            if transition.kind == "else" and chain_failed:
                continue
            if transition.kind in ("if", "elseif"):
                chain_failed = True
            if transition.name in reported_transitions or reason in reported_reasons:
                continue
            reported_transitions.add(transition.name)
            reported_reasons.add(reason)
            result.add_not_verified(f"{phase.name}.{transition.name}", reason)
        if unevaluable:
            continue
        if len(enabled) != 1:
            result.issues.append(
                CompileIssue(
                    location=phase.name,
                    message=(
                        "C3 violation: expected exactly one enabled transition, "
                        f"got {enabled or ['none']} at state {values}"
                    ),
                )
            )
            break
    return result


def _check_c3_for_phase_with_z3(
    phase: Phase,
    nodes: tuple[Node, ...],
    transitions: tuple[EffectiveTransition, ...],
) -> CheckResult:
    result = CheckResult()
    output_types = _output_types(nodes)
    output_types[f"{SYSTEM_CLOCK}.tick"] = int
    output_types[f"{SYSTEM_CLOCK}.time"] = float
    domains = _finite_domains_by_path(nodes)
    ctx = Z3Context(output_types, domains=domains)
    guard_vars = frozenset().union(
        *[cast(Expr, transition.predicate).variables for transition in transitions]
    )
    try:
        predicates = [cast(Expr, transition.predicate).to_z3(ctx) for transition in transitions]
        domain_constraints = ctx.domain_constraints(guard_vars)
    except Exception as exc:
        result.add_not_verified(
            phase.name,
            f"C3 not verified: symbolic encoding failed: {exc}",
        )
        return result

    try:
        for left_index, left in enumerate(predicates):
            for right_index, right in enumerate(predicates[left_index + 1 :], left_index + 1):
                solver = z3.Solver()
                solver.add(*domain_constraints)
                solver.add(left)
                solver.add(right)
                outcome = solver.check()
                if outcome == z3.sat:
                    left_transition = transitions[left_index]
                    right_transition = transitions[right_index]
                    result.issues.append(
                        CompileIssue(
                            location=phase.name,
                            message=(
                                "C3 violation: transitions "
                                f"{left_transition.name!r} and {right_transition.name!r} "
                                f"overlap at state {_model_snapshot(solver.model(), ctx)}"
                            ),
                        )
                    )
                    return result
                if outcome == z3.unknown:
                    left_transition = transitions[left_index]
                    right_transition = transitions[right_index]
                    result.add_not_verified(
                        phase.name,
                        "C3 not verified: solver UNKNOWN while checking overlap of "
                        f"{left_transition.name!r} and {right_transition.name!r} "
                        f"({solver.reason_unknown()})",
                    )

        solver = z3.Solver()
        solver.add(*domain_constraints)
        solver.add(z3.Not(z3.Or(*predicates)))
        outcome = solver.check()
        if outcome == z3.sat:
            result.issues.append(
                CompileIssue(
                    location=phase.name,
                    message=(
                        "C3 violation: no transition is enabled at state "
                        f"{_model_snapshot(solver.model(), ctx)}"
                    ),
                )
            )
        elif outcome == z3.unknown:
            result.add_not_verified(
                phase.name,
                "C3 not verified: solver UNKNOWN while checking guard coverage "
                f"({solver.reason_unknown()})",
            )
    except Exception as exc:
        result.add_not_verified(
            phase.name,
            f"C3 not verified: symbolic check failed: {exc}",
        )
    return result


def _model_snapshot(
    model: z3.ModelRef,
    ctx: Z3Context,
    *,
    limit: int | None = None,
) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    variables = ctx.variables | ctx.bindings
    for index, (path, variable) in enumerate(sorted(variables.items())):
        if limit is not None and index >= limit:
            snapshot["..."] = f"{len(variables) - limit} more"
            break
        value = model.eval(variable, model_completion=True)
        snapshot[path] = str(value)
    return snapshot


def _annotation_resolution_issue(
    node_cls: type[Node],
    field: str,
    annotation: Any,
    error: Exception,
) -> CompileIssue:
    return CompileIssue(
        location=f"{node_cls.__name__}.{field}",
        message=(
            f"type annotation {annotation!r} could not be resolved "
            f"({type(error).__name__}: {error})"
        ),
    )


def _namespace_annotation_issues(
    node_cls: type[Node],
    namespace_cls: type[NodeInputs] | type[NodeState] | None,
    globalns: dict[str, Any],
) -> list[CompileIssue]:
    if namespace_cls is None:
        return []
    _, errors = _resolve_class_annotations(
        namespace_cls,
        localns={node_cls.__name__: node_cls},
    )
    return [
        _annotation_resolution_issue(node_cls, name, annotation, error)
        for name, annotation, error in errors
    ]


def _method_annotation_issues(
    node_cls: type[Node],
    method: Any,
    method_name: str,
    globalns: dict[str, Any],
    localns: dict[str, Any],
) -> list[CompileIssue]:
    try:
        signature = _signature(method)
    except (TypeError, ValueError):
        return []
    annotations: dict[str, Any] = {}
    for name, parameter in signature.parameters.items():
        if name == "self" or parameter.annotation is inspect.Parameter.empty:
            continue
        annotations[f"{method_name}.{name}"] = parameter.annotation
    if signature.return_annotation is not inspect.Signature.empty:
        annotations[f"{method_name}.return"] = signature.return_annotation
    _, errors = _resolve_annotations(
        annotations,
        globalns=_callable_globals(method, globalns),
        localns=localns,
    )
    return [
        _annotation_resolution_issue(node_cls, field, annotation, error)
        for field, annotation, error in errors
    ]


def _update_annotation_localns(node_cls: type[Node]) -> dict[str, Any]:
    localns: dict[str, Any] = {node_cls.__name__: node_cls}
    input_namespace_name = node_cls._input_namespace_name
    input_namespace_cls = node_cls._input_namespace_cls
    if input_namespace_name is not None and input_namespace_cls is not None:
        localns[input_namespace_name] = input_namespace_cls
    state_namespace_name = node_cls._state_namespace_name
    state_namespace_cls = node_cls._state_namespace_cls
    if state_namespace_name is not None and state_namespace_cls is not None:
        localns[state_namespace_name] = state_namespace_cls
    if state_namespace_cls is not None:
        localns["State"] = state_namespace_cls
    return localns


def _dstate_annotation_localns(node_cls: type[Node]) -> dict[str, Any]:
    localns: dict[str, Any] = {node_cls.__name__: node_cls}
    input_namespace_cls = node_cls._input_namespace_cls
    if input_namespace_cls is not None:
        localns["Inputs"] = input_namespace_cls
        if node_cls._input_namespace_name is not None:
            localns[node_cls._input_namespace_name] = input_namespace_cls
    state_namespace_cls = node_cls._state_namespace_cls
    if state_namespace_cls is not None:
        localns["State"] = state_namespace_cls
        if node_cls._state_namespace_name is not None:
            localns[node_cls._state_namespace_name] = state_namespace_cls
    return localns


def _annotation_resolution_issues(nodes: tuple[Node, ...]) -> list[CompileIssue]:
    issues: list[CompileIssue] = []
    seen: set[type[Node]] = set()
    for node in nodes:
        node_cls = node.__class__
        if node_cls in seen:
            continue
        seen.add(node_cls)
        module = sys.modules.get(node_cls.__module__)
        globalns = vars(module) if module is not None else {}
        issues.extend(
            _namespace_annotation_issues(node_cls, node_cls._input_namespace_cls, globalns)
        )
        issues.extend(
            _namespace_annotation_issues(node_cls, node_cls._output_namespace_cls, globalns)
        )
        update = getattr(node_cls, "update", None)
        if update is not None:
            issues.extend(
                _method_annotation_issues(
                    node_cls,
                    update,
                    "update",
                    globalns,
                    _update_annotation_localns(node_cls),
                )
            )
        if getattr(node_cls, "_state_vars", None) is not None and hasattr(node_cls, "dstate"):
            issues.extend(
                _method_annotation_issues(
                    node_cls,
                    node_cls.dstate,
                    "dstate",
                    globalns,
                    _dstate_annotation_localns(node_cls),
                )
            )
    return issues


def _state_type_hints(node_cls: type[Node]) -> dict[str, Any]:
    namespace_cls = node_cls._output_namespace_cls
    if namespace_cls is None:
        return {}
    hints, _ = _resolve_class_annotations(
        namespace_cls,
        localns={node_cls.__name__: node_cls},
    )
    return hints


def _output_types(nodes: tuple[Node, ...]) -> dict[str, type[Any]]:
    types: dict[str, type[Any]] = {}
    for node in nodes:
        node_cls = node.__class__
        hints = _state_type_hints(node_cls)
        for name, output in node_cls._outputs.items():
            annotation = hints.get(name)
            types[_node_output_path(node, output)] = _base_type(annotation)
    return types


def _finite_domains_by_path(nodes: tuple[Node, ...]) -> dict[str, tuple[Any, ...]]:
    domains: dict[str, tuple[Any, ...]] = {}
    output_types = _output_types(nodes)
    for node in nodes:
        for output in node.__class__._outputs.values():
            path = _node_output_path(node, output)
            domain = output.finite_domain(node)
            if domain is None:
                output_type = output_types.get(path)
                if _is_enum_type(output_type):
                    domain = tuple(output_type)
            if domain is not None:
                domains[path] = domain
    return domains


def _base_type(annotation: Any) -> type[Any]:
    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    if annotation in (bool, int, float):
        return annotation
    if _is_enum_type(annotation):
        return annotation
    return object


class _SampledState(Mapping[str, Any]):
    """Read-only state mapping used by the sampled C3 check of callable guards.

    Every key access is recorded in the mapping itself, so a read of a variable
    that has no finite domain (or a ``Clock`` output) is detected even when the
    guard catches the ``KeyError`` or reads through iteration, views, ``copy()``
    or ``dict()``.
    """

    def __init__(self, values: dict[str, Any], unsampled: frozenset[str]) -> None:
        self._values = dict(values)
        self._unsampled = unsampled
        self._reads: list[Any] = []

    def _record(self, key: Any) -> None:
        if key not in self._reads:
            self._reads.append(key)

    def _unsampled_in_order(self) -> list[str]:
        state_keys = sorted(self._unsampled - SYSTEM_OUTPUTS)
        clock_keys = sorted(self._unsampled & SYSTEM_OUTPUTS)
        return [*state_keys, *clock_keys]

    def _all_keys(self) -> list[str]:
        return [*self._values, *self._unsampled_in_order()]

    def __getitem__(self, key: str) -> Any:
        self._record(key)
        if key in self._unsampled:
            raise KeyError(key)
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        for key in self._all_keys():
            self._record(key)
            yield key

    def __len__(self) -> int:
        return len(self._values) + len(self._unsampled)

    def __contains__(self, key: object) -> bool:
        self._record(key)
        if key in self._unsampled:
            raise KeyError(key)
        return key in self._values

    def get(self, key: str, default: Any = None) -> Any:
        self._record(key)
        if key in self._unsampled:
            raise KeyError(key)
        return self._values.get(key, default)

    def setdefault(self, key: str, default: Any = None) -> Any:
        self._record(key)
        if key in self._unsampled:
            raise KeyError(key)
        return self._values.get(key, default)

    def copy(self) -> dict[str, Any]:
        for key in self._all_keys():
            self._record(key)
        unsampled = self._unsampled_in_order()
        if unsampled:
            raise KeyError(unsampled[0])
        return dict(self._values)

    def first_unsafe_read(self) -> Any | None:
        for key in self._reads:
            if key in self._unsampled or key not in self._values:
                return key
        return None


def _guard_context(
    transition: EffectiveTransition,
    mixed_chain: bool,
) -> dict[str, Any]:
    if transition.callable_name is not None:
        if not mixed_chain:
            return {}
        return {"guard_kind": "callable", "guard_name": transition.callable_name}
    if transition.kind == "else":
        return {"guard_kind": "symbolic"}
    if not mixed_chain:
        return {}
    return {"guard_kind": "symbolic"}


def _guard_subject(guard_kind: str | None, guard_name: str | None) -> str:
    if guard_kind == "callable":
        if guard_name is not None:
            return f"callable guard {guard_name!r} "
        return "callable guard "
    return "guard "


def _guard_read_message(
    key: Any,
    unsampled: frozenset[str],
    *,
    guard_kind: str | None = None,
    guard_name: str | None = None,
) -> str:
    subject = _guard_subject(guard_kind, guard_name)
    if key in SYSTEM_OUTPUTS:
        return (
            f"C3 not verified: {subject}reads {key!r}, which changes from tick to tick "
            "and is not part of the finite state sample"
        )
    if key in unsampled:
        advice = (
            "; declare a finite domain for it"
            if guard_kind is not None
            else "; declare a finite domain for it or use a symbolic rg.V(...) guard"
        )
        return f"C3 not verified: {subject}reads {key!r}, which has no finite domain{advice}"
    return f"C3 not verified: {subject}reads unknown state variable {key!r}"


def _unevaluable_guard_message(
    exc: Exception,
    unsampled: frozenset[str],
    *,
    guard_kind: str | None = None,
    guard_name: str | None = None,
) -> str:
    if isinstance(exc, KeyError) and exc.args:
        return _guard_read_message(
            exc.args[0],
            unsampled,
            guard_kind=guard_kind,
            guard_name=guard_name,
        )
    subject = _guard_subject(guard_kind, guard_name)
    return f"C3 not verified: {subject}raised {type(exc).__name__}: {exc}"


def _state_samples(
    nodes: tuple[Node, ...],
    *,
    max_states: int,
) -> tuple[list[StateSnapshot] | None, tuple[str, ...]]:
    entries: list[tuple[str, tuple[Any, ...]]] = []
    omitted: list[str] = []
    state_count = 1
    domains_by_path = _finite_domains_by_path(nodes)
    for node in nodes:
        for output in node.__class__._outputs.values():
            path = _node_output_path(node, output)
            domain = domains_by_path.get(path)
            if domain is None:
                omitted.append(path)
                continue
            state_count *= len(domain)
            if state_count > max_states:
                return None, tuple(omitted)
            entries.append((path, domain))

    keys = [key for key, _ in entries]
    domains = [domain for _, domain in entries]
    samples = [dict(zip(keys, values, strict=True)) for values in product(*domains)]
    return samples, tuple(omitted)
