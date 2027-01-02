# Copyright Amazon.com Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"). You
# may not use this file except in compliance with the License. A copy of
# the License is located at
#
#     http://aws.amazon.com/apache2.0/
#
# or in the "license" file accompanying this file. This file is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF
# ANY KIND, either express or implied. See the License for the specific
# language governing permissions and limitations under the License.

from copy import deepcopy

import numpy as np

from ...gate_operations import GPhase
from ..parser.openqasm_ast import (
    FloatLiteral,
    GateModifierName,
    Identifier,
    IntegerLiteral,
    QuantumGate,
    QuantumGateModifier,
    QuantumPhase,
    QuantumStatement,
)
from .builtins import BuiltinConstants


def invert_phase(phase: QuantumPhase) -> QuantumPhase:
    """Invert a quantum phase"""
    new_modifiers = [mod for mod in phase.modifiers if mod.modifier != GateModifierName.inv]
    new_param = FloatLiteral(-phase.argument.value)
    return QuantumPhase(new_modifiers, new_param, phase.qubits)


def modified_phase(phase: QuantumPhase) -> FloatLiteral:
    """The angle of a phase with its inverses and powers applied. It matters where the phase is a
    part of a matrix that is raised to a power."""
    angle = phase.argument.value
    if is_inverted(phase):
        angle = -angle
    for mod in reversed(get_pow_modifiers(phase.modifiers)):
        power = mod.argument.value
        if _as_integer(power) is None and not getattr(angle, "free_symbols", None):
            # The principal root, as for the matrix of a gate.
            angle = np.angle(np.exp(1j * float(angle)))
        angle = angle * power
    return FloatLiteral(angle)


def is_inverted(quantum_op: QuantumGate | QuantumPhase) -> bool:
    """
    Tell whether a gate with modifiers is inverted, or if the inverse modifiers
    cancel out. Since inv @ ctrl U == ctrl @ inv U, we can accomplish this by
    only counting the inverse modifiers.
    """
    inv_modifier = QuantumGateModifier(GateModifierName.inv, None)
    num_inv_modifiers = quantum_op.modifiers.count(inv_modifier)
    return bool(num_inv_modifiers % 2)


def is_controlled(phase: QuantumPhase) -> bool:
    """
    Returns whether a quantum phase has any control modifiers. If it does, then
    it will be transformed by the interpreter into a controlled global phase gate.
    """
    for mod in phase.modifiers:
        if mod.modifier in (GateModifierName.ctrl, GateModifierName.negctrl):
            return True
    return False


def convert_phase_to_gates(controlled_phase: QuantumPhase) -> list[QuantumGate]:
    """Convert a controlled quantum phase into an equivalent sequence of quantum gates"""
    *ctrl_modifiers, last_ctrl = get_ctrl_modifiers(controlled_phase.modifiers)
    if last_ctrl.argument.value > 1:
        # A new modifier, since the statements of a gate's body share theirs.
        ctrl_modifiers.append(
            QuantumGateModifier(last_ctrl.modifier, IntegerLiteral(last_ctrl.argument.value - 1))
        )
    phase_shift = QuantumGate(
        ctrl_modifiers + get_pow_modifiers(controlled_phase.modifiers),
        Identifier("U"),
        [
            IntegerLiteral(0),
            IntegerLiteral(0),
            controlled_phase.argument,
        ],
        controlled_phase.qubits,
    )
    if last_ctrl.modifier == GateModifierName.ctrl:
        return [phase_shift]
    # U(0, 0, a) puts the phase on |1>; flipping the qubit around it puts the phase on |0>.
    pi = BuiltinConstants.PI.value
    flip = QuantumGate(
        [], Identifier("U"), [pi, IntegerLiteral(0), pi], controlled_phase.qubits[-1:]
    )
    return [flip, phase_shift, flip]


def get_ctrl_modifiers(modifiers: list[QuantumGateModifier]) -> list[QuantumGateModifier]:
    """Get the control modifiers from a list of quantum gate modifiers"""
    return [
        mod
        for mod in modifiers
        if mod.modifier in (GateModifierName.ctrl, GateModifierName.negctrl)
    ]


def get_pow_modifiers(modifiers: list[QuantumGateModifier]) -> list[QuantumGateModifier]:
    """Get the power modifiers from a list of quantum gate modifiers"""
    return [mod for mod in modifiers if mod.modifier == GateModifierName.pow]


def is_power_known(modifiers: list[QuantumGateModifier]) -> bool:
    """Whether the exponent of every power modifier is a number, rather than a parameter
    of a gate definition that is only known when the gate is called."""
    return all(
        isinstance(mod.argument, (IntegerLiteral, FloatLiteral))
        for mod in get_pow_modifiers(modifiers)
    )


def _as_integer(value) -> int | None:
    """``value`` as an int if it is a whole number, else None (also for a symbol)."""
    try:
        number = float(value)
    except TypeError:
        return None
    return int(number) if number.is_integer() else None


def modify_body(
    body: list[QuantumStatement],
    do_invert: bool,
    ctrl_modifiers: list[QuantumGateModifier],
    ctrl_qubits: list[Identifier],
    pow_modifiers: list[QuantumGateModifier],
) -> list[QuantumStatement]:
    """Apply modifiers information to the definition body of a quantum gate.

    ``pow(k) @ g`` is ``g`` applied k times, or ``inv @ g`` applied -k times for a
    negative k, so a body of several statements is repeated. A power that is not an
    integer is passed on to the only statement of the body; see ``needs_matrix_power`` for
    the other bodies.
    """
    if pow_modifiers and len(body) > 1:
        power = 1
        for mod in pow_modifiers:
            power *= mod.argument.value
        repetitions = _as_integer(power)
        if repetitions is not None:
            if repetitions < 0:
                do_invert = not do_invert
            body = [deepcopy(statement) for _ in range(abs(repetitions)) for statement in body]
            pow_modifiers = []
        elif sum(isinstance(s, QuantumGate) or is_controlled(s) for s in body) > 1:
            raise ValueError(
                f"pow({power}) is not supported on a gate whose body has more than one "
                "statement: only an integer power can be applied to it."
            )
    if do_invert:
        body = list(reversed(body))
        for s in body:
            s.modifiers.insert(0, QuantumGateModifier(GateModifierName.inv, None))
    for s in body:
        # A global phase in the body is a relative phase on the control qubits.
        s.modifiers = ctrl_modifiers + pow_modifiers + s.modifiers
        s.qubits = ctrl_qubits + s.qubits
    return body


def needs_matrix_power(
    body: list[QuantumStatement], modifiers: list[QuantumGateModifier]
) -> bool:
    """Whether the power of a gate with this body can only be computed from its matrix: the
    exponent is not an integer, and the body has more than one statement. A global phase counts
    too: it shifts the eigenvalues of the gate next to it, and the principal root with them."""
    power = 1
    for mod in get_pow_modifiers(modifiers):
        power *= mod.argument.value
    try:
        fractional = not float(power).is_integer()
    except TypeError:  # a free parameter
        return False
    return fractional and len(body) > 1


def operations_matrix(operations: list, qubits: tuple[int, ...]) -> np.ndarray:
    """The unitary of a sequence of gate and phase operations on ``qubits``, the first of them
    the most significant."""
    position = {qubit: i for i, qubit in enumerate(qubits)}
    count = len(qubits)
    total = np.eye(2**count, dtype=complex)
    for operation in operations:
        if isinstance(operation, GPhase):
            total = operation.matrix[0, 0] * total
            continue
        num_ctrl = len(operation.control_state)
        controls = [position[q] for q in operation.targets[:num_ctrl]]
        targets = [position[q] for q in operation.targets[num_ctrl:]]
        matrix = operation.matrix
        full = np.zeros((2**count, 2**count), dtype=complex)
        for column in range(2**count):
            bits = [(column >> (count - 1 - i)) & 1 for i in range(count)]
            if any(bits[c] != state for c, state in zip(controls, operation.control_state)):
                full[column, column] = 1
                continue
            sub = 0
            for t in targets:
                sub = 2 * sub + bits[t]
            for row in range(2 ** len(targets)):
                for k, t in enumerate(targets):
                    bits[t] = (row >> (len(targets) - 1 - k)) & 1
                index = 0
                for bit in bits:
                    index = 2 * index + bit
                full[index, column] += matrix[row, sub]
        total = full @ total
    return total
