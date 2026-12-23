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

import numpy as np

from ...gate_operations import GPhase
from ..parser.openqasm_ast import (
    BinaryExpression,
    BinaryOperator,
    FloatLiteral,
    GateModifierName,
    Identifier,
    IntegerLiteral,
    QuantumGate,
    QuantumGateModifier,
    QuantumPhase,
    QuantumStatement,
    UnaryExpression,
    UnaryOperator,
)


def _negate(argument):
    """The negation of a phase. In a gate definition the phase may be an expression of the gate's
    parameters."""
    if hasattr(argument, "value"):
        return FloatLiteral(-argument.value)
    return UnaryExpression(UnaryOperator["-"], argument)


def _multiply(argument, factor):
    """The product of a phase and the exponent of a pow modifier."""
    if hasattr(argument, "value") and hasattr(factor, "value"):
        return FloatLiteral(argument.value * factor.value)
    return BinaryExpression(BinaryOperator["*"], argument, factor)


def fold_phase_modifiers(phase: QuantumPhase) -> QuantumPhase:
    """A quantum phase with its inv and pow modifiers folded into its argument, since
    pow(k) @ gphase(γ) is gphase(kγ); its control modifiers are kept."""
    argument = phase.argument
    for mod in phase.modifiers:
        if mod.modifier == GateModifierName.pow:
            argument = _multiply(argument, mod.argument)
    if is_inverted(phase):
        argument = _negate(argument)
    return QuantumPhase(get_ctrl_modifiers(phase.modifiers), argument, phase.qubits)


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


def convert_phase_to_gate(controlled_phase: QuantumPhase) -> list[QuantumStatement]:
    """Convert a controlled quantum phase, whose inv and pow modifiers are folded, into a phase
    gate on its last control qubit, controlled by the others. A phase controlled by the last
    qubit being 0 is the phase, then the inverse phase when that qubit is 1."""
    ctrl_modifiers = get_ctrl_modifiers(controlled_phase.modifiers)
    last = ctrl_modifiers[-1]
    rest = ctrl_modifiers[:-1]
    if last.argument.value > 1:
        rest.append(QuantumGateModifier(last.modifier, IntegerLiteral(last.argument.value - 1)))
    argument = controlled_phase.argument
    qubits = controlled_phase.qubits

    def phase_gate(angle):
        return QuantumGate(
            list(rest), Identifier("U"), [IntegerLiteral(0), IntegerLiteral(0), angle], qubits
        )

    if last.modifier == GateModifierName.ctrl:
        return [phase_gate(argument)]
    return [phase_gate(_negate(argument)), QuantumPhase(list(rest), argument, qubits[:-1])]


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


def modify_body(
    body: list[QuantumStatement],
    do_invert: bool,
    ctrl_modifiers: list[QuantumGateModifier],
    ctrl_qubits: list[Identifier],
    pow_modifiers: list[QuantumGateModifier],
) -> list[QuantumStatement]:
    """Apply modifiers information to the definition body of a quantum gate"""
    if do_invert:
        body = list(reversed(body))
        for s in body:
            s.modifiers.insert(0, QuantumGateModifier(GateModifierName.inv, None))
    for s in body:
        # A global phase in the body becomes a phase on the control qubits.
        s.modifiers = ctrl_modifiers + pow_modifiers + s.modifiers
        s.qubits = ctrl_qubits + s.qubits
    return body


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
