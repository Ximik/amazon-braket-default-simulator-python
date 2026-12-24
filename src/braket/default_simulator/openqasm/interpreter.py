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

from collections.abc import Iterable
from contextlib import contextmanager
from copy import copy, deepcopy
from dataclasses import fields
from enum import StrEnum
from functools import singledispatchmethod
from logging import Logger, getLogger

import numpy as np
from sympy import Symbol

from braket.ir.openqasm.program_v1 import io_type

from ._helpers.arrays import (
    convert_range_def_to_range,
    create_empty_array,
    flatten_indices,
    get_elements,
    get_type_width,
)
from ._helpers.casting import (
    LiteralType,
    cast_to,
    get_identifier_name,
    is_literal,
    wrap_value_into_literal,
)
from ._helpers.functions import (
    builtin_constants,
    builtin_functions,
    evaluate_binary_expression,
    evaluate_unary_expression,
    get_operator_of_assignment_operator,
)
from ._helpers.quantum import (
    convert_phase_to_gate,
    fold_phase_modifiers,
    get_ctrl_modifiers,
    get_pow_modifiers,
    is_controlled,
    is_inverted,
    modify_body,
    operations_matrix,
)
from .circuit import Circuit
from .parser.openqasm_ast import (
    AccessControl,
    AngleType,
    AliasStatement,
    ArrayLiteral,
    ArrayReferenceType,
    ArrayType,
    AssignmentOperator,
    BinaryExpression,
    BinaryOperator,
    BitstringLiteral,
    BitType,
    BooleanLiteral,
    BoolType,
    Box,
    BranchingStatement,
    CompoundStatement,
    BreakStatement,
    Cast,
    ClassicalArgument,
    ClassicalAssignment,
    ClassicalDeclaration,
    Concatenation,
    ConstantDeclaration,
    ContinueStatement,
    EndStatement,
    DiscreteSet,
    Expression,
    ExpressionStatement,
    FloatLiteral,
    FloatType,
    ForInLoop,
    FunctionCall,
    GateModifierName,
    Identifier,
    Include,
    IndexedIdentifier,
    IndexExpression,
    IntegerLiteral,
    IntType,
    IODeclaration,
    IOKeyword,
    Pragma,
    Program,
    QASMNode,
    QuantumBarrier,
    QuantumGate,
    QuantumGateDefinition,
    QuantumGateModifier,
    QuantumMeasurement,
    QuantumMeasurementStatement,
    QuantumNop,
    QuantumPhase,
    QuantumReset,
    QuantumStatement,
    QubitDeclaration,
    RangeDefinition,
    ReturnStatement,
    SizeOf,
    SubroutineDefinition,
    SwitchStatement,
    SymbolLiteral,
    UintType,
    UnaryExpression,
    UnaryOperator,
    WhileLoop,
)
from .parser.openqasm_parser import parse
from .program_context import (
    AbstractProgramContext,
    ProgramContext,
    QubitTable,
    _BreakSignal,
    _ContinueSignal,
    _EndSignal,
    _NoActivePathsSignal,
    _ReturnSignal,
)

_EVALUABLE = (
    BooleanLiteral,
    IntegerLiteral,
    FloatLiteral,
    ArrayLiteral,
    Identifier,
    BinaryExpression,
    UnaryExpression,
    Cast,
    RangeDefinition,
    DiscreteSet,
    IndexExpression,
)


_MAX_LOOP_ITERATIONS = 1_000


# Positions of the parameters of Braket's classical-control gates that are feedback keys, not
# angles.
_INTEGER_GATE_PARAMS = {"measure_ff": (0,), "cc_prx": (2,)}


class Interpreter:
    """
    The interpreter is responsible for visiting the AST of an OpenQASM program, as created
    by the parser, and building a braket.default_simulator.openqasm.circuit.Circuit to hand
    off to a simulator e.g. braket.default_simulator.state_vector_simulator.StateVectorSimulator.

    The interpreter keeps track of all state using a ProgramContext object. The main entry point
    is build_circuit(), which returns the built circuit. An alternative entry poitn, run() returns
    the ProgramContext object, which can be used for debugging or other customizability.
    """

    def __init__(
        self,
        context: AbstractProgramContext | None = None,
        logger: Logger | None = None,
        *,
        warn_advanced_features: bool = False,
    ):
        # context keeps track of all state
        self.context = context or ProgramContext()
        self.logger = logger or getLogger(__name__)
        self._uses_advanced_language_features = False
        self._warn_advanced_features = warn_advanced_features
        self._input_names: set[str] = set()
        self._output_names: set[str] = set()
        self._expression_temporaries: list[str] = []
        self._next_expression_temporary = 0
        self._next_loop_index = 0
        # The number of times paths have been set aside by break, continue or return.
        self._escapes = 0

    def build_circuit(
        self, source: str, inputs: dict[str, io_type] | None = None, is_file: bool = False
    ) -> Circuit:
        """Interpret an OpenQASM program and build a Circuit IR."""
        return self.run(source, inputs, is_file).circuit

    def run(
        self, source: str, inputs: dict[str, io_type] | None = None, is_file: bool = False
    ) -> ProgramContext:
        """Interpret an OpenQASM program and return the program state"""
        if inputs:
            self.context.load_inputs(inputs)

        if is_file:
            with open(source, encoding="utf-8") as f:
                source = f.read()

        self._uses_advanced_language_features = False
        self._input_names = set()
        self._output_names = set()
        try:
            self.visit(parse(source))
        except (_EndSignal, _NoActivePathsSignal):
            pass
        self.context.resume_ended()
        if self._warn_advanced_features and self._uses_advanced_language_features:
            self.logger.warning(
                "This program uses OpenQASM language features that may "
                "not be supported on QPUs or on-demand simulators."
            )
        return self.context

    @singledispatchmethod
    def visit(self, node: QASMNode | list[QASMNode]) -> QASMNode | None:
        """Generic visit function for an AST node"""
        if node is None:
            return
        if not isinstance(node, QASMNode):
            return node
        for field in fields(node):
            setattr(node, field.name, self.visit(getattr(node, field.name)))
        return node

    @visit.register
    def _(self, node_list: list) -> list[QASMNode]:
        """Generic visit function for a list of AST nodes"""
        return [n for n in [self.visit(node) for node in node_list] if n is not None]

    @visit.register
    def _(self, node: Program) -> None:
        for i, stmt in enumerate(node.statements):
            if (
                isinstance(stmt, Pragma)
                and stmt.command.startswith("braket verbatim")
                and i + 1 < len(node.statements)
                and not isinstance(node.statements[i + 1], Box)
            ):
                raise ValueError("braket verbatim pragma must be followed by a box statement")
        self.visit(node.statements)

    @visit.register
    def _(self, node: ExpressionStatement) -> None:
        with self._expression_scope():
            expression = self._prepare_expression(node.expression)
            if expression is not None:
                self._expression_values(expression)

    @visit.register
    def _(self, node: ClassicalDeclaration) -> None:
        with self._expression_scope():
            node = copy(node)
            if node.init_expression is not None and not isinstance(
                node.init_expression, QuantumMeasurement
            ):
                node.init_expression = self._prepare_expression(node.init_expression)
            self._declare_classical(node)

    def _declare_classical(self, node: ClassicalDeclaration) -> None:
        if isinstance(node.init_expression, QuantumMeasurement):
            # `bit b = measure q;` runs as `bit b; b = measure q;`
            self.visit(ClassicalDeclaration(node.type, node.identifier, None))
            self.visit(QuantumMeasurementStatement(node.init_expression, node.identifier))
        elif (
            self.context.supports_midcircuit_measurement
            and node.init_expression is not None
            and self.context.is_mcm_dependent(node.init_expression)
        ):
            self._execute_mcm_dependent_declaration(node)
        else:
            self._execute_classical_declaration(node)

    def _execute_mcm_dependent_declaration(self, node: ClassicalDeclaration) -> None:
        """Declare a variable whose initializer depends on a mid-circuit measurement.

        The symbol (and, for ``bit``, its classical register) is shared by all paths,
        so it is declared once. Only the initializer is evaluated per path, and each
        path is assigned its own value. The initializer is evaluated before the
        declaration so that it still sees any outer variable of the same name.
        """
        name = node.identifier.name
        node_type = self.visit(node.type)
        values = [
            cast_to(node.type, self.visit(deepcopy(node.init_expression)))
            for _ in self.context.iter_classical_scopes(node.init_expression)
        ]
        self.context.declare_variable(name, node_type, values[0])
        # declare_variable gave every path values[0]; revisit the paths in the
        # same order and give each one the value computed for it.
        if len(values) > 1:
            target = Identifier(name)
            for value, _ in zip(
                values, self.context.iter_classical_scopes(node.init_expression), strict=True
            ):
                self.context.update_value(target, value)
        # The initializer was checked to be MCM-dependent before the declaration.
        # Re-checking it now would resolve a shadowed name to the new variable.
        self.context.mark_mcm_dependent(name)

    def _execute_classical_declaration(self, node: ClassicalDeclaration) -> None:
        node_type = self.visit(node.type)
        if node.init_expression is not None:
            init_value = cast_to(node.type, self.visit(node.init_expression))
        else:
            init_value = self._empty_init_value(node_type)
        self.context.declare_variable(node.identifier.name, node_type, init_value)
        if node.init_expression is not None:
            self.context.track_mcm_dependency(node.identifier.name, node.init_expression)

    @staticmethod
    def _empty_init_value(node_type):
        """The default value for a declaration with no initializer."""
        match node_type:
            case ArrayType():
                return create_empty_array(node_type.dimensions)
            case BitType() if node_type.size:
                return create_empty_array([node_type.size])
            case IntType() | UintType():
                return IntegerLiteral(value=0)
            case FloatType():
                return FloatLiteral(value=0.0)
            case BoolType():
                return BooleanLiteral(value=False)
            case _:
                return None

    @visit.register
    def _(self, node: IODeclaration) -> None:
        name = node.identifier.name
        self._check_io_name_available(name)
        if node.io_identifier == IOKeyword.output:
            self._output_names.add(name)
            declaration = ClassicalDeclaration(node.type, node.identifier, None)
            self.visit(declaration)
            self.context.add_output_declaration(name, self.context.get_type(name))
        else:  # IOKeyword.input:
            self._input_names.add(name)
            if name in self.context.inputs:
                init_value = wrap_value_into_literal(self.context.inputs[name])
                self.visit(ClassicalDeclaration(node.type, node.identifier, init_value))
            else:
                # An unbound input keeps its declared type, unevaluated, with a symbol as its
                # value; the type's size may itself depend on an unbound input.
                symbol = wrap_value_into_literal(Symbol(name))
                self.context.declare_variable(name, node.type, symbol)

    def _check_io_name_available(self, name: str) -> None:
        if name in self._input_names:
            raise NameError(f"Duplicate input variable declaration '{name}'.")
        if name in self._output_names:
            raise NameError(f"Duplicate output variable declaration '{name}'.")

    @visit.register
    def _(self, node: ConstantDeclaration) -> None:
        self._uses_advanced_language_features = True
        if isinstance(node.init_expression, QuantumMeasurement):
            raise TypeError(f"Cannot initialize const {node.identifier.name} with a measurement")
        node_type = self.visit(node.type)
        init_expression = self.visit(node.init_expression)
        init_value = cast_to(node.type, init_expression)
        self.context.declare_variable(node.identifier.name, node_type, init_value, const=True)

    @visit.register
    def _(self, node: BinaryExpression) -> BinaryExpression | LiteralType:
        lhs = self.visit(node.lhs)
        rhs = self.visit(node.rhs)
        if is_literal(lhs) and is_literal(rhs):
            return evaluate_binary_expression(lhs, rhs, node.op)
        return BinaryExpression(node.op, lhs, rhs)

    @visit.register
    def _(self, node: UnaryExpression) -> UnaryExpression | LiteralType:
        expression = self.visit(node.expression)
        if is_literal(expression):
            return evaluate_unary_expression(expression, node.op)
        return UnaryExpression(node.op, expression)

    @visit.register
    def _(self, node: Cast) -> Cast | LiteralType:
        argument = self.visit(node.argument)
        # In a gate body being inlined, the argument may still read gate parameters.
        if not is_literal(argument) and not isinstance(argument, SymbolLiteral):
            return Cast(node.type, argument)
        return cast_to(node.type, argument)

    @visit.register(BooleanLiteral)
    @visit.register(IntegerLiteral)
    @visit.register(FloatLiteral)
    def _(self, node: LiteralType) -> LiteralType:
        return node

    @visit.register
    def _(self, node: Identifier) -> LiteralType:
        if node.name.startswith("$"):
            return node
        if node.name in builtin_constants:
            return builtin_constants[node.name]
        if self.context.is_initialized(node.name):
            return self.context.get_value_by_identifier(node)
        raise NameError(f"Identifier '{node.name}' is not initialized.")

    @visit.register
    def _(self, node: QubitDeclaration) -> None:
        size = self.visit(node.size).value if node.size else 1
        self.context.add_qubits(node.qubit.name, size)

    @visit.register
    def _(self, node: QuantumReset) -> None:
        qubits = node.qubits
        if self._has_function_call(qubits):
            # A call in the index runs once; its result may differ between paths.
            with self._expression_scope():
                self.visit(QuantumReset(self._prepare_reference(qubits)))
            return
        if (
            self.context.supports_midcircuit_measurement
            and isinstance(qubits, IndexedIdentifier)
            and self.context.is_mcm_dependent(qubits.indices)
        ):
            # The reset qubit depends on a measurement: each path resets its own qubit.
            for _ in self.context.iter_classical_scopes(qubits.indices):
                self.context.add_reset(list(self.context.get_qubits(self._resolve_qubits(qubits))))
            return
        self.context.add_reset(list(self.context.get_qubits(self._resolve_qubits(qubits))))

    @visit.register
    def _(self, node: CompoundStatement) -> None:
        with self.context.enter_scope():
            self.visit(node.statements)

    @visit.register
    def _(self, node: QuantumNop) -> None:
        for operand in node.operands:
            self.context.get_qubits(self._resolve_qubits(operand))

    @visit.register
    def _(self, node: QuantumBarrier) -> None:
        """Handle quantum barrier statements"""
        if node.qubits:
            # Convert qubit expressions to qubit indices
            qubits = []
            for qubit_expr in node.qubits:
                qubit_indices = self.context.get_qubits(self._resolve_qubits(qubit_expr))
                qubits.extend(qubit_indices)
            self.context.add_barrier(qubits)
        else:
            # Barrier with no qubits applies to all qubits
            self.context.add_barrier(None)

    def _qubit_alias_target(self, name: Identifier) -> Identifier | IndexedIdentifier | None:
        """Returns the qubits that ``name`` refers to if it is a qubit alias, such as a
        subroutine qubit argument or a ``let`` alias, and None otherwise. A qubit register is
        an alias of itself, so None is returned for it too.

        The lookup is scoped, so a subroutine argument shadows a register with the same name.
        """
        try:
            symbol_type = self.context.get_type(name.name)
        except KeyError:
            return None
        if symbol_type is not Identifier:
            return None
        target = self.visit(name)
        if isinstance(target, Identifier) and target.name == name.name:
            return None
        return target

    def _index_qubits(
        self, name: str, target: Identifier | IndexedIdentifier, indices: list
    ) -> IndexedIdentifier:
        """Returns the qubits that ``name[indices]`` refers to, where ``name`` refers to the
        qubits ``target``.
        """
        if isinstance(target, Identifier) and target.name == name:
            return IndexedIdentifier(target, indices)
        # ``name`` is an alias, such as a subroutine argument bound to q[1:2]. Apply the
        # indices to the positions of the register that the alias covers, and select those
        # positions of the register, so that indices of every kind work and errors name the
        # alias.
        register = target if isinstance(target, Identifier) else target.name
        positions = QubitTable()
        positions[register.name] = tuple(range(self.context.qubit_mapping.get_qubit_size(register)))
        part = QubitTable()
        part[name] = positions.get_by_identifier(target)
        selected = part.get_by_identifier(IndexedIdentifier(Identifier(name), indices))
        return IndexedIdentifier(
            register, [DiscreteSet([IntegerLiteral(position) for position in selected])]
        )

    def _resolve_qubits(
        self, qubits: Identifier | IndexedIdentifier
    ) -> Identifier | IndexedIdentifier:
        """Resolves a qubit operand as written in the program, such as ``s[1]`` where ``s`` is
        a subroutine qubit argument, to the qubits it refers to.
        """
        if isinstance(qubits, IndexedIdentifier):
            target = self._qubit_alias_target(qubits.name)
            if target is not None:
                return self._index_qubits(
                    qubits.name.name, target, self._visit_indices(qubits.indices)
                )
        return self.visit(qubits)

    def _visit_indices(self, indices: list) -> list:
        visited = []
        for index in indices:
            if isinstance(index, DiscreteSet):
                self._uses_advanced_language_features = True
                visited.append(DiscreteSet([self.visit(value) for value in index.values]))
            else:
                for element in index:
                    if isinstance(element, RangeDefinition):
                        self._uses_advanced_language_features = True
                    visited.append([self.visit(element)])
        return visited

    @visit.register
    def _(self, node: IndexedIdentifier) -> IndexedIdentifier | LiteralType:
        """Returns an identifier for qubits, value for classical identifier"""
        name = node.name
        updated = IndexedIdentifier(name, self._visit_indices(node.indices))
        if name.name not in self.context.qubit_mapping:
            return self.context.get_value_by_identifier(updated)
        return updated

    @visit.register
    def _(self, node: RangeDefinition) -> RangeDefinition:
        self._uses_advanced_language_features = True
        start = self.visit(node.start) if node.start else None
        end = self.visit(node.end)
        step = self.visit(node.step) if node.step else None
        return RangeDefinition(start, end, step)

    @visit.register
    def _(self, node: IndexExpression) -> IndexedIdentifier | ArrayLiteral:
        """Returns an identifier for qubits, values for classical identifier"""
        type_width = None
        index = self.visit(node.index)
        if isinstance(node.collection, Identifier):
            # indexed QuantumArgument
            if isinstance(self.context.get_type(node.collection.name), type(Identifier)):
                target = self._qubit_alias_target(node.collection)
                return self._index_qubits(node.collection.name, target or node.collection, [index])
            var_type = self.context.get_type(get_identifier_name(node.collection))
            type_width = get_type_width(var_type)
        collection = self.visit(node.collection)
        return get_elements(collection, index, type_width)

    @visit.register
    def _(self, node: QuantumGateDefinition) -> None:
        self._uses_advanced_language_features = True
        with self.context.enter_scope():
            for qubit in node.qubits:
                self.context.declare_qubit_alias(qubit.name, qubit)

            for param in node.arguments:
                self.context.declare_variable(param.name, Identifier, param)

            node.body = self.inline_gate_def_body(node.body)
        self.context.add_gate(node.name.name, node)

    def inline_gate_def_body(self, body: list[QuantumStatement]) -> list[QuantumStatement]:
        inlined_body = []
        pending = list(body)
        while pending:
            statement = pending.pop(0)
            if isinstance(statement, ForInLoop):
                inlined_body += self._inline_gate_for_loop(statement)
            elif isinstance(statement, QuantumNop):
                continue
            elif isinstance(statement, CompoundStatement):
                pending[:0] = statement.statements
            elif isinstance(statement, QuantumPhase):
                statement.argument = self.visit(statement.argument)
                statement.modifiers = self.visit(statement.modifiers)
                statement = fold_phase_modifiers(statement)
                if is_controlled(statement):
                    # The gates a controlled phase becomes are not visited again: their argument
                    # may read a parameter whose name the argument it was given reuses.
                    statement.qubits = self.visit(statement.qubits)
                    inlined_body += self._expand_controlled_phase(statement)
                else:
                    inlined_body.append(statement)
            else:
                gate_name = statement.name.name
                statement.arguments = self.visit(statement.arguments)
                statement.modifiers = self.visit(statement.modifiers)
                statement.qubits = self.visit(statement.qubits)
                # A power of a gate with several statements is not the product of their powers,
                # so it is applied as a whole when the gate is called.
                if self.context.is_builtin_gate(gate_name) or get_pow_modifiers(
                    statement.modifiers
                ):
                    inlined_body.append(statement)
                else:
                    with self.context.enter_scope():
                        gate_def = self.context.get_gate_definition(gate_name)
                        ctrl_modifiers = get_ctrl_modifiers(statement.modifiers)
                        pow_modifiers = get_pow_modifiers(statement.modifiers)
                        num_ctrl = sum(mod.argument.value for mod in ctrl_modifiers)
                        ctrl_qubits = statement.qubits[:num_ctrl]
                        gate_qubits = statement.qubits[num_ctrl:]

                        for qubit_called, qubit_defined in zip(gate_qubits, gate_def.qubits):
                            self.context.declare_qubit_alias(qubit_defined.name, qubit_called)

                        # A parameter is an angle, so the body sees its argument modulo 2π;
                        # an argument that reads the outer gate's parameters is reduced when
                        # the outer gate is called.
                        for param_called, param_defined in zip(
                            statement.arguments, gate_def.arguments
                        ):
                            param_called = (
                                cast_to(AngleType(), param_called)
                                if is_literal(param_called)
                                else Cast(AngleType(), param_called)
                            )
                            self.context.declare_variable(
                                param_defined.name, Identifier, param_called
                            )

                        inlined_copy = self.inline_gate_def_body(deepcopy(gate_def.body))

                    inlined_body += modify_body(
                        inlined_copy,
                        is_inverted(statement),
                        ctrl_modifiers,
                        ctrl_qubits,
                        pow_modifiers,
                    )
        return inlined_body

    @staticmethod
    def _expand_controlled_phase(phase: QuantumPhase) -> list[QuantumStatement]:
        """A visited phase with its inv and pow modifiers folded, as statements of an inlined
        gate body: itself if it is not controlled, otherwise the gates it becomes."""
        if not is_controlled(phase):
            return [phase]
        expanded = []
        for statement in convert_phase_to_gate(phase):
            if isinstance(statement, QuantumPhase):
                expanded += Interpreter._expand_controlled_phase(statement)
            else:
                expanded.append(statement)
        return expanded

    def _inline_gate_for_loop(self, node: ForInLoop) -> list[QuantumStatement]:
        """Unrolls a `for` loop of a gate body; its range must not depend on gate parameters."""
        index = self.visit(node.set_declaration)
        if isinstance(index, RangeDefinition) and all(
            bound is None or isinstance(bound, IntegerLiteral)
            for bound in (index.start, index.end, index.step)
        ):
            index_values = [IntegerLiteral(x) for x in convert_range_def_to_range(index)]
        elif isinstance(index, DiscreteSet):
            # An element that reads the gate's parameters is evaluated when the gate is called.
            index_values = index.values
        else:
            raise TypeError(
                "The range of a for loop in a gate body must be known when the gate is defined"
            )
        inlined_body = []
        for i in index_values:
            with self.context.enter_scope():
                if is_literal(i):
                    self.context.declare_variable(node.identifier.name, node.type, i)
                else:
                    self.context.declare_variable(
                        node.identifier.name, Identifier, Cast(node.type, i)
                    )
                inlined_body += self.inline_gate_def_body(deepcopy(node.block))
        return inlined_body

    @visit.register
    def _(self, node: QuantumGate) -> None:
        with self._expression_scope():
            node = copy(node)
            node.arguments = self._prepare_values(
                node.arguments, later=[node.modifiers, node.qubits]
            )
            node.modifiers = self._prepare_modifiers(node.modifiers, later=node.qubits)
            node.qubits = [
                self._prepare_reference(qubit, later=node.qubits[index + 1 :])
                for index, qubit in enumerate(node.qubits)
            ]
            operands = [node.arguments, node.qubits, node.modifiers]
            if self.context.is_mcm_dependent(operands):
                for _ in self.context.iter_classical_scopes(operands):
                    self._visit_quantum_gate(deepcopy(node))
            else:
                self._visit_quantum_gate(node)

    def _visit_quantum_gate(self, node: QuantumGate) -> None:
        arguments = self.visit(node.arguments)
        modifiers = self.visit(node.modifiers)
        if self.context.in_global_scope and modifiers:
            self._uses_advanced_language_features = True

        qubits = []
        for qubit in node.qubits:
            if isinstance(qubit, Identifier):
                qubits.append(self.visit(qubit))
            else:  # IndexedIdentifier
                dereffed_name = self.visit(qubit.name)
                simplified_indices = self.visit(qubit.indices)
                if any(isinstance(index, DiscreteSet) for index in simplified_indices):
                    self._uses_advanced_language_features = True
                qubits.append(
                    self._index_qubits(qubit.name.name, dereffed_name, simplified_indices)
                )
        self._apply_gate(node, arguments, modifiers, qubits)

    def _apply_gate(
        self,
        node: QuantumGate,
        arguments: list,
        modifiers: list[QuantumGateModifier],
        qubits: list[Identifier | IndexedIdentifier],
    ) -> None:
        """Applies the gate of ``node`` to qubits that are already resolved. Their names are not
        looked up again, since a gate or subroutine parameter may shadow their registers.
        """
        gate_name = node.name.name
        qubit_lengths = np.array(
            [self.context.qubit_mapping.get_qubit_size(qubit) for qubit in qubits]
        )
        register_lengths = qubit_lengths[qubit_lengths > 1]
        if register_lengths.size:
            reg_length = register_lengths[0]
            if not np.all(register_lengths == reg_length):
                raise ValueError("Qubit registers must all be the same length.")

            for i in range(reg_length):
                indexed_qubits = deepcopy(qubits)
                for j, qubit_length in enumerate(qubit_lengths):
                    if qubit_length > 1:
                        if isinstance(indexed_qubits[j], Identifier):
                            indexed_qubits[j] = IndexedIdentifier(
                                indexed_qubits[j], [[IntegerLiteral(i)]]
                            )
                        else:
                            indexed_qubits[j].indices.append([IntegerLiteral(i)])
                self._apply_gate(node, arguments, modifiers, indexed_qubits)
            return

        # The parameters of a gate are angles, so a gate sees its arguments modulo 2π.
        integer_params = _INTEGER_GATE_PARAMS.get(gate_name, ())
        arguments = [
            cast_to(AngleType(), a) if is_literal(a) and i not in integer_params else a
            for i, a in enumerate(arguments)
        ]
        if self.context.is_builtin_gate(gate_name):
            self.handle_builtin_gate(
                gate_name,
                arguments,
                qubits,
                modifiers,
            )
        elif not get_pow_modifiers(modifiers) or not self._apply_gate_power(
            node, arguments, modifiers, qubits
        ):
            with self.context.enter_scope():
                gate_def = self.context.get_gate_definition(gate_name)

                ctrl_modifiers = get_ctrl_modifiers(modifiers)
                pow_modifiers = get_pow_modifiers(modifiers)
                num_ctrl = sum(mod.argument.value for mod in ctrl_modifiers)
                ctrl_qubits = qubits[:num_ctrl]
                gate_qubits = qubits[num_ctrl:]

                # The control qubits are added to the statements of the body, so give them
                # names that no program can use. Otherwise a gate parameter with the name of
                # their register would capture them when the statements are visited.
                ctrl_names = [Identifier(f"{i}ctrl") for i in range(num_ctrl)]
                for ctrl_name, ctrl_qubit in zip(ctrl_names, ctrl_qubits):
                    self.context.declare_qubit_alias(ctrl_name.name, ctrl_qubit)

                modified_gate_body = modify_body(
                    deepcopy(gate_def.body),
                    is_inverted(node),
                    ctrl_modifiers,
                    ctrl_names,
                    pow_modifiers,
                )

                for qubit_called, qubit_defined in zip(gate_qubits, gate_def.qubits):
                    self.context.declare_qubit_alias(qubit_defined.name, qubit_called)

                for param_called, param_defined in zip(arguments, gate_def.arguments):
                    self.context.declare_variable(param_defined.name, FloatLiteral, param_called)

                for statement in deepcopy(modified_gate_body):
                    self.visit(statement)

    def _apply_gate_power(
        self,
        node: QuantumGate,
        arguments: list,
        modifiers: list[QuantumGateModifier],
        qubits: list[Identifier | IndexedIdentifier],
    ) -> bool:
        """Applies a user-defined gate with pow modifiers as one unitary: the matrix of its body,
        raised to the product of their exponents. Returns False if the context cannot collect the
        instructions of the body.
        """
        with self.context.capture_instructions() as operations:
            if operations is None:
                return False
        # One path at a time: a statement of the body that runs once per active path would
        # otherwise be captured once per path, and a phase counted several times.
        for _ in self.context.iter_classical_scopes(arguments):
            self._apply_gate_power_on_path(node, arguments, modifiers, qubits)
        return True

    def _apply_gate_power_on_path(
        self,
        node: QuantumGate,
        arguments: list,
        modifiers: list[QuantumGateModifier],
        qubits: list[Identifier | IndexedIdentifier],
    ) -> None:
        """Applies a user-defined gate with pow modifiers on the active path."""
        ctrl_modifiers = get_ctrl_modifiers(modifiers)
        num_ctrl = sum(mod.argument.value for mod in ctrl_modifiers)
        ctrl_qubits = qubits[:num_ctrl]
        gate_qubits = qubits[num_ctrl:]
        inv_modifiers = [mod for mod in modifiers if mod.modifier == GateModifierName.inv]
        base = QuantumGate(inv_modifiers, node.name, node.arguments, gate_qubits)
        with self.context.capture_instructions() as operations:
            self._apply_gate(base, arguments, inv_modifiers, gate_qubits)
        gate_targets = sum((self.context.get_qubits(q) for q in gate_qubits), ())
        ctrl_targets = sum((self.context.get_qubits(q) for q in ctrl_qubits), ())
        power = 1
        for mod in get_pow_modifiers(modifiers):
            power *= mod.argument.value
        ctrl_state = []
        for mod in ctrl_modifiers:
            ctrl_state += [int(mod.modifier == GateModifierName.ctrl)] * mod.argument.value
        self.context.add_custom_unitary(
            operations_matrix(operations, gate_targets),
            ctrl_targets + gate_targets,
            ctrl_state,
            power,
        )

    @visit.register
    def _(self, node: QuantumPhase) -> None:
        with self._expression_scope():
            node = copy(node)
            node.argument = self._prepare_values([node.argument], later=node.modifiers)[0]
            node.modifiers = self._prepare_modifiers(node.modifiers)
            operands = [node.argument, node.modifiers]
            for _ in self.context.iter_classical_scopes(operands):
                self._visit_quantum_phase(deepcopy(node))

    def _visit_quantum_phase(self, node: QuantumPhase) -> None:
        node.argument = cast_to(AngleType(), self.visit(node.argument))
        node.modifiers = self.visit(node.modifiers)
        node = fold_phase_modifiers(node)
        if not is_controlled(node):
            self.handle_phase(node.argument)
            return
        for statement in convert_phase_to_gate(node):
            if isinstance(statement, QuantumGate):
                self.visit(statement)
            else:
                self._visit_quantum_phase(statement)

    @visit.register
    def _(self, node: QuantumGateModifier) -> QuantumGateModifier:
        match node.modifier:
            case GateModifierName.ctrl | GateModifierName.negctrl:
                node.argument = (
                    IntegerLiteral(1) if node.argument is None else self.visit(node.argument)
                )
            case GateModifierName.pow:
                node.argument = self.visit(node.argument)
        return node

    @visit.register
    def _(self, node: QuantumMeasurement) -> None:
        return self.context.get_qubits(self._resolve_qubits(node.qubit))

    @visit.register
    def _(self, node: Box) -> None:
        if self.context.in_verbatim_box:
            self.context.add_verbatim_marker(VerbatimBoxDelimiter.START_VERBATIM)
            for instr_node in node.body:
                self.visit(instr_node)
            self.context.add_verbatim_marker(VerbatimBoxDelimiter.END_VERBATIM)
            self.context.in_verbatim_box = False
        else:
            with self.context.enter_scope():
                for instr_node in node.body:
                    self.visit(instr_node)

    @visit.register
    def _(self, node: QuantumMeasurementStatement) -> None:
        if self._has_function_call(node.measure.qubit):
            # The target, written first, is evaluated before the measured qubit's index.
            with self._expression_scope():
                node = copy(node)
                if isinstance(node.target, IndexedIdentifier):
                    node.target = self._prepare_reference(node.target, later=[node.measure])
                qubit = self._prepare_reference(node.measure.qubit)
                node.measure = QuantumMeasurement(qubit)
                self.visit(node)
            return
        if isinstance(node.target, IndexedIdentifier) and (
            self._has_function_call(node.target.indices)
            or self.context.is_mcm_dependent(node.target.indices)
        ):
            self._measure_into_indexed_target(node)
            return
        qubit = node.measure.qubit
        if (
            self.context.supports_midcircuit_measurement
            and isinstance(qubit, IndexedIdentifier)
            and self.context.is_mcm_dependent(qubit.indices)
        ):
            # The measured qubit depends on a measurement: each path measures its own qubit.
            for _ in self.context.iter_classical_scopes(qubit.indices):
                self._visit_measurement(deepcopy(node))
            return
        self._visit_measurement(node)

    def _visit_measurement(self, node: QuantumMeasurementStatement) -> None:
        qubits = self.visit(node.measure)
        targets = []
        if node.target and isinstance(node.target, IndexedIdentifier):
            indices = flatten_indices(node.target.indices)
            if len(node.target.indices) != 1:
                raise ValueError(
                    "Multi-Dimensional indexing not supported for classical registers."
                )
            name = get_identifier_name(node.target)
            match elem := indices[0]:
                case DiscreteSet(values):
                    self._uses_advanced_language_features = True
                    targets.extend(self._resolve_measurement_index(name, val) for val in values)
                case RangeDefinition():
                    self._uses_advanced_language_features = True
                    targets.extend(convert_range_def_to_range(self.visit(elem)))
                case _:
                    targets.append(self._resolve_measurement_index(name, elem))

        if not len(targets):
            targets = None

        if targets and len(targets) != len(qubits):
            raise ValueError(
                f"Number of qubits ({len(qubits)}) does not match number of provided classical targets ({len(targets)})"
            )
        if node.target and self.context.supports_midcircuit_measurement:
            self.context.add_measure(qubits, targets, classical_destination=node.target)
            self.context.mark_mcm_dependent(get_identifier_name(node.target))
        else:
            self.context.add_measure(qubits, targets)

    def _measure_into_indexed_target(self, node: QuantumMeasurementStatement) -> None:
        """Run ``x[i] = measure q;`` as ``bit r = measure q; x[i] = r;``, r fresh, for an index
        that calls a subroutine or depends on a measurement, after evaluating the index, which
        is written first."""
        with self._expression_scope():
            target = self._prepare_reference(node.target, later=[node.measure])
            size = len(self.context.get_qubits(self._resolve_qubits(node.measure.qubit)))
            name = Identifier(f"@measure_result_{self._next_expression_temporary}")
            self._next_expression_temporary += 1
            bit_type = BitType(IntegerLiteral(size) if size > 1 else None)
            self.visit(ClassicalDeclaration(bit_type, name, node.measure))
            assignment = ClassicalAssignment(target, getattr(AssignmentOperator, "="), name)
            self._assign_classical(assignment)

    def _resolve_measurement_index(self, name: str, index: Expression) -> int | SymbolLiteral:
        """Resolve an index into the measurement destination ``name`` with the context.

        A non-negative integer is passed on unchanged, so each context keeps its own range
        check for it, including for an undeclared destination; other indices are resolved
        with ``resolve_index``, which needs the destination's declared size.
        """
        value = self.visit(index)
        if isinstance(value, IntegerLiteral) and value.value >= 0:
            return value.value
        try:
            self.context.get_type(name)
        except KeyError:
            raise NameError(
                f"Measurement destination '{name}' is not declared, so its index "
                f"{value.value} cannot be resolved."
            ) from None
        return self.context.resolve_index(name, value)

    @visit.register
    def _(self, node: ClassicalAssignment) -> None:
        with self._expression_scope():
            node = copy(node)
            node.lvalue = self._prepare_reference(node.lvalue, later=[node.rvalue])
            if node.op != getattr(AssignmentOperator, "=") and self._has_function_call(node.rvalue):
                # `x op= e` is `x = x op e`, which reads x before e runs.
                current, rvalue = self._prepare_values([deepcopy(node.lvalue), node.rvalue])
                operator = get_operator_of_assignment_operator(node.op)
                node.rvalue = BinaryExpression(operator, current, rvalue)
                node.op = getattr(AssignmentOperator, "=")
            else:
                node.rvalue = self._prepare_expression(node.rvalue)
            self._assign_classical(node)

    @staticmethod
    def _assignment_inputs(node: ClassicalAssignment) -> list:
        """The expressions an assignment reads: the rvalue, the indices of the lvalue and, in a
        compound assignment, the lvalue."""
        if node.op != getattr(AssignmentOperator, "="):
            return [node.rvalue, node.lvalue]
        if isinstance(node.lvalue, IndexedIdentifier):
            return [node.rvalue, node.lvalue.indices]
        return [node.rvalue]

    @staticmethod
    def _assignment_dependencies(node: ClassicalAssignment) -> list:
        """The expressions the value of the assigned variable depends on after the assignment:
        its inputs and, when only an element is assigned, the rest of the variable."""
        if isinstance(node.lvalue, IndexedIdentifier):
            return [node.rvalue, node.lvalue]
        return Interpreter._assignment_inputs(node)

    def _assign_classical(self, node: ClassicalAssignment) -> None:
        inputs = self._assignment_inputs(node)
        if self.context.supports_midcircuit_measurement and self.context.is_mcm_dependent(inputs):
            for _ in self.context.iter_classical_scopes(inputs):
                self._execute_classical_assignment(deepcopy(node))
        else:
            self._execute_classical_assignment(node)

    def _execute_classical_assignment(self, node: ClassicalAssignment) -> None:
        lvalue_name = get_identifier_name(node.lvalue)
        if self.context.get_const(lvalue_name):
            raise TypeError(f"Cannot update const value {lvalue_name}")
        if (
            self.context.supports_midcircuit_measurement
            and not self.context.active_paths
            and self.context.is_mcm_dependent(self._assignment_inputs(node))
        ):
            self.context.track_mcm_dependency(lvalue_name, self._assignment_dependencies(node))
            return
        rvalue = self.visit(
            node.rvalue
            if node.op == getattr(AssignmentOperator, "=")
            else self.visit(
                BinaryExpression(
                    get_operator_of_assignment_operator(node.op), node.lvalue, node.rvalue
                )
            )
        )
        lvalue = node.lvalue
        if isinstance(lvalue, Identifier) and isinstance(rvalue, SymbolLiteral):
            # A number kept exact, such as a multiple of π, assigned to an integer
            # variable takes its type; float and angle variables keep it exact.
            lvalue_type = self.context.get_type(lvalue.name)
            if rvalue.value.is_number and isinstance(lvalue_type, (IntType, UintType, BoolType)):
                rvalue = FloatLiteral(float(rvalue.value))
        if isinstance(lvalue, IndexedIdentifier):
            lvalue.indices = self.visit(lvalue.indices)
        elif not isinstance(rvalue, SymbolLiteral) or isinstance(
            self.context.get_type(lvalue.name), AngleType
        ):
            # An angle is kept modulo 2π, also when the assigned value is exact.
            rvalue = cast_to(self.context.get_type(lvalue.name), rvalue)
        self.context.update_value(lvalue, rvalue)
        self.context.track_mcm_dependency(lvalue_name, self._assignment_dependencies(node))

    @visit.register
    def _(self, node: BitstringLiteral) -> ArrayLiteral:
        return cast_to(BitType(IntegerLiteral(node.width)), node)

    @visit.register
    def _(self, node: BranchingStatement) -> None:
        with self._expression_scope():
            node = copy(node)
            try:
                node.condition = self._prepare_expression(node.condition)
            except NameError:
                if self.context.is_mcm_dependent(node.condition):
                    raise TypeError("Branching condition not supported.") from None
                raise
            self._visit_branch(node)

    def _visit_branch(self, node: BranchingStatement) -> None:
        self._uses_advanced_language_features = True
        if self.context.supports_midcircuit_measurement and self.context.is_mcm_dependent(
            node.condition
        ):
            condition = node.condition
            if self._condition_needs_visit(condition):
                # Evaluated on each path: the condition depends on a measurement.
                try:
                    condition = self._expression_result(self._expression_values(condition))
                except NameError:
                    raise TypeError("Branching condition not supported.")
            escapes = self._escapes
            for branch in self.context.evaluate_condition(condition):
                try:
                    if branch:
                        self.visit(node.if_block)
                    elif node.else_block:
                        self.visit(node.else_block)
                except (_BreakSignal, _ContinueSignal, _ReturnSignal, _EndSignal) as signal:
                    self._escape(signal)
                except _NoActivePathsSignal:
                    pass
            self._skip_if_no_active_paths(escapes)
        else:
            condition = cast_to(BooleanLiteral, self.visit(node.condition))
            if condition.value:
                with self.context.enter_scope():
                    self.visit(node.if_block)
            elif node.else_block:
                with self.context.enter_scope():
                    self.visit(node.else_block)

    @visit.register
    def _(self, node: SwitchStatement) -> None:
        """Visit the first case with a value equal to the target, else the default case, as a
        chain of if statements over the target evaluated once."""
        self._uses_advanced_language_features = True
        with self._expression_scope():
            target = self._prepare_expression(node.target)
            chain = node.default or []
            for values, body in reversed(node.cases):
                condition = BinaryExpression(BinaryOperator["=="], target, values[0])
                for value in values[1:]:
                    condition = BinaryExpression(
                        BinaryOperator["||"],
                        condition,
                        BinaryExpression(BinaryOperator["=="], target, value),
                    )
                chain = [BranchingStatement(condition, body, chain)]
            if node.cases:
                self.visit(chain[0])
            elif node.default:
                with self.context.enter_scope():
                    self.visit(node.default)

    @visit.register
    def _(self, node: ForInLoop) -> None:
        node = self._loop_over_indices(node)
        with self._expression_scope():
            node = copy(node)
            node.set_declaration = self._prepare_expression(node.set_declaration)
            self._visit_for_loop(node)

    def _loop_over_indices(self, node: ForInLoop) -> ForInLoop:
        """Turn a loop over an array, or over a part of it that leaves one dimension, into a
        loop over the positions of that dimension whose body first reads the element, so that
        each iteration sees the changes the earlier ones made to the array. The other indices of
        the part are evaluated once, before the loop."""
        array, indices = node.set_declaration, []
        if isinstance(array, IndexExpression) and isinstance(array.index, list):
            array, indices = array.collection, array.index
        if not isinstance(array, Identifier) or not isinstance(
            array_type := self.context.get_type(array.name), (ArrayType, ArrayReferenceType)
        ):
            return node
        # An array parameter of unspecified length (`#dim`) has no list of lengths.
        if not isinstance(array_type.dimensions, list) or not all(
            isinstance(dimension, IntegerLiteral) for dimension in array_type.dimensions
        ):
            return node
        lengths = [dimension.value for dimension in array_type.dimensions]
        if len(indices) > len(lengths):
            return node
        indices = indices + [None] * (len(lengths) - len(indices))
        walked = [
            i
            for i, index in enumerate(indices)
            if index is None or isinstance(index, (RangeDefinition, DiscreteSet))
        ]
        if len(walked) != 1:
            return node
        [dimension] = walked
        positions = self._walked_positions(indices[dimension], lengths[dimension])
        if positions is None:
            return node
        loop_index = self._hidden_identifier()
        element_indices = []
        for i, index in enumerate(indices):
            if i == dimension:
                element_indices.append(loop_index)
            elif isinstance(index, IntegerLiteral):
                element_indices.append(index)
            else:
                fixed = self._hidden_identifier()
                self.visit(ClassicalDeclaration(IntType(None), fixed, index))
                element_indices.append(fixed)
        element = ClassicalDeclaration(
            node.type, node.identifier, IndexExpression(array, element_indices)
        )
        return ForInLoop(IntType(None), loop_index, positions, [element, *node.block])

    def _walked_positions(self, index, length: int) -> RangeDefinition | DiscreteSet | None:
        """The positions of a dimension of the given length that an index walks: all of them for
        no index, the range with its omitted bounds filled in, or the set; None if the sign of
        the step of a range is not known before the loop."""
        if index is None:
            return RangeDefinition(IntegerLiteral(0), IntegerLiteral(length - 1), None)
        if isinstance(index, DiscreteSet):
            return index
        step = self.visit(index.step) if index.step is not None else IntegerLiteral(1)
        if not isinstance(step, IntegerLiteral):
            return None
        first, last = (0, length - 1) if step.value > 0 else (length - 1, 0)
        return RangeDefinition(
            index.start if index.start is not None else IntegerLiteral(first),
            index.end if index.end is not None else IntegerLiteral(last),
            index.step,
        )

    def _hidden_identifier(self) -> Identifier:
        """A fresh name that no program can declare."""
        identifier = Identifier(f"@loop_index_{self._next_loop_index}")
        self._next_loop_index += 1
        return identifier

    def _visit_for_loop(self, node: ForInLoop) -> None:
        self._uses_advanced_language_features = True
        escapes = self._escapes
        self._visit_for_loop_iterations(node)
        self._skip_if_no_active_paths(escapes)

    def _visit_for_loop_iterations(self, node: ForInLoop) -> None:
        if self.context.supports_midcircuit_measurement and self.context.is_mcm_dependent(
            node.set_declaration
        ):
            with self.context.enter_scope():
                gen = self.context.evaluate_for_range(
                    node.set_declaration, node.identifier.name, node.type
                )
                for _ in gen:
                    self._visit_loop_body(node.block)
        else:
            index = self.visit(node.set_declaration)
            index_values = (
                [IntegerLiteral(x) for x in convert_range_def_to_range(index)]
                if isinstance(index, RangeDefinition)
                else index.values
            )

            loop_var_name = node.identifier.name
            with self.context.control_frame(is_loop=True):
                for i in index_values:
                    with self.context.enter_scope():
                        self.context.declare_variable(loop_var_name, node.type, i)
                        going_on = self._visit_loop_body(node.block)
                        going_on = self.context.resume_continued() and going_on
                    if not going_on:
                        break
                self.context.resume_broken()

    def _escape(self, signal: Exception) -> None:
        """Set aside the active paths, which leave by break, continue, return or end, so that
        execution goes on with the other paths; re-raise the signal if it leaves on every
        path."""
        if isinstance(signal, _BreakSignal):
            self.context.handle_loop_break()
        elif isinstance(signal, _ContinueSignal):
            self.context.handle_loop_continue()
        if not self.context.escape(signal):
            raise signal
        self._escapes += 1

    def _skip_if_no_active_paths(self, escapes: int) -> None:
        """Skip the rest of the block if paths have escaped since the count ``escapes`` and none
        is left active."""
        if self._escapes > escapes and not self.context.active_paths:
            raise _NoActivePathsSignal()

    def _visit_loop_body(self, block) -> bool:
        """Visit one iteration of a loop body; False if a break leaves the loop on every path.
        The caller resumes the paths that continue."""
        self.context.start_iteration()
        try:
            try:
                self.visit(deepcopy(block))
            except (_BreakSignal, _ContinueSignal, _ReturnSignal, _EndSignal) as signal:
                self._escape(signal)
            except _NoActivePathsSignal:
                pass
        except _BreakSignal:
            return False
        except _ContinueSignal:
            pass
        return True

    @visit.register
    def _(self, node: WhileLoop) -> None:
        escapes = self._escapes
        with self.context.control_frame(is_loop=True):
            self._visit_while(node)
            self.context.resume_broken()
        self._skip_if_no_active_paths(escapes)

    def _visit_while(self, node: WhileLoop) -> None:
        if not self._has_function_call(node.while_condition):
            self._visit_while_loop(node)
            return
        with self._expression_scope():
            original_condition = node.while_condition
            iterations = 0
            while True:
                prepared = self._prepare_expression(original_condition)
                condition = self._expression_result(self._expression_values(prepared))
                if self.context.is_mcm_dependent(condition):
                    break
                if not cast_to(BooleanLiteral, self.visit(condition)).value:
                    return
                iterations += 1
                if _MAX_LOOP_ITERATIONS > 0 and iterations > _MAX_LOOP_ITERATIONS:
                    raise RuntimeError(
                        f"While loop exceeded {_MAX_LOOP_ITERATIONS} iterations "
                        f"during static unrolling. The loop condition may never become false."
                    )
                going_on = self._visit_loop_body(node.block)
                if not (self.context.resume_continued() and going_on):
                    return

            def refresh_condition():
                with self._expression_scope():
                    prepared = self._prepare_expression(original_condition)
                    self._set_temporary_values(condition.name, self._expression_values(prepared))

            self._visit_while_loop(WhileLoop(condition, node.block), refresh_condition)

    def _visit_while_loop(self, node: WhileLoop, refresh_condition=None) -> None:
        self._uses_advanced_language_features = True
        iterations = 0
        while not (
            self.context.supports_midcircuit_measurement
            and self.context.is_mcm_dependent(node.while_condition)
        ):
            if not cast_to(BooleanLiteral, self.visit(node.while_condition)).value:
                return
            iterations += 1
            if _MAX_LOOP_ITERATIONS > 0 and iterations > _MAX_LOOP_ITERATIONS:
                raise RuntimeError(
                    f"While loop exceeded {_MAX_LOOP_ITERATIONS} iterations "
                    f"during static unrolling. The loop condition may never become false."
                )
            going_on = self._visit_loop_body(node.block)
            if not (self.context.resume_continued() and going_on):
                return

        for _ in self.context.evaluate_while_condition(node.while_condition):
            self._visit_loop_body(node.block)
            if refresh_condition is not None and self.context.resume_continued():
                refresh_condition()

    @visit.register
    def _(self, node: BreakStatement) -> None:
        raise _BreakSignal()

    @visit.register
    def _(self, node: ContinueStatement) -> None:
        raise _ContinueSignal()

    @visit.register
    def _(self, node: EndStatement) -> None:
        raise _EndSignal()

    @visit.register
    def _(self, node: AliasStatement) -> None:
        """Handle alias statements (let q1 = q, let part = q[1:2], let combined = q1 ++ q2[{0}])."""
        alias_name = node.target.name
        if (
            isinstance(node.value, IndexExpression)
            and isinstance(node.value.index, list)
            and (
                self._has_function_call(node.value.index)
                or self.context.is_mcm_dependent(node.value.index)
            )
        ):
            self._declare_alias_per_path(alias_name, node.value)
            return
        if not isinstance(node.value, Identifier) and (
            self._has_function_call(node.value) or self.context.is_mcm_dependent(node.value)
        ):
            # An index set or a concatenation with a call or a measured index: the calls run
            # once, and the qubits must be the same on every path.
            with self._expression_scope():
                value = self._prepare_expression(node.value)
                selections = [
                    self._alias_qubits(value) for _ in self.context.iter_classical_scopes(value)
                ]
            if any(selection != selections[0] for selection in selections):
                raise NotImplementedError(
                    f"Alias {alias_name} selects different qubits after different measurement "
                    "outcomes"
                )
            self._declare_alias(alias_name, selections[0], None)
            return
        if isinstance(node.value, Identifier):
            # Simple alias: let q1 = q
            target = self._qubit_alias_target(node.value) or node.value
            qubits = self.context.get_qubits(target)
        else:
            qubits = self._alias_qubits(node.value)
            # The qubits may come from several registers, so they get a register of their own.
            target = None
        self._declare_alias(alias_name, qubits, target)

    def _declare_alias(self, alias_name: str, qubits, target) -> None:
        """Declare `alias_name` for `qubits`, as the name `target` if it is one."""
        if self.context.in_global_scope:
            self.context.qubit_mapping[alias_name] = qubits
            target = target or Identifier(alias_name)
        elif target is None:
            target = self.context.add_local_qubits(alias_name, qubits)
        self.context.declare_qubit_alias(alias_name, target)

    def _declare_alias_per_path(self, alias_name: str, value: IndexExpression) -> None:
        """Declare an alias whose index calls a subroutine or depends on a measurement. The
        index is evaluated once, here. Qubits that differ between paths are not supported:
        qubit aliases are shared by all paths."""
        with self._expression_scope():
            value = copy(value)
            value.index = self._prepare_values(value.index)
            targets = [target for _, target in self._expression_values(value)]
        if any(target != targets[0] for target in targets):
            raise NotImplementedError(
                f"Alias {alias_name} selects different qubits after different measurement outcomes"
            )
        target = targets[0]
        if isinstance(target, IndexedIdentifier):
            (index,) = target.indices
            target = IndexExpression(target.name, index)
        self.visit(AliasStatement(Identifier(alias_name), target))

    def _alias_qubits(self, value) -> tuple[int, ...]:
        """The qubits of the value of an alias: a name, an index of a name, or a concatenation
        of these."""
        if isinstance(value, Concatenation):
            return self._alias_qubits(value.lhs) + self._alias_qubits(value.rhs)
        if isinstance(value, Identifier):
            return tuple(self.context.get_qubits(self._qubit_alias_target(value) or value))
        if isinstance(value, IndexExpression) and isinstance(value.collection, Identifier):
            index = value.index
            if isinstance(index, DiscreteSet):
                index = DiscreteSet([self.visit(v) for v in index.values])
            indexed = IndexedIdentifier(value.collection, [index])
            return tuple(self.context.get_qubits(self._resolve_qubits(indexed)))
        raise NotImplementedError(f"Alias with {type(value).__name__} is not supported")

    @visit.register
    def _(self, node: Include) -> None:
        self._uses_advanced_language_features = True
        with open(node.filename, encoding="utf-8") as f:
            self.visit(parse(f.read()))

    @visit.register
    def _(self, node: Pragma) -> None:
        match self.context.parse_pragma(command := node.command):
            case parsed if command.startswith("braket result"):
                if not parsed:
                    raise TypeError(f"Result type {command.split()[2]} is not supported.")
                self.context.add_result(parsed)
            case unitary, target if command.startswith("braket unitary"):
                self.context.add_custom_unitary(unitary, target)
            case matrices, target if command.startswith("braket noise kraus"):
                self.context.add_kraus_instruction(matrices, target)
            case noise, target, probabilities if command.startswith("braket noise"):
                self.context.add_noise_instruction(noise, target, probabilities)
            case _:
                if command.startswith("braket verbatim"):
                    self.context.in_verbatim_box = True
                else:
                    raise NotImplementedError(f"Pragma '{command}' is not supported")

    @visit.register
    def _(self, node: SubroutineDefinition) -> None:
        self._uses_advanced_language_features = True
        # todo: explicitly handle references to existing variables
        # either by throwing an error or evaluating the closure.
        # currently, the implementation does not consider the values
        # of current-scope variables used inside of the function
        # at the time of function definition, and relies on their values
        # at the time of execution. This is incorrect, but currently an
        # edge case and known limitation. More effort can be invested here
        # if this functionality is prioritized.
        self.context.add_subroutine(node.name.name, node)

    @visit.register
    def _(self, node: FunctionCall) -> QASMNode | None:
        self._uses_advanced_language_features = True
        function_name = node.name.name
        if function_name in builtin_functions:
            return builtin_functions[function_name](*self.visit(node.arguments))
        function_def = self.context.get_subroutine_definition(function_name)
        values = []
        for _ in self.context.iter_classical_scopes(node.arguments):
            arguments = self.visit(deepcopy(node.arguments))
            values.extend(self._call_subroutine(function_def, node.arguments, arguments))
        return self._expression_result(values) if values else None

    def _call_subroutine(self, function_def, argument_nodes, arguments):
        returned_values = []
        array_values = []
        with self.context.enter_scope():
            for arg_passed, arg_defined in zip(arguments, function_def.arguments):
                if isinstance(arg_defined, ClassicalArgument):
                    arg_name = arg_defined.name.name
                    arg_type = arg_defined.type
                    arg_const = arg_defined.access == AccessControl.const
                    arg_value = deepcopy(arg_passed)

                    self.context.declare_variable(arg_name, arg_type, arg_value, arg_const)

                else:  # QuantumArgument
                    qubit_name = get_identifier_name(arg_defined.name)
                    self.context.declare_qubit_alias(qubit_name, arg_passed)

            with self.context.control_frame(is_loop=False):
                try:
                    for statement in deepcopy(function_def.body):
                        self.visit(statement)
                except _ReturnSignal as signal:
                    returned_values = signal.values
                except _EndSignal as signal:
                    self._escape(signal)
                except _NoActivePathsSignal:
                    pass
                returned_values = self.context.resume_returned() + returned_values

            for arg_passed, arg_defined in zip(argument_nodes, function_def.arguments):
                if isinstance(arg_defined, ClassicalArgument) and isinstance(
                    arg_defined.type, ArrayReferenceType
                ):
                    if isinstance(arg_passed, IndexExpression):
                        identifier = IndexedIdentifier(arg_passed.collection, [arg_passed.index])
                        identifier.indices = self.visit(identifier.indices)
                    else:
                        identifier = arg_passed
                    array_values.append((identifier, self._expression_values(arg_defined.name)))

        # Restore caller bindings before copying reference arguments back. The
        # caller and parameter may legally have identical names.
        for identifier, values in array_values:
            by_path = dict(values)
            for _ in self.context.iter_classical_scopes(identifier):
                path = self.context.active_paths[0] if self.context.active_paths else None
                self.context.update_value(identifier, by_path[path])
                self.context.track_mcm_dependency(get_identifier_name(identifier), identifier)
        return returned_values

    @contextmanager
    def _expression_scope(self):
        start = len(self._expression_temporaries)
        try:
            yield
        finally:
            for name in self._expression_temporaries[start:]:
                self.context.discard_temporary(name)
            del self._expression_temporaries[start:]

    def _expression_values(self, expression):
        values = []
        for _ in self.context.iter_classical_scopes(expression):
            value = self.visit(deepcopy(expression))
            paths = self.context.active_paths
            values.extend((path, deepcopy(value)) for path in paths)
            if not paths:
                values.append((None, value))
        return values

    def _expression_result(self, values):
        first = values[0][1]
        if all(value == first for _, value in values):
            return first
        # These names cannot occur in source. Ordinary per-path bindings keep
        # results alive only until the enclosing expression has consumed them.
        name = f"@call_result_{self._next_expression_temporary}"
        self._next_expression_temporary += 1
        self._expression_temporaries.append(name)
        self.context.declare_temporary(name, first)
        self._set_temporary_values(name, values)
        return Identifier(name)

    def _set_temporary_values(self, name, values):
        for path, value in values:
            variable = path.get_variable(name) if path is not None else None
            if variable is not None:
                variable.value = value
            else:
                self.context.update_value(Identifier(name), value)
        self.context.mark_mcm_dependent(name)

    def _prepare_values(self, expressions, later=()):
        """Preserve each value before a following operand can change its inputs."""
        prepared = []
        for index, expression in enumerate(expressions):
            value = self._prepare_expression(expression)
            following = expressions[index + 1 :] + list(later)
            if self._has_function_call(following):
                value = self._expression_result(self._expression_values(value))
            prepared.append(value)
        return prepared

    def _prepare_modifiers(self, modifiers, later=()):
        arguments = self._prepare_values([modifier.argument for modifier in modifiers], later)
        prepared = []
        for modifier, argument in zip(modifiers, arguments, strict=True):
            modifier = copy(modifier)
            modifier.argument = argument
            prepared.append(modifier)
        return prepared

    def _prepare_reference(self, expression, later=()):
        """Freeze reference indices, not the referenced array or qubit value."""
        expression = copy(expression)
        if isinstance(expression, IndexExpression):
            if isinstance(expression.index, list):
                expression.index = self._prepare_values(expression.index, later)
            else:
                expression.index = self._prepare_values([expression.index], later)[0]
            expression.collection = self._prepare_reference(expression.collection, later)
        elif isinstance(expression, IndexedIdentifier):
            prepared = []
            for index, indices in enumerate(expression.indices):
                following = expression.indices[index + 1 :] + list(later)
                if isinstance(indices, list):
                    indices = self._prepare_values(indices, following)
                else:
                    indices = self._prepare_values([indices], following)[0]
                prepared.append(indices)
            expression.indices = prepared
        return expression

    def _prepare_expression(self, expression):
        """Execute calls once, retaining per-path results in temporary bindings."""
        if not self._has_function_call(expression):
            return expression
        if isinstance(expression, list):
            return [self._prepare_expression(item) for item in expression]
        if not isinstance(expression, QASMNode):
            return expression
        expression = deepcopy(expression)
        if isinstance(expression, FunctionCall):
            prepared = []
            definition = None
            if expression.name.name not in builtin_functions:
                definition = self.context.get_subroutine_definition(expression.name.name)
            for index, argument in enumerate(expression.arguments):
                parameter = definition.arguments[index] if definition else None
                by_reference = parameter is not None and (
                    not isinstance(parameter, ClassicalArgument)
                    or isinstance(parameter.type, ArrayReferenceType)
                )
                later = expression.arguments[index + 1 :]
                value = (
                    self._prepare_reference(argument, later)
                    if by_reference
                    else self._prepare_values([argument], later)[0]
                )
                prepared.append(value)
            expression.arguments = prepared
            if expression.name.name in builtin_functions:
                return self._expression_result(self._expression_values(expression))
            return self.visit(expression)
        if isinstance(expression, BinaryExpression):
            if expression.op in (BinaryOperator["&&"], BinaryOperator["||"]) and (
                self._has_function_call(expression.rhs)
            ):
                return self._prepare_short_circuit(expression)
            expression.lhs, expression.rhs = self._prepare_values([expression.lhs, expression.rhs])
            return expression
        if isinstance(expression, RangeDefinition):
            # The bounds run in the order they are written: start, step, end.
            expression.start, expression.step, expression.end = self._prepare_values(
                [expression.start, expression.step, expression.end]
            )
            return expression
        if isinstance(expression, (ArrayLiteral, DiscreteSet)):
            expression.values = self._prepare_values(expression.values)
            return expression
        if isinstance(expression, (IndexExpression, IndexedIdentifier)):
            return self._prepare_reference(expression)
        for field in fields(expression):
            if field.name == "span":
                continue
            value = getattr(expression, field.name)
            if isinstance(value, QASMNode):
                setattr(expression, field.name, self._prepare_expression(value))
            elif isinstance(value, list):
                setattr(expression, field.name, [self._prepare_expression(item) for item in value])
        return expression

    def _prepare_short_circuit(self, expression: BinaryExpression) -> Identifier:
        """Evaluate ``a && b`` or ``a || b`` into a temporary, evaluating ``b`` only on the paths
        where ``a`` does not decide the result."""
        lhs = self._prepare_expression(expression.lhs)
        values = [
            (path, cast_to(BooleanLiteral, value)) for path, value in self._expression_values(lhs)
        ]
        name = f"@call_result_{self._next_expression_temporary}"
        self._next_expression_temporary += 1
        self._expression_temporaries.append(name)
        self.context.declare_temporary(name, values[0][1])
        self._set_temporary_values(name, values)
        result = Identifier(name)
        undecided = (
            result
            if expression.op == BinaryOperator["&&"]
            else UnaryExpression(UnaryOperator["!"], result)
        )
        assignment = ClassicalAssignment(
            result, getattr(AssignmentOperator, "="), Cast(BoolType(), expression.rhs)
        )
        self.visit(BranchingStatement(undecided, [assignment], []))
        return result

    @staticmethod
    def _has_function_call(expression):
        if isinstance(expression, FunctionCall):
            return True
        if isinstance(expression, list):
            return any(Interpreter._has_function_call(item) for item in expression)
        return isinstance(expression, QASMNode) and any(
            Interpreter._has_function_call(getattr(expression, field.name))
            for field in fields(expression)
            if field.name != "span"
        )

    @visit.register
    def _(self, node: ReturnStatement) -> None:
        self._uses_advanced_language_features = True
        values = []
        if isinstance(node.expression, QuantumMeasurement):
            # `return measure q;` runs as `bit r = measure q; return r;`, r fresh.
            size = len(self.context.get_qubits(self._resolve_qubits(node.expression.qubit)))
            name = Identifier(f"@measure_result_{self._next_expression_temporary}")
            self._next_expression_temporary += 1
            bit_type = BitType(IntegerLiteral(size) if size > 1 else None)
            self.visit(ClassicalDeclaration(bit_type, name, node.expression))
            node = ReturnStatement(name)
        if node.expression is not None:
            with self._expression_scope():
                expression = self._prepare_expression(node.expression)
                values = self._expression_values(expression)
        raise _ReturnSignal(values)

    @visit.register
    def _(self, node: SizeOf) -> IntegerLiteral:
        self._uses_advanced_language_features = True
        target = self.visit(node.target)
        index = self.visit(node.index)
        return builtin_functions["sizeof"](target, index)

    def handle_builtin_gate(
        self,
        gate_name: str,
        arguments: list[FloatLiteral],
        qubits: list[Identifier | IndexedIdentifier],
        modifiers: list[QuantumGateModifier],
    ) -> None:
        """Add unitary operation to the circuit"""
        self.context.add_builtin_gate(
            gate_name,
            arguments,
            qubits,
            modifiers,
        )

    def handle_phase(self, phase: FloatLiteral, qubits: Iterable[int] | None = None) -> None:
        """Add quantum phase operation to the circuit"""
        self.context.add_phase(phase, qubits)

    @staticmethod
    def _condition_needs_visit(condition) -> bool:
        """Check if a branching condition contains any node that requires
        full interpreter evaluation (e.g., FunctionCall, SizeOf).

        Recursively walks the AST. Returns True if any node is not in the
        set of types that a context's lightweight _evaluate_expression can handle.
        """
        if not isinstance(condition, QASMNode):
            return False
        if not isinstance(condition, _EVALUABLE):
            return True
        if isinstance(condition, Cast):
            # The target type is not an expression to evaluate.
            return Interpreter._condition_needs_visit(condition.argument)
        return any(
            Interpreter._condition_needs_visit(getattr(condition, f.name))
            for f in fields(condition)
            if f.name != "span"
        )


class VerbatimBoxDelimiter(StrEnum):
    START_VERBATIM = "StartVerbatim"
    END_VERBATIM = "EndVerbatim"
