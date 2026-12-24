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

"""
Evaluating expressions
"""

import sympy

from ..parser.openqasm_ast import (
    AngleLiteral,
    ArrayLiteral,
    AssignmentOperator,
    BinaryOperator,
    BooleanLiteral,
    FloatLiteral,
    IntegerLiteral,
    SymbolLiteral,
    UnaryOperator,
)
from .builtins import BuiltinConstants, BuiltinFunctions
from .casting import LiteralType, convert_bool_array_to_string


def _divide_towards_zero(x: int, y: int) -> int:
    """Integer division as in C99: the quotient is rounded towards zero."""
    quotient = abs(x) // abs(y)
    return quotient if (x < 0) == (y < 0) else -quotient


def _integer_power(x: int, y: int) -> int:
    """Integer power, rounded towards zero for a negative exponent: 0 unless x is 1 or -1."""
    if y >= 0:
        return x**y
    if x == 0:
        raise ZeroDivisionError("0 cannot be raised to a negative power")
    return x**-y if abs(x) == 1 else 0


def _shift_bits(x: ArrayLiteral, k: int) -> ArrayLiteral:
    """Shift a bit register by k places towards higher indices (k < 0: lower), filling with zeros.
    Element i is bit i; bits shifted off the end are lost, so the width stays."""
    n = len(x.values)
    zeros = [BooleanLiteral(False)] * min(abs(k), n)
    if k >= 0:
        return ArrayLiteral(zeros + x.values[: max(n - k, 0)])
    return ArrayLiteral(x.values[min(-k, n) :] + zeros)


operator_maps = {
    IntegerLiteral: {
        # returns int
        getattr(BinaryOperator, "+"): lambda x, y: IntegerLiteral(x.value + y.value),
        getattr(BinaryOperator, "-"): lambda x, y: IntegerLiteral(x.value - y.value),
        getattr(BinaryOperator, "*"): lambda x, y: IntegerLiteral(x.value * y.value),
        # As C99: `/` rounds towards zero and `%` takes the sign of the dividend.
        getattr(BinaryOperator, "/"): lambda x, y: IntegerLiteral(
            _divide_towards_zero(x.value, y.value)
        ),
        getattr(BinaryOperator, "%"): lambda x, y: IntegerLiteral(
            x.value - y.value * _divide_towards_zero(x.value, y.value)
        ),
        getattr(BinaryOperator, "**"): lambda x, y: IntegerLiteral(
            _integer_power(x.value, y.value)
        ),
        getattr(UnaryOperator, "-"): lambda x: IntegerLiteral(-x.value),
        # Bitwise and, or, xor do not depend on the width: the low bits of the result depend only
        # on the low bits of the operands. `~` and shifts do, and the width is not known here.
        getattr(BinaryOperator, "&"): lambda x, y: IntegerLiteral(x.value & y.value),
        getattr(BinaryOperator, "|"): lambda x, y: IntegerLiteral(x.value | y.value),
        getattr(BinaryOperator, "^"): lambda x, y: IntegerLiteral(x.value ^ y.value),
        # returns bool
        getattr(BinaryOperator, ">"): lambda x, y: BooleanLiteral(x.value > y.value),
        getattr(BinaryOperator, "<"): lambda x, y: BooleanLiteral(x.value < y.value),
        getattr(BinaryOperator, ">="): lambda x, y: BooleanLiteral(x.value >= y.value),
        getattr(BinaryOperator, "<="): lambda x, y: BooleanLiteral(x.value <= y.value),
        getattr(BinaryOperator, "=="): lambda x, y: BooleanLiteral(x.value == y.value),
        getattr(BinaryOperator, "!="): lambda x, y: BooleanLiteral(x.value != y.value),
    },
    FloatLiteral: {
        # returns real
        getattr(BinaryOperator, "+"): lambda x, y: FloatLiteral(x.value + y.value),
        getattr(BinaryOperator, "-"): lambda x, y: FloatLiteral(x.value - y.value),
        getattr(BinaryOperator, "*"): lambda x, y: FloatLiteral(x.value * y.value),
        getattr(BinaryOperator, "/"): lambda x, y: FloatLiteral(x.value / y.value),
        getattr(BinaryOperator, "**"): lambda x, y: FloatLiteral(x.value**y.value),
        getattr(UnaryOperator, "-"): lambda x: FloatLiteral(-x.value),
        # returns bool
        getattr(BinaryOperator, ">"): lambda x, y: BooleanLiteral(x.value > y.value),
        getattr(BinaryOperator, "<"): lambda x, y: BooleanLiteral(x.value < y.value),
        getattr(BinaryOperator, ">="): lambda x, y: BooleanLiteral(x.value >= y.value),
        getattr(BinaryOperator, "<="): lambda x, y: BooleanLiteral(x.value <= y.value),
        getattr(BinaryOperator, "=="): lambda x, y: BooleanLiteral(x.value == y.value),
        getattr(BinaryOperator, "!="): lambda x, y: BooleanLiteral(x.value != y.value),
    },
    SymbolLiteral: {
        # returns real
        getattr(BinaryOperator, "+"): lambda x, y: SymbolLiteral(x.value + y.value),
        getattr(BinaryOperator, "-"): lambda x, y: SymbolLiteral(x.value - y.value),
        getattr(BinaryOperator, "*"): lambda x, y: SymbolLiteral(x.value * y.value),
        getattr(BinaryOperator, "/"): lambda x, y: SymbolLiteral(x.value / y.value),
        getattr(BinaryOperator, "**"): lambda x, y: SymbolLiteral(x.value**y.value),
        getattr(UnaryOperator, "-"): lambda x: SymbolLiteral(-x.value),
        # returns bool, for values that are numbers, such as angles. They are compared as
        # floats: an exact `pi / 5` and the float it rounds to are the same angle.
        getattr(BinaryOperator, "=="): lambda x, y: BooleanLiteral(
            float(x.value) == float(y.value)
        ),
        getattr(BinaryOperator, "!="): lambda x, y: BooleanLiteral(
            float(x.value) != float(y.value)
        ),
        getattr(BinaryOperator, "<"): lambda x, y: BooleanLiteral(float(x.value) < float(y.value)),
        getattr(BinaryOperator, ">"): lambda x, y: BooleanLiteral(float(x.value) > float(y.value)),
        getattr(BinaryOperator, "<="): lambda x, y: BooleanLiteral(
            float(x.value) <= float(y.value)
        ),
        getattr(BinaryOperator, ">="): lambda x, y: BooleanLiteral(
            float(x.value) >= float(y.value)
        ),
    },
    BooleanLiteral: {
        # returns bool
        getattr(BinaryOperator, "&"): lambda x, y: BooleanLiteral(x.value and y.value),
        getattr(BinaryOperator, "|"): lambda x, y: BooleanLiteral(x.value or y.value),
        getattr(BinaryOperator, "^"): lambda x, y: BooleanLiteral(x.value ^ y.value),
        getattr(BinaryOperator, "&&"): lambda x, y: BooleanLiteral(x.value and y.value),
        getattr(BinaryOperator, "||"): lambda x, y: BooleanLiteral(x.value or y.value),
        getattr(BinaryOperator, ">"): lambda x, y: BooleanLiteral(x.value > y.value),
        getattr(BinaryOperator, "<"): lambda x, y: BooleanLiteral(x.value < y.value),
        getattr(BinaryOperator, ">="): lambda x, y: BooleanLiteral(x.value >= y.value),
        getattr(BinaryOperator, "<="): lambda x, y: BooleanLiteral(x.value <= y.value),
        getattr(BinaryOperator, "=="): lambda x, y: BooleanLiteral(x.value == y.value),
        getattr(BinaryOperator, "!="): lambda x, y: BooleanLiteral(x.value != y.value),
        getattr(UnaryOperator, "!"): lambda x: BooleanLiteral(not x.value),
    },
    # Array literals are only used to store bit registers
    ArrayLiteral: {
        # returns array
        getattr(BinaryOperator, "&"): lambda x, y: ArrayLiteral(
            [BooleanLiteral(xv.value and yv.value) for xv, yv in zip(x.values, y.values)]
        ),
        getattr(BinaryOperator, "|"): lambda x, y: ArrayLiteral(
            [BooleanLiteral(xv.value or yv.value) for xv, yv in zip(x.values, y.values)]
        ),
        getattr(BinaryOperator, "^"): lambda x, y: ArrayLiteral(
            [BooleanLiteral(xv.value ^ yv.value) for xv, yv in zip(x.values, y.values)]
        ),
        # Element i is bit i, so a left shift moves bits to higher indices.
        getattr(BinaryOperator, "<<"): lambda x, y: _shift_bits(x, y.value),
        getattr(BinaryOperator, ">>"): lambda x, y: _shift_bits(x, -y.value),
        getattr(UnaryOperator, "~"): lambda x: ArrayLiteral(
            [BooleanLiteral(not v.value) for v in x.values]
        ),
        # returns bool
        getattr(BinaryOperator, ">"): lambda x, y: BooleanLiteral(
            convert_bool_array_to_string(x) > convert_bool_array_to_string(y)
        ),
        getattr(BinaryOperator, "<"): lambda x, y: BooleanLiteral(
            convert_bool_array_to_string(x) < convert_bool_array_to_string(y)
        ),
        getattr(BinaryOperator, ">="): lambda x, y: BooleanLiteral(
            convert_bool_array_to_string(x) >= convert_bool_array_to_string(y)
        ),
        getattr(BinaryOperator, "<="): lambda x, y: BooleanLiteral(
            convert_bool_array_to_string(x) <= convert_bool_array_to_string(y)
        ),
        getattr(BinaryOperator, "=="): lambda x, y: BooleanLiteral(
            convert_bool_array_to_string(x) == convert_bool_array_to_string(y)
        ),
        getattr(BinaryOperator, "!="): lambda x, y: BooleanLiteral(
            convert_bool_array_to_string(x) != convert_bool_array_to_string(y)
        ),
        getattr(UnaryOperator, "!"): lambda x: BooleanLiteral(not any(v.value for v in x.values)),
    },
}

type_hierarchy = (
    BooleanLiteral,
    IntegerLiteral,
    FloatLiteral,
    ArrayLiteral,
    SymbolLiteral,
)


builtin_constants = {
    "pi": BuiltinConstants.PI.value,
    "π": BuiltinConstants.PI.value,
    "tau": BuiltinConstants.TAU.value,
    "τ": BuiltinConstants.TAU.value,
    "euler": BuiltinConstants.E.value,
    "ℇ": BuiltinConstants.E.value,
}


builtin_functions = {
    function_name: getattr(BuiltinFunctions, function_name)
    for function_name in dir(BuiltinFunctions)
    if not function_name.startswith("__")
}


def resolve_type_hierarchy(x: LiteralType, y: LiteralType) -> type[LiteralType]:
    """Determine output type of expression, for example: 1 + 1.0 == 2.0"""
    return max(
        SymbolLiteral if isinstance(x, SymbolLiteral) else type(x),
        SymbolLiteral if isinstance(y, SymbolLiteral) else type(y),
        key=type_hierarchy.index,
    )


def _wraps_as_angle(lhs: LiteralType, rhs: LiteralType, op: BinaryOperator) -> bool:
    """Whether the result is an angle, taken modulo 2π: a sum or difference with an angle, and an
    angle multiplied by or divided by a number. The ratio of two angles is a `uint`."""
    left, right = isinstance(lhs, AngleLiteral), isinstance(rhs, AngleLiteral)
    if op in (getattr(BinaryOperator, "+"), getattr(BinaryOperator, "-")):
        return left or right
    if op == getattr(BinaryOperator, "*"):
        return left != right
    if op == getattr(BinaryOperator, "/"):
        return left and not right
    return False


# Angles without a width are divided by one another as `angle[64]`.
_ANGLE_RATIO_BITS = 64


def _angle_bits(value) -> int:
    """The bits of an angle as an `angle[64]`: the integer nearest to value / 2π · 2⁶⁴, ties to
    even, modulo 2⁶⁴."""
    scaled = sympy.sympify(value) * 2**_ANGLE_RATIO_BITS / (2 * sympy.pi)
    bits = int(sympy.floor(scaled))
    excess = sympy.sympify(scaled - bits - sympy.Rational(1, 2))
    if excess.is_positive or (excess.is_zero and bits % 2 == 1):
        bits += 1
    return bits % 2**_ANGLE_RATIO_BITS


def _angle_ratio(lhs: AngleLiteral, rhs: AngleLiteral) -> IntegerLiteral:
    """The ratio of two angles: the `uint` quotient of their bits; 0 for a zero divisor."""
    divisor = _angle_bits(rhs.value)
    return IntegerLiteral(_angle_bits(lhs.value) // divisor if divisor else 0)


_COMPARISONS = {getattr(BinaryOperator, op) for op in ("<", ">", "<=", ">=", "==", "!=")}


def _as_angle(value: LiteralType) -> LiteralType:
    """A number compared with an angle, taken as an angle modulo 2π."""
    if isinstance(value, (AngleLiteral, BooleanLiteral)):
        return value
    return AngleLiteral(sympy.sympify(value.value) % (2 * sympy.pi))


def evaluate_binary_expression(
    lhs: LiteralType, rhs: LiteralType, op: BinaryOperator
) -> LiteralType:
    """Evaluate a binary expression between two literals"""
    if op in _COMPARISONS and isinstance(lhs, AngleLiteral) != isinstance(rhs, AngleLiteral):
        lhs, rhs = _as_angle(lhs), _as_angle(rhs)
    if (
        op == getattr(BinaryOperator, "/")
        and isinstance(lhs, AngleLiteral)
        and isinstance(rhs, AngleLiteral)
    ):
        return _angle_ratio(lhs, rhs)
    if _wraps_as_angle(lhs, rhs, op):
        result = evaluate_binary_expression(
            *(SymbolLiteral(x.value) if isinstance(x, AngleLiteral) else x for x in (lhs, rhs)), op
        )
        return AngleLiteral(sympy.sympify(result.value) % (2 * sympy.pi))
    result_type = resolve_type_hierarchy(lhs, rhs)
    if result_type is SymbolLiteral:
        # sympy does not take Python bools, as a bit is stored: `b * π`.
        lhs, rhs = (
            IntegerLiteral(int(x.value)) if isinstance(x, BooleanLiteral) else x for x in (lhs, rhs)
        )
    func = operator_maps[result_type].get(op)
    if not func:
        raise TypeError(f"Invalid operator {op.name} for {result_type.__name__}")
    return func(lhs, rhs)


def evaluate_unary_expression(expression: LiteralType, op: BinaryOperator) -> LiteralType:
    """Evaluate a unary expression on a literal"""
    if isinstance(expression, AngleLiteral) and op == getattr(UnaryOperator, "-"):
        return AngleLiteral(-expression.value % (2 * sympy.pi))
    expression_type = SymbolLiteral if isinstance(expression, SymbolLiteral) else type(expression)
    func = operator_maps[expression_type].get(op)
    if not func:
        raise TypeError(f"Invalid operator {op.name} for {expression_type.__name__}")
    return func(expression)


def get_operator_of_assignment_operator(assignment_operator: AssignmentOperator) -> BinaryOperator:
    """Extract the binary operator related to an assignment operator, for example: += -> +"""
    return getattr(BinaryOperator, assignment_operator.name[:-1])
