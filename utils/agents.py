"""Tiny agent helpers used in the agentic AI notebooks."""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from typing import Callable


@dataclass
class Tool:
    name: str
    description: str
    function: Callable[[str], str]


class SafeCalculator(ast.NodeVisitor):
    """Evaluate basic arithmetic without exposing Python eval."""

    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def visit_Expression(self, node):
        return self.visit(node.body)

    def visit_Constant(self, node):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers are allowed")

    def visit_BinOp(self, node):
        op_type = type(node.op)
        if op_type not in self.operators:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        return self.operators[op_type](self.visit(node.left), self.visit(node.right))

    def visit_UnaryOp(self, node):
        op_type = type(node.op)
        if op_type not in self.operators:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        return self.operators[op_type](self.visit(node.operand))

    def generic_visit(self, node):
        raise ValueError(f"Unsupported expression: {type(node).__name__}")


def safe_calculate(expression: str) -> str:
    """Return the result of a simple arithmetic expression."""
    tree = ast.parse(expression, mode="eval")
    result = SafeCalculator().visit(tree)
    return str(result)


def keyword_memory_search(memory: list[str], query: str, limit: int = 3) -> str:
    """Return memory items that share words with the query."""
    query_terms = set(query.lower().split())
    scored = []
    for item in memory:
        score = len(query_terms & set(item.lower().split()))
        if score:
            scored.append((score, item))
    scored.sort(reverse=True)
    if not scored:
        return "No relevant memory found."
    return "\n".join(item for _, item in scored[:limit])

