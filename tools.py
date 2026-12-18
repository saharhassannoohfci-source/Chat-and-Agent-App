"""Tool implementations and their JSON schemas (OpenAI-compatible format)."""
import ast
import json
import operator
from datetime import datetime, timezone
from pathlib import Path

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None

# ---------- 1. Calculator (safe: walks the AST, never calls eval) ----------
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _BIN[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    try:
        return str(_eval(ast.parse(expression.strip(), mode="eval")))
    except ZeroDivisionError:
        return "Error: division by zero"
    except Exception as e:
        return f"Error: {e}"


# ---------- 2. Lookup over a small JSON file ----------
_ORDERS = json.loads((Path(__file__).parent / "orders.json").read_text())


def lookup_order(order_id: str) -> str:
    order = _ORDERS.get(order_id.strip().upper())
    return json.dumps(order) if order else f"No order found with id '{order_id}'"


# ---------- 3. Current date and time ----------
def get_current_datetime(timezone_name: str = "UTC") -> str:
    try:
        tz = ZoneInfo(timezone_name) if ZoneInfo else timezone.utc
        return datetime.now(tz).strftime("%A, %Y-%m-%d %H:%M:%S %Z")
    except Exception:
        return f"Error: unknown timezone '{timezone_name}'. Use e.g. 'UTC' or 'Africa/Cairo'."


REGISTRY = {
    "calculator": lambda a: calculator(a["expression"]),
    "lookup_order": lambda a: lookup_order(a["order_id"]),
    "get_current_datetime": lambda a: get_current_datetime(a.get("timezone", "UTC")),
}

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression using + - * / // % ** and parentheses.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "e.g. '(12.5 + 3) * 4'"}},
            "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "lookup_order",
        "description": "Look up a customer order by id (like 'A1001') and return its status, items and total.",
        "parameters": {"type": "object", "properties": {
            "order_id": {"type": "string", "description": "The order id, e.g. 'A1001'"}},
            "required": ["order_id"]}}},
    {"type": "function", "function": {
        "name": "get_current_datetime",
        "description": "Get the current date and time in a given IANA timezone.",
        "parameters": {"type": "object", "properties": {
            "timezone": {"type": "string", "description": "IANA name, e.g. 'Africa/Cairo'. Defaults to UTC."}},
            "required": []}}},
]


def run_tool(name: str, arguments: str) -> str:
    """Execute a tool call coming from the model; never raises."""
    if name not in REGISTRY:
        return f"Error: unknown tool '{name}'"
    try:
        args = json.loads(arguments) if arguments else {}
        return REGISTRY[name](args)
    except Exception as e:
        return f"Error running {name}: {e}"
