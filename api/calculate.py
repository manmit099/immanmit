"""Vercel Python serverless function: POST /api/calculate (safe AST math engine)."""
import ast
from http.server import BaseHTTPRequestHandler
import json
import math
import operator


def _fact(n):
    if n != int(n) or not 0 <= n <= 170:
        raise ValueError("factorial needs 0-170")
    return math.factorial(int(n))


def _pow(a, b):
    return math.pow(a, b)


def _cbrt(x):
    return math.copysign(abs(x) ** (1.0 / 3.0), x)


def _comb(n, k):
    if n != int(n) or k != int(k) or not (0 <= k <= n <= 1000):
        raise ValueError("comb needs 0<=k<=n<=1000")
    return float(math.comb(int(n), int(k)))


def _perm(n, k):
    if n != int(n) or k != int(k) or not (0 <= k <= n <= 170):
        raise ValueError("perm needs 0<=k<=n<=170")
    return float(math.perm(int(n), int(k)))


def _gcd(a, b):
    if a != int(a) or b != int(b):
        raise ValueError("gcd needs integers")
    return float(math.gcd(int(a), int(b)))


FUNCS = {
    "sqrt": math.sqrt,
    "cbrt": _cbrt,
    "log": math.log10,
    "ln": math.log,
    "exp": math.exp,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
    "fact": _fact,
}
FUNCS_2 = {
    "comb": _comb,
    "perm": _perm,
    "gcd": _gcd,
}
NAMES = {"pi": math.pi, "e": math.e}
OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: _pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _trig_funcs(mode="DEG"):
    if str(mode).upper() != "RAD":
        return {
            "sin": lambda x: math.sin(math.radians(x)),
            "cos": lambda x: math.cos(math.radians(x)),
            "tan": lambda x: math.tan(math.radians(x)),
            "asin": lambda x: math.degrees(math.asin(x)),
            "acos": lambda x: math.degrees(math.acos(x)),
            "atan": lambda x: math.degrees(math.atan(x)),
        }
    return {
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
    }


def calculate(text, mode="DEG", ans=0.0):
    if len(text) > 500:
        raise ValueError("expression too long")
    funcs = dict(FUNCS)
    funcs.update(_trig_funcs(mode))
    names = dict(NAMES)
    names["ans"] = float(ans)
    names["Ans"] = float(ans)

    def walk(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in names:
            return names[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](walk(n.left), walk(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](walk(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            if n.func.id in funcs and len(n.args) == 1:
                return funcs[n.func.id](walk(n.args[0]))
            if n.func.id in FUNCS_2 and len(n.args) == 2:
                return FUNCS_2[n.func.id](walk(n.args[0]), walk(n.args[1]))
        raise ValueError("not a calculation")

    result = walk(ast.parse(text.replace("^", "**"), mode="eval").body)
    return f"{result:.10g}"


class handler(BaseHTTPRequestHandler):
    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"ok": False, "error": "Invalid Content-Length."})
            return

        if length <= 0 or length > 8192:
            self._send_json(400, {"ok": False, "error": "Invalid request size."})
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"ok": False, "error": "Invalid JSON body."})
            return

        expr = str(payload.get("expression", "")).strip() if isinstance(payload, dict) else ""
        mode = str(payload.get("mode", "DEG")).upper() if isinstance(payload, dict) else "DEG"
        try:
            ans = float(payload.get("ans", 0.0)) if isinstance(payload, dict) else 0.0
        except (TypeError, ValueError):
            ans = 0.0

        try:
            value = calculate(expr, mode=mode, ans=ans)
            self._send_json(200, {"ok": True, "result": value})
        except Exception:
            self._send_json(
                400,
                {"ok": False, "error": "Math error.\nFor words, press ASK AI\n(or Ctrl+Enter)."},
            )
