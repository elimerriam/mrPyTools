"""MATLAB expressions without MATLAB: the arguments and the "User Defined" functions of
Combine/Transform Overlays.

combineTransformOverlays ``eval``s the strings typed into its dialog: each additional argument
(parseArguments: numbers, ``[1 2 3]``, ``'text'``, anonymous functions such as ``@(x)x<=.05``,
and any other word as a string) and the combine function itself (``str2func``: a function name
such as ``max``, or an anonymous function ``@(x,y)x-y``). Python cannot run MATLAB code, so this
module parses the MATLAB expression language that those fields use and evaluates it with numpy,
calling the MATLAB built-ins of :mod:`mrpytools.combine.builtins` (and the ported combine
functions) with MATLAB semantics: double precision, NaN rules, implicit expansion aligned on the
*first* dimension as MATLAB's, logical values that become doubles in arithmetic, 1-based
dimensions.

Supported: numbers (``1``, ``.5``, ``1e-3``), text (``'a''b'``, ``"a"``), ``true``/``false``/
``pi``/``NaN``/``Inf``/``eps``, matrices ``[1 2; 3 4]`` and ``[]``, ``a:b`` and ``a:d:b``, the
operators ``+ - .* ./ .\\ .^ == ~= < <= > >= & | ~ && ||`` and ``* / \\ ^ '`` where MATLAB's
matrix operation is element-wise (a scalar operand; transpose of a scalar, vector or matrix),
parentheses, calls of the functions of builtins.py and of the combine functions, anonymous
functions ``@(x,y) expr`` (calls passing nargout on to their body, as MATLAB's) and handles
``@name``.

Not supported -- each raises :class:`NotSupported` saying so, instead of computing something
else: indexing (``x(2)``, ``end``, ``x(:)``), cell arrays and structures (``{...}``, ``s.data``),
assignments, statements and other MATLAB syntax, complex numbers (``1i``, and complex *results*
such as ``sqrt(-1)``), matrix products, divisions and powers of non-scalars, arithmetic on text,
chains of three or more powers with a signed exponent (``2^-1^-2^3``) and a transpose after a
signed exponent (``2^-x'``), which MATLAB evaluates in an unusual order, and functions that
builtins.py does not have.
"""

from __future__ import annotations

import inspect
import re

import numpy as np

from ..mlab import mcolon

__all__ = ["MatlabExprError", "NotSupported", "UndefinedName", "NotEnoughInputs",
           "parse_expression", "evaluate", "str2func", "AnonymousFunction", "FunctionHandle",
           "call_function", "parse_arguments", "evalargs", "func2str", "mat2str", "num2str",
           "is_function_handle", "msize", "to_value"]


# ==============================================================================================
# errors
# ==============================================================================================
class MatlabExprError(Exception):
    """An error MATLAB would raise evaluating the expression (its message, as MATLAB's)."""
    identifier = "MATLAB:error"


class NotSupported(MatlabExprError):
    """MATLAB syntax or a function that mrPyTools cannot evaluate."""
    identifier = "mrpytools:notSupported"

    def __init__(self, what):
        super().__init__(f"{what} is not supported in mrPyTools' MATLAB expressions "
                         "(docs/differences.md, 'Combine/Transform Overlays')")


class UndefinedName(MatlabExprError):
    """MATLAB:UndefinedFunction -- an unknown variable or function."""
    identifier = "MATLAB:UndefinedFunction"

    def __init__(self, name):
        super().__init__(f"Unrecognized function or variable '{name}'.")
        self.name = name


class NotEnoughInputs(MatlabExprError):
    """MATLAB:minrhs -- a function called with too few arguments."""
    identifier = "MATLAB:minrhs"

    def __init__(self, msg="Not enough input arguments."):
        super().__init__(msg)


# ==============================================================================================
# values
# ==============================================================================================
def to_value(x):
    """A Python value as this module's MATLAB value: numbers and arrays become float (or bool)
    ndarrays, text stays str, callables stay callables, None is ``[]``."""
    if x is None:
        return np.zeros((0, 0))
    if isinstance(x, str) or callable(x):
        return x
    if isinstance(x, (bool, np.bool_)):
        return np.array(bool(x))
    a = np.asarray(x)
    if a.dtype == bool:
        return a
    if a.dtype.kind in "iuf":
        return a.astype(float, copy=False)
    if a.dtype.kind == "c":
        raise NotSupported("a complex value")
    raise NotSupported(f"a value of type {type(x).__name__}")


def msize(a) -> tuple:
    """MATLAB ``size``: at least two dimensions (a 1-d array is a 1 x n row vector), trailing
    singletons beyond the second dropped."""
    shp = list(np.shape(a))
    if len(shp) == 0:
        shp = [1, 1]
    elif len(shp) == 1:
        shp = [1, shp[0]]
    while len(shp) > 2 and shp[-1] == 1:
        shp.pop()
    return tuple(int(s) for s in shp)


def is_function_handle(x) -> bool:
    return isinstance(x, (AnonymousFunction, FunctionHandle)) or (
        callable(x) and not isinstance(x, (str, np.ndarray)))


# ==============================================================================================
# calling functions with MATLAB's nargout
# ==============================================================================================
def _accepts_nargout(fn) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return "nargout" in sig.parameters or any(
        p.kind is p.VAR_KEYWORD for p in sig.parameters.values())


def call_function(fn, args, nargout=1) -> list:
    """Call ``fn`` as MATLAB calls a function with ``nargout`` outputs; returns the list of the
    outputs (empty for nargout 0). ``fn`` is a function of this module or of builtins.py (they
    know nargout), or any Python callable: one that takes a ``nargout`` keyword gets it; its
    result is one output, or a tuple of outputs (the first ``nargout`` are taken; fewer is
    MATLAB's 'Too many output arguments')."""
    if hasattr(fn, "mcall"):
        return fn.mcall(list(args), nargout)
    if _accepts_nargout(fn):
        out = fn(*args, nargout=max(nargout, 1))
    else:
        out = fn(*args)
    return _outputs(out, nargout)


def _outputs(out, nargout) -> list:
    if nargout == 0:
        return []
    if isinstance(out, tuple):
        if len(out) < nargout:
            raise MatlabExprError("Too many output arguments.")
        return list(out[:nargout])
    if nargout > 1:
        raise MatlabExprError("Too many output arguments.")
    return [out]


class FunctionHandle:
    """``@name``: a handle to a named function (resolved when the handle is made)."""

    def __init__(self, name, fn):
        self.name = name
        self.fn = fn

    def mcall(self, args, nargout):
        return call_function(self.fn, args, nargout)

    def __call__(self, *args):
        out = self.mcall(list(args), 1)
        return out[0]

    @property
    def pointwise(self):
        return getattr(self.fn, "pointwise", None)

    def text(self):
        return "@" + self.name

    def __repr__(self):
        return f"<FunctionHandle {self.text()}>"


class AnonymousFunction:
    """``@(x,y) expr``: an anonymous function. Called with more arguments than it declares it
    raises MATLAB's 'Too many input arguments'; a declared argument that was not passed raises
    'Not enough input arguments' when it is used. With nargout > 1 the outputs of its body's
    outermost call are returned, as in MATLAB (``f = @(x)max(x); [m,i] = f(v)``)."""

    def __init__(self, params, body, resolve, source=""):
        self.params = list(params)
        self.body = body
        self.resolve = resolve
        self.source = source

    def mcall(self, args, nargout, elementwise=False):
        """Call with ``nargout`` outputs. ``elementwise``: evaluate on whole arrays what MATLAB's
        cellfun would evaluate voxel by voxel -- ``* / \\ ^`` then act element by element (as they
        do on scalars) and ``'`` is the identity; only valid when :attr:`pointwise` is true."""
        if len(args) > len(self.params):
            raise MatlabExprError("Too many input arguments.")
        env = {p: to_value(a) for p, a in zip(self.params, args)}
        for p in self.params[len(args):]:
            env[p] = _MISSING
        ev = _Evaluator(env, self.resolve, elementwise)
        if self.body[0] == "call":
            return ev.call_node(self.body, nargout)
        if nargout > 1:
            raise MatlabExprError("Too many output arguments.")
        val = ev.eval(self.body)
        return [val] if nargout else []

    def __call__(self, *args):
        return self.mcall(list(args), 1)[0]

    @property
    def nargin(self):
        return len(self.params)

    @property
    def pointwise(self) -> bool:
        """True if the body uses only element-wise operations and functions, so that evaluating
        it on whole arrays equals evaluating it element by element (cellfun)."""
        return _pointwise(self.body, set(self.params), self.resolve)

    def text(self):
        return func2str(self)

    def __repr__(self):
        return f"<AnonymousFunction {self.text()}>"


_MISSING = object()


# ==============================================================================================
# tokenizer
# ==============================================================================================
# a number; the '.' of the element-wise operators ./ .* .\ .^ .' after a number is not its
# decimal point (1./x, 2.^x, 2.'), but 1.e3 and 3. are numbers
_NUM = re.compile(r"(?:\d+(?:\.(?![*/\\^'])\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?")
_IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_OPS = (".^", ".*", "./", ".\\", ".'", "==", "~=", "!=", "<=", ">=", "&&", "||",
        "+", "-", "*", "/", "\\", "^", "<", ">", "&", "|", "~", "!", ":", "(", ")", "[", "]",
        "{", "}", ",", ";", "@", "=", ".")
_VALUE_END = ("num", "str", "ident")


def _tokenize(text):
    """Tokens (kind, value, position): 'num', 'str', 'ident', 'op', 'ws' only as the inserted
    element separators inside brackets (as ','), 'end'."""
    toks = []
    i, n = 0, len(text)
    depth = []                          # stack of '[', '{', '('
    while i < n:
        c = text[i]
        if c in " \t\r\n":
            j = i
            while j < n and text[j] in " \t\r\n":
                j += 1
            if depth and depth[-1] in "[{" and toks and _ends_value(toks[-1]) and j < n:
                nxt = text[j]
                nxt2 = text[j + 1] if j + 1 < n else ""
                starts = (nxt.isalnum() or nxt in "'\"([{@" or (nxt == "." and nxt2.isdigit())
                          or (nxt in "+-" and nxt2 not in " \t=" and nxt2 != "")
                          or (nxt in "~!" and nxt2 != "="))
                if starts:
                    toks.append(("op", ",", i))
            i = j
            continue
        if c == "%":
            break                         # a comment ends the expression
        if c.isdigit() or (c == "." and i + 1 < n and text[i + 1].isdigit()):
            m = _NUM.match(text, i)
            if m.end() < n and text[m.end()] in "ij" and not (
                    m.end() + 1 < n and (text[m.end() + 1].isalnum() or text[m.end() + 1] == "_")):
                raise NotSupported("a complex number literal")
            toks.append(("num", m.group(0), i))
            i = m.end()
            continue
        if c.isalpha():
            m = _IDENT.match(text, i)
            toks.append(("ident", m.group(0), i))
            i = m.end()
            continue
        if c == "'" or c == '"':
            transpose = (c == "'" and toks and _ends_value(toks[-1])
                         and not (depth and depth[-1] in "[{" and i > 0 and text[i - 1] in " \t"))
            if transpose:
                toks.append(("op", "'", i))
                i += 1
                continue
            j = i + 1
            buf = []
            while True:
                if j >= n:
                    raise MatlabExprError("Character vector is not terminated properly.")
                if text[j] == c:
                    if j + 1 < n and text[j + 1] == c:
                        buf.append(c)
                        j += 2
                        continue
                    break
                buf.append(text[j])
                j += 1
            toks.append(("str", "".join(buf), i))
            i = j + 1
            continue
        for op in _OPS:
            if text.startswith(op, i):
                if op == "." :
                    raise NotSupported("structure field access ('.')")
                toks.append(("op", op, i))
                if op in "([{":
                    depth.append(op)
                elif op in ")]}" and depth:
                    depth.pop()
                i += len(op)
                break
        else:
            raise MatlabExprError(f"Invalid text character: '{c}'.")
    toks.append(("end", None, n))
    return toks


def _ends_value(tok) -> bool:
    kind, val, _ = tok
    return kind in _VALUE_END or (kind == "op" and val in (")", "]", "}", "'", ".'"))


# ==============================================================================================
# parser -> AST of tuples
#   ('num', value, text) ('str', text) ('ident', name) ('paren', e) ('matrix', rows)
#   ('call', fexpr, args) ('un', op, e) ('bin', op, a, b) ('post', op, e)
#   ('colon', start, step|None, stop) ('anon', params, body, text) ('handle', name)
# ==============================================================================================
class _Parser:
    def __init__(self, text):
        self.text = text
        self.toks = _tokenize(text)
        self.i = 0

    def peek(self, k=0):
        return self.toks[self.i + k]

    def next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def accept(self, *ops):
        t = self.peek()
        if t[0] == "op" and t[1] in ops:
            self.i += 1
            return t[1]
        return None

    def expect(self, op):
        t = self.next()
        if t[0] != "op" or t[1] != op:
            raise MatlabExprError(f"Invalid expression: expected '{op}' at character {t[2] + 1} "
                                  f"of '{self.text}'.")

    def parse(self):
        e = self.expr()
        t = self.peek()
        if t[0] != "end":
            if t[0] == "op" and t[1] == "=":
                raise NotSupported("an assignment ('=')")
            if t[0] == "op" and t[1] in (",", ";"):
                raise NotSupported("several statements")
            raise MatlabExprError(f"Invalid expression at character {t[2] + 1} of '{self.text}'.")
        return e

    def expr(self):
        return self.binary_level(0)

    _LEVELS = (("||",), ("&&",), ("|",), ("&",), ("==", "~=", "!=", "<", "<=", ">", ">="))

    def binary_level(self, k):
        if k == len(self._LEVELS):
            return self.range_()
        left = self.binary_level(k + 1)
        while True:
            op = self.accept(*self._LEVELS[k])
            if op is None:
                return left
            if op == "!=":
                raise MatlabExprError("Invalid use of operator '!=': use '~=' in MATLAB.")
            left = ("bin", op, left, self.binary_level(k + 1))

    def range_(self):
        start = self.additive()
        if self.accept(":") is None:
            return start
        second = self.additive()
        if self.accept(":") is None:
            return ("colon", start, None, second)
        return ("colon", start, second, self.additive())

    def additive(self):
        left = self.multiplicative()
        while True:
            op = self.accept("+", "-")
            if op is None:
                return left
            left = ("bin", op, left, self.multiplicative())

    def multiplicative(self):
        left = self.unary()
        while True:
            op = self.accept("*", "/", "\\", ".*", "./", ".\\")
            if op is None:
                return left
            left = ("bin", op, left, self.unary())

    def unary(self):
        op = self.accept("+", "-", "~", "!")
        if op is not None:
            return ("un", "~" if op == "!" else op, self.unary())
        return self.power()

    def power(self):
        """MATLAB's precedence level 2: transposes and powers, one level, left to right -- a.^b'
        is (a.^b)', a'.^b is (a').^b, 2^3^2 is 64. The exponent may carry signs (2^-2, 2.^~x:
        MATLAB's level 3), and MATLAB evaluates those operators 'from second from the right to
        left' (its operator-precedence page): 2^-1^-2 is (2^-1)^-2 = 4, but 2^-1^-2^3 is 0.125.
        Chains of three or more powers with a signed exponent, and a transpose after a signed
        exponent, are refused rather than evaluated in a possibly different order."""
        left = self.call_chain()
        n_powers, signed = 0, False
        while True:
            t = self.peek()
            if t[0] == "op" and t[1] in ("'", ".'"):
                if signed:
                    raise NotSupported("a transpose after a power with a signed exponent (e.g. "
                                       "2^-x'; MATLAB's order of evaluation there is unusual: "
                                       "add parentheses)")
                self.next()
                left = ("post", t[1], left)
                continue
            op = self.accept("^", ".^")
            if op is None:
                return left
            operand, has_sign = self.power_operand()
            n_powers += 1
            signed = signed or has_sign
            if signed and n_powers >= 3:
                raise NotSupported("a chain of three or more powers with a signed exponent "
                                   "(e.g. 2^-1^-2^3; MATLAB evaluates these in an unusual order: "
                                   "add parentheses)")
            left = ("bin", op, left, operand)

    def power_operand(self):
        """The operand of ^ or .^: signs, then a primary with its call arguments -- no transposes,
        which apply to the whole power (level 2, left to right). Returns (node, has_sign)."""
        op = self.accept("+", "-", "~", "!")
        if op is not None:
            node, _ = self.power_operand()
            return ("un", "~" if op == "!" else op, node), True
        return self.call_chain(), False

    def call_chain(self):
        """A primary followed by call (or indexing) argument lists."""
        e = self.primary()
        while True:
            t = self.peek()
            if t[0] == "op" and t[1] == "(":
                self.next()
                e = ("call", e, self.arguments(")"))
            elif t[0] == "op" and t[1] == "{":
                raise NotSupported("cell indexing ('{...}')")
            else:
                return e

    def arguments(self, close):
        args = []
        if self.accept(close):
            return args
        while True:
            t = self.peek()
            nxt = self.peek(1)
            if t[0] == "op" and t[1] == ":" and nxt[0] == "op" and nxt[1] in (",", close):
                raise NotSupported("indexing with ':'")
            if t[0] == "ident" and t[1] == "end":
                raise NotSupported("indexing with 'end'")
            args.append(self.expr())
            if self.accept(close):
                return args
            self.expect(",")

    def primary(self):
        t = self.next()
        kind, val, pos = t
        if kind == "num":
            return ("num", float(val.replace("d", "e").replace("D", "e")), val)
        if kind == "str":
            return ("str", val)
        if kind == "ident":
            if val == "end":
                raise NotSupported("'end'")
            return ("ident", val)
        if kind == "op":
            if val == "(":
                e = self.expr()
                self.expect(")")
                return ("paren", e)
            if val == "[":
                return self.matrix()
            if val == "{":
                raise NotSupported("cell arrays ('{...}')")
            if val == "@":
                return self.handle(pos)
        if kind == "end":
            raise MatlabExprError(f"Invalid expression: '{self.text}' ends too early.")
        raise MatlabExprError(f"Invalid expression at character {pos + 1} of '{self.text}'.")

    def matrix(self):
        rows, row = [], []
        if self.accept("]"):
            return ("matrix", [])
        while True:
            if self.accept(";"):
                rows.append(row)
                row = []
                if self.accept("]"):
                    break
                continue
            if self.accept("]"):
                rows.append(row)
                break
            row.append(self.expr())
            self.accept(",")
        return ("matrix", [r for r in rows if r] if any(rows) else [])

    def handle(self, pos):
        t = self.peek()
        if t[0] == "ident":
            self.next()
            return ("handle", t[1])
        self.expect("(")
        params = []
        if not self.accept(")"):
            while True:
                t = self.next()
                if t[0] != "ident":
                    raise MatlabExprError("Invalid anonymous function parameter list.")
                params.append(t[1])
                if self.accept(")"):
                    break
                self.expect(",")
        start = self.peek()[2]
        body = self.expr()
        end = self.peek()[2]
        return ("anon", params, body, self.text[pos:end])


def parse_expression(text):
    """The AST of the MATLAB expression ``text`` (raises MatlabExprError / NotSupported)."""
    if not isinstance(text, str):
        raise TypeError("a MATLAB expression must be text")
    return _Parser(text).parse()


# ==============================================================================================
# evaluation
# ==============================================================================================
_CONSTANTS = {"pi": np.pi, "NaN": np.nan, "nan": np.nan, "Inf": np.inf, "inf": np.inf,
              "eps": np.finfo(float).eps, "true": True, "false": False}


def default_resolve(name):
    """The function called ``name``: a MATLAB built-in of builtins.py, then a combine function
    (the ported ones, plugins', and those in the overlayCombineTransformPaths folders)."""
    from . import builtins as B
    fn = B.BUILTINS.get(name)
    if fn is not None:
        return fn
    from . import functions as F
    return F.find_combine_function(name, required=False)


def evaluate(text, env=None, resolve=None):
    """Evaluate the MATLAB expression ``text`` with the variables ``env`` (name -> value)."""
    return _Evaluator({k: to_value(v) for k, v in (env or {}).items()},
                      resolve or default_resolve).eval(parse_expression(text))


def str2func(text, resolve=None):
    """MATLAB ``str2func``: an anonymous function for '@(...) ...', a handle to the named
    function otherwise (UndefinedName if there is none)."""
    resolve = resolve or default_resolve
    s = str(text).strip()
    if s.startswith("@"):
        node = parse_expression(s)
        if node[0] == "anon":
            return AnonymousFunction(node[1], node[2], resolve, node[3])
        if node[0] == "handle":
            s = node[1]
        else:
            raise MatlabExprError(f"Invalid function handle '{text}'.")
    if not _IDENT.fullmatch(s):
        raise MatlabExprError(f"Invalid function name '{text}'.")
    fn = resolve(s)
    if fn is None:
        raise UndefinedName(s)
    return FunctionHandle(s, fn)


def _num(x) -> np.ndarray:
    """A numeric operand: bool becomes double (MATLAB arithmetic on logicals)."""
    if isinstance(x, str):
        raise NotSupported("arithmetic on text")
    if is_function_handle(x):
        raise MatlabExprError("Operator is not supported for operands of type 'function_handle'.")
    a = np.asarray(x)
    if a.dtype == bool:
        return a.astype(float)
    if a.dtype.kind == "c":
        raise NotSupported("a complex value")
    return a.astype(float, copy=False)


def align(*arrays):
    """MATLAB's implicit expansion: dimensions aligned on the first (a row vector is 1 x n), not on
    the last as numpy's; raises MATLAB's error for incompatible sizes. Returns the arrays reshaped
    so that numpy broadcasting does what MATLAB does."""
    shapes = []
    for a in arrays:
        s = list(np.shape(a))
        if len(s) == 1:
            s = [1, s[0]]
        shapes.append(s)
    nd = max(len(s) for s in shapes)
    out = []
    for a, s in zip(arrays, shapes):
        s = s + [1] * (nd - len(s))
        out.append(np.reshape(a, s) if np.ndim(a) else np.asarray(a))
    try:
        np.broadcast_shapes(*[np.shape(o) for o in out])
    except ValueError:
        raise MatlabExprError("Arrays have incompatible sizes for this operation.") from None
    return out


def to_logical(x, what="operand"):
    """MATLAB's conversion to logical: NaN is an error."""
    if isinstance(x, str):
        raise NotSupported(f"text as a logical {what}")
    a = np.asarray(x)
    if a.dtype == bool:
        return a
    a = _num(a)
    if np.isnan(a).any():
        raise MatlabExprError("NaN's cannot be converted to logicals.")
    return a != 0


def _is_scalar(a) -> bool:
    return np.size(a) == 1


def _complex_check(result, what):
    if np.iscomplexobj(result):
        raise NotSupported(f"a complex result ({what})")
    return result


def power(a, b):
    """MATLAB ``a.^b`` for real operands; a negative base with a non-integer exponent is complex
    in MATLAB: not supported (raises)."""
    a, b = align(_num(a), _num(b))
    with np.errstate(all="ignore"):
        bad = (a < 0) & (b != np.floor(b)) & np.isfinite(b)
        if np.any(bad):
            raise NotSupported("a complex result (a negative number to a non-integer power)")
        return np.power(a, b)


def _binary(op, x, y):
    if op in ("&&", "||"):
        raise AssertionError("short-circuit operators are evaluated lazily")
    if op in ("==", "~=", "<", "<=", ">", ">="):
        a, b = align(_num(x), _num(y))
        with np.errstate(invalid="ignore"):
            return {"==": np.equal, "~=": np.not_equal, "<": np.less, "<=": np.less_equal,
                    ">": np.greater, ">=": np.greater_equal}[op](a, b)
    if op in ("&", "|"):
        a, b = align(to_logical(x), to_logical(y))
        return (a & b) if op == "&" else (a | b)
    if op in ("*", "/", "\\", "^"):
        sx, sy = _is_scalar(x), _is_scalar(y)
        if op == "*" and not (sx or sy):
            raise NotSupported("matrix multiplication of two arrays ('*'; use '.*')")
        if op == "/" and not sy:
            raise NotSupported("matrix right division by an array ('/'; use './')")
        if op == "\\" and not sx:
            raise NotSupported("matrix left division of an array ('\\'; use '.\\')")
        if op == "^" and not (sx and sy):
            raise NotSupported("matrix power of an array ('^'; use '.^')")
        op = {"*": ".*", "/": "./", "\\": ".\\", "^": ".^"}[op]
    if op == ".^":
        return power(x, y)
    a, b = align(_num(x), _num(y))
    with np.errstate(all="ignore"):
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == ".*":
            return a * b
        if op == "./":
            return a / b
        if op == ".\\":
            return b / a
    raise MatlabExprError(f"Unknown operator '{op}'.")


class _Evaluator:
    def __init__(self, env, resolve, elementwise=False):
        self.env = env
        self.resolve = resolve
        self.elementwise = elementwise

    def eval(self, node):
        kind = node[0]
        if kind == "num":
            return np.array(node[1])
        if kind == "str":
            return node[1]
        if kind == "paren":
            return self.eval(node[1])
        if kind == "ident":
            return self.ident(node[1])
        if kind == "un":
            op, val = node[1], self.eval(node[2])
            if op == "~":
                return ~to_logical(val)
            a = _num(val)
            return -a if op == "-" else +a
        if kind == "bin":
            op = node[1]
            if op in ("&&", "||"):
                a = to_logical(self.eval(node[2]), "operand of && and ||")
                if a.size != 1:
                    raise MatlabExprError("Operands to the || and && operators must be "
                                          "convertible to logical scalar values.")
                if (op == "&&" and not a.item()) or (op == "||" and a.item()):
                    return np.array(bool(a.item()))
                b = to_logical(self.eval(node[3]), "operand of && and ||")
                if b.size != 1:
                    raise MatlabExprError("Operands to the || and && operators must be "
                                          "convertible to logical scalar values.")
                return np.array(bool(b.item()))
            if self.elementwise and op in ("*", "/", "\\", "^"):
                op = {"*": ".*", "/": "./", "\\": ".\\", "^": ".^"}[op]
            return _binary(op, self.eval(node[2]), self.eval(node[3]))
        if kind == "post":
            val = self.eval(node[2])
            if self.elementwise and not isinstance(val, str):
                return val
            if isinstance(val, str):
                raise NotSupported("transposing text")
            a = np.asarray(val)
            if len(msize(a)) > 2:
                raise MatlabExprError("Transpose on ND array is not defined. Use PERMUTE instead.")
            if a.ndim < 2:
                return a.reshape(msize(a)).T if a.ndim == 1 else a
            return a.reshape(msize(a)).T
        if kind == "colon":
            start = _num(self.eval(node[1]))
            step = np.array(1.0) if node[2] is None else _num(self.eval(node[2]))
            stop = _num(self.eval(node[3]))
            if start.size == 0 or step.size == 0 or stop.size == 0:
                return np.zeros((1, 0))
            return mcolon(start.flat[0], step.flat[0], stop.flat[0])
        if kind == "matrix":
            return self.matrix(node[1])
        if kind == "call":
            return self.call_node(node, 1)[0]
        if kind == "anon":
            return AnonymousFunction(node[1], node[2], self.resolve, node[3])
        if kind == "handle":
            fn = self.resolve(node[1])
            if fn is None:
                raise UndefinedName(node[1])
            return FunctionHandle(node[1], fn)
        raise MatlabExprError(f"Cannot evaluate {kind}.")

    def ident(self, name):
        if name in self.env:
            val = self.env[name]
            if val is _MISSING:
                raise NotEnoughInputs()
            return val
        if name in _CONSTANTS:
            return np.array(_CONSTANTS[name])
        fn = self.resolve(name)
        if fn is not None:
            return call_function(fn, [], 1)[0]     # a function used without parentheses
        if name in ("i", "j"):
            raise NotSupported("the imaginary unit")
        raise UndefinedName(name)

    def call_node(self, node, nargout):
        fexpr, arg_nodes = node[1], node[2]
        if fexpr[0] == "ident" and fexpr[1] not in self.env:
            name = fexpr[1]
            fn = self.resolve(name)
            if fn is None:
                if name in _CONSTANTS:
                    fn = _CONSTANT_FUNCTIONS.get(name)
                if fn is None:
                    raise UndefinedName(name)
        else:
            fn = self.eval(fexpr)
            if not is_function_handle(fn):
                raise NotSupported("indexing ('x(...)')")
        args = [self.eval(a) for a in arg_nodes]
        return call_function(fn, args, nargout)

    def matrix(self, rows):
        if not rows:
            return np.zeros((0, 0))
        built = []
        for row in rows:
            vals = [self.eval(e) for e in row]
            if any(isinstance(v, str) for v in vals):
                if all(isinstance(v, str) for v in vals) and len(rows) == 1:
                    return "".join(vals)
                raise NotSupported("text in a numeric matrix")
            if any(is_function_handle(v) for v in vals):
                raise MatlabExprError("Nonscalar arrays of function handles are not allowed; "
                                      "use cell arrays instead.")
            parts = [np.atleast_2d(np.asarray(v)) for v in vals if np.size(v) or np.ndim(v) > 1]
            parts = [p.reshape(msize(p)) for p in parts]
            parts = [p for p in parts if p.size]
            if not parts:
                built.append(np.zeros((0, 0)))
                continue
            if any(p.ndim > 2 for p in parts):
                raise NotSupported("concatenating N-dimensional arrays")
            if len({p.shape[0] for p in parts}) > 1:
                raise MatlabExprError("Dimensions of arrays being concatenated are not consistent.")
            logical = all(p.dtype == bool for p in parts)
            r = np.hstack([p if logical else p.astype(float) for p in parts])
            built.append(r)
        built = [b for b in built if b.size]
        if not built:
            return np.zeros((0, 0))
        if len({b.shape[1] for b in built}) > 1:
            raise MatlabExprError("Dimensions of arrays being concatenated are not consistent.")
        logical = all(b.dtype == bool for b in built)
        return np.vstack([b if logical else b.astype(float) for b in built])


def _nan_function(*args, nargout=1):
    return _size_filled(np.nan, args)


def _inf_function(*args, nargout=1):
    return _size_filled(np.inf, args)


def _size_filled(value, args):
    if not args:
        return np.array(value)
    dims = [int(np.asarray(_num(a)).ravel()[0]) for a in args] if len(args) > 1 else \
        [int(x) for x in np.asarray(_num(args[0])).ravel()]
    if len(dims) == 1:
        dims = dims * 2
    return np.full(dims, value)


_CONSTANT_FUNCTIONS = {"NaN": _nan_function, "nan": _nan_function, "Inf": _inf_function,
                       "inf": _inf_function}


def _pointwise(node, params, resolve) -> bool:
    """Whether evaluating ``node`` on whole arrays (with ``* / \\ ^`` element by element, as on
    the scalars cellfun passes) equals evaluating it on each element."""
    kind = node[0]
    if kind in ("num", "str"):
        return True
    if kind == "ident":
        return True
    if kind in ("paren",):
        return _pointwise(node[1], params, resolve)
    if kind in ("un", "post"):
        return _pointwise(node[2], params, resolve)
    if kind == "bin":
        if node[1] in ("&&", "||"):
            return False
        return _pointwise(node[2], params, resolve) and _pointwise(node[3], params, resolve)
    if kind == "call":
        f = node[1]
        if f[0] != "ident" or f[1] in params:
            return False
        fn = resolve(f[1])
        rule = getattr(fn, "pointwise", None)
        if rule is None:
            return False
        ok = rule(len(node[2])) if callable(rule) else bool(rule)
        return bool(ok) and all(_pointwise(a, params, resolve) for a in node[2])
    return False


# ==============================================================================================
# parseArguments, evalargs
# ==============================================================================================
def strtok(text, delimiters):
    """MATLAB ``[token, remain] = strtok(text, delimiters)``: leading delimiters skipped."""
    i = 0
    while i < len(text) and text[i] in delimiters:
        i += 1
    j = i
    while j < len(text) and text[j] not in delimiters:
        j += 1
    return text[i:j], text[j:]


def parse_arguments(argument_string, separator=",", resolve=None):
    """combineTransformOverlays' parseArguments: the arguments in ``argument_string``, split at
    ``separator`` with MATLAB's strtok (so an argument cannot itself contain the separator, e.g.
    ``@(x)max(x,0)``), each evaluated as a MATLAB expression; one that names nothing (MATLAB's
    'MATLAB:UndefinedFunction') or a function that needs arguments ('MATLAB:minrhs') is kept as
    the text of the token -- spaces included. Any other error raises, as mrErrorDlg does."""
    args = []
    remain = "" if argument_string is None else str(argument_string)
    while remain:
        token, remain = strtok(remain, separator)
        if token == "" and not remain:
            break
        try:
            args.append(evaluate(token, resolve=resolve))
        except (UndefinedName, NotEnoughInputs):
            args.append(token)
        except MatlabExprError as e:
            raise MatlabExprError(f"(parseArguments) could not read argument: {e}") from e
    return args


def evalargs(args) -> dict:
    """MATLAB's ``eval(evalargs(varargin))`` for 'name=value' strings: {'name': value}. A bare
    name is 1; a value that is not a MATLAB expression is kept as text."""
    out = {}
    for a in args:
        if not isinstance(a, str):
            raise TypeError(f"evalargs: expected 'name=value' text, got {a!r}")
        if "=" in a:
            name, val = a.split("=", 1)
            name = name.strip()
            try:
                out[name] = evaluate(val) if val.strip() else np.zeros((0, 0))
            except MatlabExprError:
                out[name] = val
        else:
            out[a.strip()] = np.array(1.0)
    return out


# ==============================================================================================
# MATLAB's text forms: func2str, mat2str, num2str
# ==============================================================================================
def _unparse(node) -> str:
    kind = node[0]
    if kind == "num":
        return node[2]
    if kind == "str":
        return "'" + node[1].replace("'", "''") + "'"
    if kind == "ident":
        return node[1]
    if kind == "paren":
        return "(" + _unparse(node[1]) + ")"
    if kind == "un":
        return node[1] + _unparse(node[2])
    if kind == "bin":
        return _unparse(node[2]) + node[1] + _unparse(node[3])
    if kind == "post":
        return _unparse(node[2]) + node[1]
    if kind == "colon":
        mid = "" if node[2] is None else _unparse(node[2]) + ":"
        return _unparse(node[1]) + ":" + mid + _unparse(node[3])
    if kind == "matrix":
        return "[" + ";".join(",".join(_unparse(e) for e in row) for row in node[1]) + "]"
    if kind == "call":
        return _unparse(node[1]) + "(" + ",".join(_unparse(a) for a in node[2]) + ")"
    if kind == "anon":
        return "@(" + ",".join(node[1]) + ")" + _unparse(node[2])
    if kind == "handle":
        return "@" + node[1]
    return "?"


def func2str(f) -> str:
    """MATLAB ``func2str``: '@(x)x<=0.05' (MATLAB stores anonymous functions without the spaces
    and with commas between matrix elements), the name for a handle to a named function."""
    if isinstance(f, AnonymousFunction):
        return "@(" + ",".join(f.params) + ")" + _unparse(f.body)
    if isinstance(f, FunctionHandle):
        return f.name
    return getattr(f, "__name__", str(f))


def _g(x, digits):
    if np.isnan(x):
        return "NaN"
    if np.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    s = f"{x:.{digits}g}"
    if "e" in s:
        mant, exp = s.split("e")
        sign = exp[0]
        exp = exp[1:].lstrip("0").rjust(2, "0")
        s = f"{mant}e{sign}{exp}"
    return s


def mat2str(x) -> str:
    """MATLAB ``mat2str`` (15 significant digits) of a real numeric or logical value."""
    a = np.asarray(x)
    if a.dtype == bool:
        f = lambda v: "true" if v else "false"
    else:
        f = lambda v: _g(float(v), 15)
    if a.size == 0:
        r, c = msize(a)[:2]
        return "[]" if (r, c) == (0, 0) else f"zeros({r},{c})"
    if a.size == 1:
        return f(a.ravel()[0])
    a2 = a.reshape(msize(a)) if len(msize(a)) == 2 else None
    if a2 is None:
        raise NotSupported("mat2str of an N-dimensional array")
    return "[" + ";".join(" ".join(f(v) for v in row) for row in a2) + "]"


def num2str(x) -> str:
    """MATLAB ``num2str`` of a real number or vector: integers with %d, other values with
    max(floor(log10(max|x|)) + 5, 5) significant digits (num2str.m), vector elements two spaces
    apart."""
    a = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
    if a.size == 0:
        return ""
    finite = a[np.isfinite(a)]
    if np.all(a[np.isfinite(a)] == np.trunc(finite)):
        parts = [("%d" % v) if np.isfinite(v) else _g(v, 5) for v in a]
    else:
        m = np.max(np.abs(finite)) if finite.size else 0.0
        d = int(np.floor(np.log10(m))) if m > 0 else 0
        digits = max(d + 5, 5)
        parts = [_g(float(v), digits) for v in a]
    return "  ".join(parts)
