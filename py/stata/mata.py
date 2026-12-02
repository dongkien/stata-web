"""A reduced Mata interpreter for Stata Web.

Covers the interactive subset used in teaching do-files: `mata` / `mata:` ... `end` blocks and
`mata: stmt` one-liners; assignments, expressions that display their value, for / while /
do-while / if-else, break / continue; real, complex and string scalars and matrices; the usual
operators (including colon operators, ranges, row/column joins, subscripts and range subscripts);
printf and a set of matrix functions (J, I, sum, sort, order, luinv, invsym, cholesky, det,
eigensystem, symeigensystem, geigensystem, rnormal, st_matrix, ...).

Not supported (an explicit error is raised): user-defined functions, declarations, structures,
classes, pointers and libraries.

Pipeline: physical lines -> tokens -> AST (Parser, which reads continuation lines on demand the
way Mata does: open parentheses or braces, ///, a body after if/for/while, and the look-ahead for
`else`) -> Python source compiled with exec (Compiler) -> run. Variables live in a dict kept on
the interpreter (ip.mata_vars) for the whole session; `clear all` / `mata clear` empty it.

Echo and display follow Stata MP 19 logs: lines are echoed with ": " (continuation lines with
"> "), a statement is followed by a newline, matrices are printed in a frame with row and column
indices, %g-like formats (12 characters for reals, 11 for each part of a complex number)."""
import math
import re

import numpy as np

from .errors import StataError
from .fmt import g_fmt, fmt_num

NAN = float('nan')
INF = float('inf')
DASHES = '-' * 79
HEADER = '-' * 49 + ' mata (type end to exit) ' + '-' * 5


# =========================================================================== errors
class MataError(Exception):
    """A Mata run-time or compile-time error. `text` is printed as is, then r(rc)."""

    def __init__(self, text, rc):
        super().__init__(text)
        self.text, self.rc = text, rc


def _err(msg, rc, where=None):
    """Run-time error in the Stata layout: "    <istmt>:  3499  x not found", or, raised inside a
    function or operator, "    luinv():  3205  ..." followed by "<istmt>:  -  function returned error"."""
    if where is None:
        return MataError(f'{"<istmt>":>24}:  {rc:>4}  {msg}', rc)
    return MataError(f'{where:>24}:  {rc:>4}  {msg}\n{"<istmt>":>24}:     -  function returned error', rc)


def _cerr(msg, rc=3000):
    """Compile-time error (printed without location, as Stata does for syntax errors)."""
    return MataError(msg, rc)


class _Unsupported(Exception):
    pass


# =========================================================================== values
# real scalar -> float, complex scalar -> complex, string scalar -> str,
# anything else -> 2-D numpy array (float64, complex128 or object for strings).
# Missing values are NaN; infinities never survive an operation (they become missing).

def _py(x):
    t = type(x)
    if t is float or t is str or t is complex:
        return x
    if isinstance(x, (np.floating, np.integer, int)):
        x = float(x)
        return x if x - x == 0 else NAN
    if isinstance(x, (np.complexfloating, complex)):
        return complex(x)
    return str(x)


_ABSENT = object()


def _norm(a):
    """1x1 array -> scalar. (Infinities inside arrays are left alone: they display as missing.)"""
    if a.shape == (1, 1):
        return _py(a[0, 0])
    return a


def _mat(v):
    if type(v) is np.ndarray:
        return v
    if type(v) is float:
        return np.array([[v]])
    if type(v) is complex:
        return np.array([[v]], dtype=complex)
    if type(v) is str:
        a = np.empty((1, 1), dtype=object)
        a[0, 0] = v
        return a
    if v is None:
        raise _err('expression has no value (void)', 3000)
    return np.array([[float(v)]])


def _isstr(v):
    return type(v) is str or (type(v) is np.ndarray and v.dtype == object)


def _iscplx(v):
    return type(v) is complex or (type(v) is np.ndarray and v.dtype.kind == 'c')


def _shape(v):
    return v.shape if type(v) is np.ndarray else (1, 1)


def _eltype(v):
    if _isstr(v):
        return 'string'
    if _iscplx(v):
        return 'complex'
    return 'real'


def _scalar(v, where=None):
    """Value must be a scalar (1x1)."""
    if type(v) is np.ndarray:
        if v.shape == (1, 1):
            return _py(v[0, 0])
        raise _err('matrix found where scalar required', 3204, where)
    if v is None:
        raise _err('expression has no value (void)', 3000)
    return v


def _real_scalar(v, where=None):
    v = _scalar(v, where)
    if type(v) is float:
        return v
    if type(v) is complex:
        return v.real
    raise _err('string found where real required', 3253, where)


def _int(v, where=None):
    x = _real_scalar(v, where)
    if x != x:
        raise _err('missing value found where integer required', 3351, where)
    return int(x)


def _truth(v):
    if type(v) is float:
        return v != 0
    v = _scalar(v)
    if type(v) is str:
        raise _err('string found where real required', 3253)
    return v != 0


def _fix_inf_scalar(r):
    return r if r - r == 0 else NAN


def _farr(v):
    """numeric value -> float/complex array (strings rejected)."""
    a = _mat(v)
    if a.dtype == object:
        raise _err('string found where real required', 3253)
    return a


# =========================================================================== lexer
_OPS = [':==', ':!=', ':>=', ':<=', '[|', '|]', ':+', ':-', ':*', ':/', ':^', ':>', ':<', ':&', ':|',
        '::', '..', '==', '!=', '>=', '<=', '&&', '||', '++', '--', '+=', '-=', '*=', '/=', '^=',
        '+', '-', '*', '/', '^', "'", '\\', ',', '(', ')', '[', ']', '{', '}', ';', '=', '<', '>',
        '!', '&', '|', '?', ':', '.', '#']
_NUM_RE = re.compile(r'(?:\d+(?:\.(?!\.)\d*)?|\.\d+)(?:[eE][+-]?\d+)?')
_ID_RE = re.compile(r'[A-Za-z_]\w*')

NL = ('nl', None)
EOF = ('eof', None)


def tokenize(line):
    """Tokens of one physical line. Returns (tokens, continued): `continued` is True when the line
    ends with ///, i.e. the statement goes on on the next line without a line break."""
    toks = []
    i, n = 0, len(line)
    while i < n:
        c = line[i]
        if c in ' \t\r':
            i += 1
            continue
        if line.startswith('///', i):
            return toks, True
        if line.startswith('//', i):
            break
        if line.startswith('/*', i):
            k = line.find('*/', i + 2)
            i = n if k < 0 else k + 2
            continue
        if c == '"':
            k = line.find('"', i + 1)
            if k < 0:
                raise _cerr('mismatched quotes', 3000)
            toks.append(('str', line[i + 1:k]))
            i = k + 1
            continue
        if line.startswith('`"', i):
            k = line.find('"\'', i + 2)
            if k < 0:
                raise _cerr('mismatched quotes', 3000)
            toks.append(('str', line[i + 2:k]))
            i = k + 2
            continue
        if c.isdigit() or (c == '.' and i + 1 < n and line[i + 1].isdigit()):
            m = _NUM_RE.match(line, i)
            s = m.group(0)
            j = m.end()
            if j < n and line[j] == 'i' and not (j + 1 < n and (line[j + 1].isalnum() or line[j + 1] == '_')):
                toks.append(('num', complex(0, float(s))))
                i = j + 1
                continue
            v = float(s)
            toks.append(('num', v if v - v == 0 else NAN))
            i = j
            continue
        if c.isalpha() or c == '_':
            m = _ID_RE.match(line, i)
            toks.append(('id', m.group(0)))
            i = m.end()
            continue
        for op in _OPS:
            if line.startswith(op, i):
                toks.append(('op', op))
                i += len(op)
                break
        else:
            raise _cerr(f'invalid character {c!r}', 3000)
    return toks, False


# =========================================================================== parser
# AST nodes are tuples: (kind, ...)

_CMP = ('==', '!=', '<', '>', '<=', '>=', ':==', ':!=', ':<', ':>', ':<=', ':>=')
_DECL_WORDS = {'function', 'real', 'string', 'complex', 'numeric', 'transmorphic', 'pointer', 'struct',
               'class', 'void', 'scalar', 'vector', 'rowvector', 'colvector', 'matrix', 'external',
               'local', 'version'}
_ELTYPES = ('real', 'string', 'complex', 'numeric', 'transmorphic', 'pointer')
_ORGTYPES = ('scalar', 'vector', 'rowvector', 'colvector', 'matrix')
_TYPE_WORDS = set(_ELTYPES) | set(_ORGTYPES) | {'function', 'void', 'external'}


def _ret_type(words):
    """Declared return type of a function, as `mata describe` shows it."""
    w = [x for x in words if x not in ('function', 'external')]
    if 'void' in w:
        return 'void'
    el = next((x for x in w if x in _ELTYPES), 'transmorphic')
    org = next((x for x in w if x in _ORGTYPES), 'matrix')
    return f'{el} {org}'


class Parser:
    def __init__(self, fetch, funcs=None):
        self.fetch = fetch          # callable -> list of tokens of the next line (with NL) or None
        self.toks = []
        self.pos = 0
        self.depth = 0
        self.funcs = funcs if funcs is not None else {}   # user functions already defined
        self.in_func = 0

    def _more(self):
        t = self.fetch()
        if t is None:
            return False
        self.toks.extend(t)
        return True

    def peek(self, skip_nl=False):
        while True:
            if self.pos >= len(self.toks):
                if not self._more():
                    return EOF
                continue
            t = self.toks[self.pos]
            if t[0] == 'nl' and (skip_nl or self.depth > 0):
                self.pos += 1
                continue
            return t

    def next(self, skip_nl=False):
        t = self.peek(skip_nl)
        if t[0] != 'eof':
            self.pos += 1
        return t

    def is_op(self, op, skip_nl=False):
        t = self.peek(skip_nl)
        return t[0] == 'op' and t[1] == op

    def expect(self, op, skip_nl=False):
        t = self.next(skip_nl)
        if t[0] != 'op' or t[1] != op:
            if t[0] == 'eof':
                raise _cerr('unexpected end of line', 3000)
            raise _cerr('invalid expression' if op != ')' else 'unbalanced parentheses', 3000)
        return t

    def at_buffer_end(self):
        """Only statement separators left in what has been read (do not read more lines)."""
        while self.pos < len(self.toks) and (self.toks[self.pos][0] == 'nl' or self.toks[self.pos] == ('op', ';')):
            self.pos += 1
        return self.pos >= len(self.toks)

    # ------------------------------------------------------------- statements
    def statement(self):
        t = self.peek(skip_nl=True)
        if t[0] == 'eof':
            raise _cerr('unexpected end of line', 3000)
        if t[0] == 'op' and t[1] == '{':
            return self.block()
        if t == ('op', '}'):
            raise _cerr('expression invalid', 3000)
        if t[0] == 'id':
            w = t[1]
            if w in _TYPE_WORDS:
                r = self.decl_or_function()
                if r is not None:
                    return r
            if w == 'for':
                return self.for_stmt()
            if w == 'while':
                self.next()
                cond = self.paren_cond()
                return ('while', cond, self.body())
            if w == 'do':
                self.next()
                body = self.body()
                t2 = self.next(skip_nl=True)
                if t2 != ('id', 'while'):
                    raise _cerr('do without while', 3000)
                cond = self.paren_cond()
                self.end_stmt()
                return ('dowhile', body, cond)
            if w == 'if':
                return self.if_stmt()
            if w in ('break', 'continue'):
                self.next()
                self.end_stmt()
                return (w,)
            if w == 'else':
                raise _cerr("'else' without 'if'", 3000)
            if w == 'return':
                if not self.in_func:
                    raise _cerr("'return' found where almost anything else expected", 3000)
                self.next()
                t2 = self.peek()
                if t2[0] in ('nl', 'eof') or t2 in (('op', ';'), ('op', '}'), ('id', 'else')):
                    self.end_stmt()
                    return ('return', None)
                e = self.expr()
                self.end_stmt()
                return ('return', e)
            if w == 'mata' and self.pos + 1 < len(self.toks) and self.toks[self.pos + 1][0] == 'id':
                return self.mata_cmd()
            if w in _DECL_WORDS and self.pos + 1 < len(self.toks) and self.toks[self.pos + 1][0] == 'id':
                self.skip_definition()
                raise _Unsupported('declarations and user-defined functions')
        e = self.expr()
        self.end_stmt()
        return ('expr', e)

    def decl_or_function(self):
        """Statement starting with a type word: a function definition, a declaration of local
        variables (inside a function) or, if neither, None (an ordinary expression)."""
        toks = self.toks
        j = self.pos
        words = []
        while j < len(toks) and toks[j][0] == 'id' and toks[j][1] in _TYPE_WORDS:
            words.append(toks[j][1])
            j += 1
        if not words or j >= len(toks):
            return None
        nxt = toks[j]
        if 'struct' in words or 'class' in words or (j < len(toks) and toks[j] == ('op', '(') and 'pointer' in words):
            self.skip_definition()
            raise _Unsupported('struct, class and pointer declarations')
        if nxt[0] != 'id':
            return None
        after = toks[j + 1] if j + 1 < len(toks) else NL
        if after == ('op', '('):
            return self.function_def(words, j)
        if words == ['function']:
            return None
        if after[0] == 'nl' or after in (('op', ','), ('op', ';')):
            # declaration: real scalar i, n
            if not self.in_func:
                raise _cerr("nothing found where '(' expected", 3000)
            self.pos = j
            names = []
            while True:
                t = self.next()
                if t[0] != 'id':
                    raise _cerr('invalid declaration', 3000)
                names.append(t[1])
                if self.is_op(','):
                    self.pos += 1
                    continue
                break
            self.end_stmt()
            return ('decl', names)
        return None

    def function_def(self, words, j):
        name = self.toks[j][1]
        if self.in_func:
            raise _cerr('functions cannot be nested', 3000)
        if name in self.funcs or name in BUILTINS or name in OUTARG:
            raise _cerr(f'{name}() already exists', 3000)
        self.pos = j + 2
        self.depth += 1
        params, nreq = [], None
        cur = []
        while True:
            t = self.next()
            if t[0] == 'eof':
                raise _cerr('unexpected end of line', 3000)
            if t == ('op', ')'):
                if cur:
                    params.append(cur[-1])
                break
            if t == ('op', ','):
                if not cur:
                    raise _cerr('invalid argument list', 3000)
                params.append(cur[-1])
                cur = []
                continue
            if t == ('op', '|'):
                if cur:
                    params.append(cur[-1])
                    cur = []
                nreq = len(params)
                continue
            if t[0] == 'id':
                if t[1] == 'pointer' or t[1] in ('struct', 'class'):
                    raise _Unsupported('pointer, struct and class arguments')
                cur.append(t[1])
                continue
            if t == ('op', '*'):
                raise _Unsupported('pointer arguments')
            raise _cerr('invalid argument list', 3000)
        self.depth -= 1
        if nreq is None:
            nreq = len(params)
        self.in_func += 1
        try:
            body = self.body()
        finally:
            self.in_func -= 1
        return ('funcdef', name, tuple(params), nreq, _ret_type(words), body)

    def skip_definition(self):
        """Consume a declaration or a whole function/struct/class definition (up to its closing
        brace), so that the lines of its body are not run one by one."""
        depth = 0
        seen_brace = False
        while True:
            t = self.peek(skip_nl=seen_brace)
            if t[0] == 'eof':
                return
            if t[0] == 'nl' and not seen_brace:
                # a declaration without body (or a definition whose brace is on the next line)
                self.pos += 1
                return
            self.pos += 1
            if t == ('op', '{'):
                depth += 1
                seen_brace = True
            elif t == ('op', '}'):
                depth -= 1
                if seen_brace and depth == 0:
                    return

    def end_stmt(self):
        t = self.peek()
        if t[0] == 'nl' or t == ('op', ';'):
            self.pos += 1
            return
        if t[0] == 'eof' or t == ('op', '}') or t == ('id', 'else'):
            return
        if t[0] == 'op' and t[1] in ('+=', '-=', '*=', '/=', '^='):
            raise _cerr('invalid lval', 3000)
        raise _cerr('invalid expression', 3000)

    def mata_cmd(self):
        self.next()
        words = []
        while True:
            t = self.peek()
            if t[0] in ('nl', 'eof') or t == ('op', ';'):
                break
            self.pos += 1
            words.append(str(t[1]) if t[0] != 'str' else t[1])
        self.end_stmt()
        return ('matacmd', words)

    def block(self):
        self.expect('{', skip_nl=True)
        stmts = []
        while True:
            t = self.peek(skip_nl=True)
            if t == ('op', ';'):
                self.pos += 1
                continue
            if t == ('op', '}'):
                self.pos += 1
                break
            if t[0] == 'eof':
                raise _cerr('unexpected end of line', 3000)
            stmts.append(self.statement())
        t = self.peek()
        if t[0] == 'nl' or t == ('op', ';'):
            self.pos += 1
        return ('block', stmts)

    def body(self):
        t = self.peek(skip_nl=True)
        if t == ('op', ';'):
            self.pos += 1
            return ('block', [])
        return self.statement()

    def paren_cond(self):
        self.expect('(', skip_nl=True)
        self.depth += 1
        e = self.expr()
        self.expect(')')
        self.depth -= 1
        return e

    def for_stmt(self):
        self.next()
        self.expect('(', skip_nl=True)
        self.depth += 1
        init = cond = step = None
        if not self.is_op(';'):
            init = self.expr()
        self.expect(';')
        if not self.is_op(';'):
            cond = self.expr()
        self.expect(';')
        if not self.is_op(')'):
            step = self.expr()
        self.expect(')')
        self.depth -= 1
        return ('for', init, cond, step, self.body())

    def if_stmt(self):
        self.next()
        cond = self.paren_cond()
        then = self.body()
        # Mata looks ahead (reading more lines) for an 'else'
        t = self.peek(skip_nl=True)
        other = None
        if t == ('id', 'else'):
            self.pos += 1
            other = self.body()
        return ('if', cond, then, other)

    # ------------------------------------------------------------- expressions
    def expr(self):
        return self.assign()

    def assign(self):
        lhs = self.rowjoin()
        t = self.peek()
        if t == ('op', '='):
            self.pos += 1
            if lhs[0] not in ('name', 'index', 'rindex'):
                raise _cerr('invalid lval', 3000)
            rhs = self.assign()
            return ('assign', lhs, rhs)
        if t[0] == 'op' and t[1] in ('+=', '-=', '*=', '/=', '^='):
            raise _cerr('invalid lval', 3000)
        return lhs

    def rowjoin(self):
        a = self.coljoin()
        while self.is_op('\\'):
            self.pos += 1
            a = ('bin', '\\', a, self.coljoin())
        return a

    def coljoin(self):
        a = self.ternary()
        while self.is_op(','):
            self.pos += 1
            a = ('bin', ',', a, self.ternary())
        return a

    def ternary(self):
        c = self.orx()
        if self.is_op('?'):
            self.pos += 1
            a = self.ternary()
            self.expect(':', skip_nl=True)
            b = self.ternary()
            return ('tern', c, a, b)
        return c

    def orx(self):
        a = self.andx()
        while True:
            t = self.peek()
            if t[0] == 'op' and t[1] in ('|', '||', ':|'):
                self.pos += 1
                a = ('bin', t[1], a, self.andx())
            else:
                return a

    def andx(self):
        a = self.cmp()
        while True:
            t = self.peek()
            if t[0] == 'op' and t[1] in ('&', '&&', ':&'):
                self.pos += 1
                a = ('bin', t[1], a, self.cmp())
            else:
                return a

    def cmp(self):
        a = self.rng()
        while True:
            t = self.peek()
            if t[0] == 'op' and t[1] in _CMP:
                self.pos += 1
                a = ('bin', t[1], a, self.rng())
            else:
                return a

    def rng(self):
        a = self.add()
        t = self.peek()
        if t[0] == 'op' and t[1] in ('..', '::'):
            self.pos += 1
            a = ('bin', t[1], a, self.add())
        return a

    def add(self):
        a = self.mul()
        while True:
            t = self.peek()
            if t[0] == 'op' and t[1] in ('+', '-', ':+', ':-'):
                self.pos += 1
                a = ('bin', t[1], a, self.mul())
            else:
                return a

    def mul(self):
        a = self.kron()
        while True:
            t = self.peek()
            if t[0] == 'op' and t[1] in ('*', '/', ':*', ':/'):
                self.pos += 1
                a = ('bin', t[1], a, self.kron())
            else:
                return a

    def kron(self):
        a = self.unary()
        while self.is_op('#'):
            self.pos += 1
            a = ('bin', '#', a, self.unary())
        return a

    def unary(self):
        t = self.peek(skip_nl=True)
        if t[0] == 'op':
            if t[1] == '-':
                self.pos += 1
                return ('neg', self.unary())
            if t[1] == '+':
                self.pos += 1
                return self.unary()
            if t[1] == '!':
                self.pos += 1
                return ('not', self.unary())
            if t[1] in ('++', '--'):
                self.pos += 1
                lv = self.unary()
                if lv[0] not in ('name', 'index', 'rindex'):
                    raise _cerr('invalid lval', 3000)
                return ('preinc' if t[1] == '++' else 'predec', lv)
            if t[1] == '&':
                # only the address of a function, &f(), as optimize_init_evaluator() needs
                self.pos += 1
                t2 = self.next(skip_nl=True)
                if t2[0] == 'id' and self.is_op('('):
                    self.pos += 1
                    self.expect(')')
                    return ('fptr', t2[1])
                raise _Unsupported('pointers')
        return self.power()

    def power(self):
        a = self.postfix()
        while True:
            t = self.peek()
            if t[0] == 'op' and t[1] in ('^', ':^'):
                self.pos += 1
                # exponent may carry its own sign: 2^-1
                t2 = self.peek(skip_nl=True)
                if t2 == ('op', '-'):
                    self.pos += 1
                    b = ('neg', self.postfix())
                else:
                    b = self.postfix()
                a = ('bin', t[1], a, b)
            else:
                return a

    def postfix(self):
        a = self.primary()
        while True:
            t = self.peek()
            if t == ('op', "'"):
                self.pos += 1
                a = ('trans', a)
            elif t == ('op', '['):
                self.pos += 1
                self.depth += 1
                args = [self.ternary_or_all()]
                while self.is_op(','):
                    self.pos += 1
                    args.append(self.ternary_or_all())
                self.expect(']')
                self.depth -= 1
                if len(args) > 2:
                    raise _cerr('invalid subscript', 3000)
                a = ('index', a, args)
            elif t == ('op', '[|'):
                self.pos += 1
                self.depth += 1
                e = self.rowjoin()
                self.expect('|]')
                self.depth -= 1
                a = ('rindex', a, e)
            elif t[0] == 'op' and t[1] in ('++', '--'):
                if a[0] not in ('name', 'index', 'rindex'):
                    return a
                self.pos += 1
                a = ('postinc' if t[1] == '++' else 'postdec', a)
            else:
                return a

    def ternary_or_all(self):
        return self.ternary()

    def primary(self):
        t = self.next(skip_nl=True)
        k, v = t
        if k == 'num':
            return ('const', v)
        if k == 'str':
            return ('const', v)
        if k == 'id':
            if self.is_op('('):
                self.pos += 1
                self.depth += 1
                args = []
                if not self.is_op(')'):
                    args.append(self.ternary())
                    while self.is_op(','):
                        self.pos += 1
                        args.append(self.ternary())
                self.expect(')')
                self.depth -= 1
                return ('call', v, args)
            return ('name', v)
        if k == 'op':
            if v == '(':
                self.depth += 1
                e = self.expr()
                self.expect(')')
                self.depth -= 1
                return e
            if v == '.':
                return ('const', NAN)
        if k == 'eof':
            raise _cerr('unexpected end of line', 3000)
        raise _cerr('invalid expression', 3000)


# =========================================================================== operators
def _arith_scalar(op, a, b):
    try:
        if op == '+':
            r = a + b
        elif op == '-':
            r = a - b
        elif op == '*':
            r = a * b
        elif op == '/':
            r = a / b
        else:
            if type(a) is float and type(b) is float:
                r = math.pow(a, b)
            else:
                r = complex(a) ** b
    except (ZeroDivisionError, ValueError, OverflowError):
        return NAN
    if type(r) is complex:
        if not (math.isfinite(r.real) and math.isfinite(r.imag)):
            return complex(NAN, 0)
        return r
    return r if r - r == 0 else NAN


def _np_arith(op, A, B):
    with np.errstate(all='ignore'):
        if op == '+':
            r = A + B
        elif op == '-':
            r = A - B
        elif op == '*':
            r = A * B
        elif op == '/':
            r = A / B
        else:
            if A.dtype.kind == 'c' or B.dtype.kind == 'c':
                r = np.power(A.astype(complex), B)
            else:
                r = np.power(A, B)
    return _norm(r)


def _colon_arith(op, a, b, where):
    ta, tb = type(a), type(b)
    if ta is not np.ndarray and tb is not np.ndarray:
        if ta is str or tb is str:
            if op == '+' and ta is str and tb is str:
                return a + b
            raise _err('type mismatch', 3250, where)
        return _arith_scalar(op, a, b)
    if _isstr(a) or _isstr(b):
        if op == '+' and _isstr(a) and _isstr(b):
            A, B = _mat(a), _mat(b)
            try:
                return _norm(np.char.add(A.astype(str), B.astype(str)).astype(object))
            except ValueError:
                raise _err('conformability error', 3200, where)
        raise _err('type mismatch', 3250, where)
    A, B = _mat(a), _mat(b)
    if not _c_conformable(A.shape, B.shape):
        raise _err('conformability error', 3200, where)
    return _np_arith(op, A, B)


def _c_conformable(s1, s2):
    """Mata's c-conformability: same shape, a scalar, or a row (column) vector against a matrix
    with as many columns (rows). A row vector against a column vector is an error."""
    if s1 == s2 or s1 == (1, 1) or s2 == (1, 1):
        return True
    (r1, c1), (r2, c2) = s1, s2
    if c1 == c2 and (r1 == 1 or r2 == 1):
        return True
    if r1 == r2 and (c1 == 1 or c2 == 1):
        return True
    return False


def _plus_minus(op, a, b):
    ta, tb = type(a), type(b)
    if ta is float and tb is float:
        r = a + b if op == '+' else a - b
        return r if r - r == 0 else NAN
    if ta is not np.ndarray and tb is not np.ndarray:
        if ta is str or tb is str:
            if op == '+' and ta is str and tb is str:
                return a + b
            raise _err('type mismatch', 3250)
        return _arith_scalar(op, a, b)
    if _shape(a) != _shape(b):
        raise _err('conformability error', 3200)
    if _isstr(a) or _isstr(b):
        if op == '+' and _isstr(a) and _isstr(b):
            return _norm(np.char.add(_mat(a).astype(str), _mat(b).astype(str)).astype(object))
        raise _err('type mismatch', 3250)
    return _np_arith(op, _mat(a), _mat(b))


def _times(a, b):
    ta, tb = type(a), type(b)
    if ta is float and tb is float:
        r = a * b
        return r if r - r == 0 else NAN
    if ta is np.ndarray and tb is np.ndarray and a.dtype.kind == 'f' and b.dtype.kind == 'f':
        sa, sb = a.shape, b.shape
        if sa[1] == sb[0] and sa != (1, 1) and sb != (1, 1) and a.size and b.size:
            r = a @ b
            if r.shape == (1, 1):
                x = float(r[0, 0])
                return x if x - x == 0 else NAN
            return r
    if _isstr(a) or _isstr(b):
        raise _err('type mismatch', 3250, '*')
    if ta is not np.ndarray or tb is not np.ndarray:
        if ta is not np.ndarray and tb is not np.ndarray:
            return _arith_scalar('*', a, b)
        return _np_arith('*', _mat(a), _mat(b))
    if a.shape == (1, 1) or b.shape == (1, 1):
        return _np_arith('*', a, b)
    if a.shape[1] != b.shape[0]:
        raise _err('conformability error', 3200, '*')
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[1]), dtype=np.result_type(a, b))
    with np.errstate(all='ignore'):
        r = a @ b
    return _norm(r)


def _divide(a, b):
    ta, tb = type(a), type(b)
    if ta is float and tb is float:
        if b == 0:
            return NAN
        r = a / b
        return r if r - r == 0 else NAN
    if _isstr(a) or _isstr(b):
        raise _err('type mismatch', 3250, '/')
    if tb is np.ndarray:
        raise _err('matrix found where scalar required', 3204, '/')
    if ta is not np.ndarray:
        return _arith_scalar('/', a, b)
    return _np_arith('/', a, _mat(b))


def _pow(a, b):
    if type(a) is np.ndarray or type(b) is np.ndarray:
        raise _err('matrix found where scalar required', 3204, '^')
    if type(a) is str or type(b) is str:
        raise _err('type mismatch', 3250, '^')
    return _arith_scalar('^', a, b)


def _mkey(A):
    """numeric array with missing mapped to +inf (values never contain inf)."""
    if A.dtype.kind == 'c':
        A = A.real
    return np.where(np.isnan(A), INF, A)


def _skey(x):
    if type(x) is complex:
        x = x.real
    return INF if x != x else x


def _cmp_scalar(op, a, b):
    if type(a) is str or type(b) is str:
        if type(a) is not type(b):
            raise _err('type mismatch', 3250)
    elif op in ('==', '!='):
        if type(a) is complex or type(b) is complex:
            ca, cb = complex(a), complex(b)
            eq = (ca == cb) or (math.isnan(ca.real) and math.isnan(cb.real))
            return float(eq) if op == '==' else float(not eq)
        a, b = _skey(a), _skey(b)
    else:
        a, b = _skey(a), _skey(b)
    if op == '==':
        return 1.0 if a == b else 0.0
    if op == '!=':
        return 1.0 if a != b else 0.0
    if op == '<':
        return 1.0 if a < b else 0.0
    if op == '>':
        return 1.0 if a > b else 0.0
    if op == '<=':
        return 1.0 if a <= b else 0.0
    return 1.0 if a >= b else 0.0


def _np_cmp(op, A, B):
    if A.dtype == object or B.dtype == object:
        if not (A.dtype == object and B.dtype == object):
            raise _err('type mismatch', 3250)
        A2, B2 = A.astype(str), B.astype(str)
    elif op in ('==', '!=') and (A.dtype.kind == 'c' or B.dtype.kind == 'c'):
        A2, B2 = A.astype(complex), B.astype(complex)
        eq = (A2 == B2) | (np.isnan(A2.real) & np.isnan(B2.real))
        return eq if op == '==' else ~eq
    else:
        A2, B2 = _mkey(A), _mkey(B)
    if op == '==':
        return A2 == B2
    if op == '!=':
        return A2 != B2
    if op == '<':
        return A2 < B2
    if op == '>':
        return A2 > B2
    if op == '<=':
        return A2 <= B2
    return A2 >= B2


def _compare(op, a, b):
    if type(a) is not np.ndarray and type(b) is not np.ndarray:
        return _cmp_scalar(op, a, b)
    A, B = _mat(a), _mat(b)
    if op in ('==', '!='):
        if A.shape != B.shape:
            return 0.0 if op == '==' else 1.0
        if (A.dtype == object) != (B.dtype == object):
            raise _err('type mismatch', 3250)
        eq = bool(_np_cmp('==', A, B).all())
        return float(eq) if op == '==' else float(not eq)
    if A.shape != B.shape and A.shape != (1, 1) and B.shape != (1, 1):
        raise _err('conformability error', 3200)
    return float(bool(_np_cmp(op, A, B).all()))


def _colon_compare(op, a, b):
    if type(a) is not np.ndarray and type(b) is not np.ndarray:
        return _cmp_scalar(op, a, b)
    A, B = _mat(a), _mat(b)
    if not _c_conformable(A.shape, B.shape):
        raise _err('conformability error', 3200)
    return _norm(_np_cmp(op, A, B).astype(float))


def _colon_logic(op, a, b):
    A, B = _farr(a), _farr(b)
    if not _c_conformable(A.shape, B.shape):
        raise _err('conformability error', 3200)
    A2, B2 = A != 0, B != 0
    return _norm(((A2 & B2) if op == ':&' else (A2 | B2)).astype(float))


def _join(op, a, b):
    A, B = _mat(a), _mat(b)
    if (A.dtype == object) != (B.dtype == object):
        if A.size and B.size:
            raise _err('type mismatch', 3250)
    if op == ',':
        if A.size == 0 and A.shape[0] == 0 and B.shape[0] != 0 and A.shape[1] == 0:
            return _norm(B)
        if B.size == 0 and B.shape[0] == 0 and A.shape[0] != 0 and B.shape[1] == 0:
            return _norm(A)
        if A.shape[0] != B.shape[0]:
            raise _err('conformability error', 3200)
        r = np.hstack([A, B]) if A.dtype == B.dtype else np.hstack([A.astype(np.result_type(A, B)), B])
    else:
        if A.size == 0 and A.shape[1] == 0 and B.shape[1] != 0 and A.shape[0] == 0:
            return _norm(B)
        if B.size == 0 and B.shape[1] == 0 and A.shape[1] != 0 and B.shape[0] == 0:
            return _norm(A)
        if A.shape[1] != B.shape[1]:
            raise _err('conformability error', 3200)
        r = np.vstack([A, B]) if A.dtype == B.dtype else np.vstack([A.astype(np.result_type(A, B)), B])
    return _norm(r)


def _range(op, a, b):
    x, y = _real_scalar(a), _real_scalar(b)
    if x != x or y != y:
        raise _err('missing value found', 3351)
    if x <= y:
        v = np.arange(x, y + 1e-9 * max(1.0, abs(y)), 1.0)
    else:
        v = np.arange(x, y - 1e-9 * max(1.0, abs(y)), -1.0)
    v = v.reshape(1, -1) if op == '..' else v.reshape(-1, 1)
    return _norm(v.astype(float))


def _neg(a):
    if type(a) is float:
        return -a
    if type(a) is complex:
        return -a
    if _isstr(a):
        raise _err('type mismatch', 3250)
    return -a


def _not(a):
    if type(a) is float:
        return 1.0 if a == 0 else 0.0
    if _isstr(a):
        raise _err('type mismatch', 3250)
    if type(a) is complex:
        return 1.0 if a == 0 else 0.0
    return (a == 0).astype(float)


def _trans(a):
    if type(a) is np.ndarray:
        if a.dtype.kind == 'c':
            return np.conj(a.T).copy()
        return a.T.copy()
    if type(a) is complex:
        return a.conjugate()
    return a


# =========================================================================== subscripts
def _idx_list(v, n):
    """Index value (1-based scalar/vector, missing = all) -> list/array of 0-based positions."""
    if type(v) is float:
        if v != v:
            return None
        i = int(v)
        if i < 1 or i > n:
            raise _err('subscript invalid', 3301)
        return i - 1
    a = _farr(v).real.ravel()
    if a.size == 1 and a[0] != a[0]:
        return None
    if np.isnan(a).any():
        raise _err('subscript invalid', 3301)
    ii = a.astype(int)
    if ii.size and (ii.min() < 1 or ii.max() > n):
        raise _err('subscript invalid', 3301)
    return ii - 1


def _subscript(base, args):
    if type(base) is not np.ndarray:
        base = _mat(base)
    r, c = base.shape
    if len(args) == 2:
        i, j = args
        if type(i) is float and type(j) is float and i == i and j == j:
            ii, jj = int(i) - 1, int(j) - 1
            if True:
                if 0 <= ii < r and 0 <= jj < c:
                    return _py(base[ii, jj])
                raise _err('subscript invalid', 3301)
        I = _idx_list(i, r)
        J = _idx_list(j, c)
        if I is None:
            I = slice(None)
        elif type(I) is int:
            I = [I]
        if J is None:
            J = slice(None)
        elif type(J) is int:
            J = [J]
        if isinstance(I, slice) or isinstance(J, slice):
            out = base[I, :][:, J]
        else:
            out = base[np.ix_(I, J)]
        return _norm(out.copy())
    # one subscript: vectors (or scalars) only
    k = args[0]
    if r != 1 and c != 1:
        raise _err('subscript invalid', 3301)
    n = r * c
    flat = base.ravel()
    if type(k) is float and k == k:
        kk = int(k) - 1
        if 0 <= kk < n:
            return _py(flat[kk])
        raise _err('subscript invalid', 3301)
    K = _idx_list(k, n)
    if K is None:
        return _norm(base.copy())
    if type(K) is int:
        return _py(flat[K])
    sel = flat[K]
    out = sel.reshape(1, -1) if r == 1 else sel.reshape(-1, 1)
    return _norm(out.copy())


def _range_bounds(base, spec):
    S = _farr(spec).real
    r, c = _shape(base)
    if r == 1 or c == 1:
        if S.size == 2:
            n = r * c
            a, b = S.ravel()
            a = 1 if a != a else int(a)
            b = n if b != b else int(b)
            if a < 1 or b > n or a > b + 1:
                raise _err('subscript invalid', 3301)
            if r == 1:
                return (0, 1, a - 1, b)
            return (a - 1, b, 0, 1)
    if S.shape != (2, 2):
        raise _err('subscript invalid', 3301)
    r1, c1 = S[0]
    r2, c2 = S[1]
    r1 = 1 if r1 != r1 else int(r1)
    c1 = 1 if c1 != c1 else int(c1)
    r2 = r if r2 != r2 else int(r2)
    c2 = c if c2 != c2 else int(c2)
    if r1 < 1 or c1 < 1 or r2 > r or c2 > c:
        raise _err('subscript invalid', 3301)
    return (r1 - 1, r2, c1 - 1, c2)


def _rsubscript(base, spec):
    A = _mat(base)
    a, b, c, d = _range_bounds(A, spec)
    return _norm(A[a:b, c:d].copy())


def _assign_dtype(A, v):
    """Array A (copied) able to hold value v."""
    if _isstr(v) != (A.dtype == object):
        if A.size:
            raise _err('type mismatch', 3250)
    if _iscplx(v) and A.dtype.kind == 'f':
        return A.astype(complex)
    return A.copy()


def _set_sub(base, args, v):
    A = _mat(base)
    A = _assign_dtype(A, v)
    r, c = A.shape
    if len(args) == 2:
        I = _idx_list(args[0], r)
        J = _idx_list(args[1], c)
        I = slice(None) if I is None else ([I] if type(I) is int else I)
        J = slice(None) if J is None else ([J] if type(J) is int else J)
        if isinstance(I, slice) or isinstance(J, slice):
            ri = np.arange(r)[I]
            cj = np.arange(c)[J]
            sel = np.ix_(ri, cj)
        else:
            sel = np.ix_(I, J)
        tgt_shape = (len(sel[0]), sel[1].shape[1])
    else:
        if r != 1 and c != 1:
            raise _err('subscript invalid', 3301)
        n = r * c
        K = _idx_list(args[0], n)
        K = np.arange(n) if K is None else ([K] if type(K) is int else K)
        K = np.asarray(K)
        if r == 1:
            sel = (np.zeros(len(K), dtype=int), K)
            tgt_shape = (1, len(K))
        else:
            sel = (K, np.zeros(len(K), dtype=int))
            tgt_shape = (len(K), 1)
    if type(v) is np.ndarray:
        if v.shape != tgt_shape:
            raise _err('conformability error', 3200)
        if len(args) == 2:
            A[sel] = v
        else:
            A[sel] = v.ravel()
    else:
        A[sel] = v
    return A


def _set_rsub(base, spec, v):
    A = _assign_dtype(_mat(base), v)
    a, b, c, d = _range_bounds(A, spec)
    if type(v) is np.ndarray:
        if v.shape != (b - a, d - c):
            raise _err('conformability error', 3200)
    A[a:b, c:d] = v
    return A


# =========================================================================== display
def _g12(x):
    return g_fmt(x, 12)


def _g11(x):
    return g_fmt(x, 11)


def _cfmt(z):
    re_, im = z.real, z.imag
    if re_ != re_ or im != im:
        return '.'
    if im == 0:
        return _g11(re_)
    if re_ == 0:
        return _g11(im) + 'i'
    return _g11(re_) + (' + ' if im > 0 else ' - ') + _g11(abs(im)) + 'i'


def _elem_str(x, kind):
    if kind == 'O':
        return str(x)
    if kind == 'c':
        return _cfmt(complex(x))
    return _g12(float(x))


def format_value(v):
    """Text Mata prints for an expression statement."""
    if v is None:
        return ''
    if type(v) is float:
        return '  ' + _g12(v) + '\n'
    if type(v) is complex:
        return '  ' + _cfmt(v) + '\n'
    if type(v) is str:
        return '  ' + v + '\n'
    A = v
    r, c = A.shape
    if r == 0 or c == 0:
        return ''
    if r == 1 and c == 1:
        return format_value(_py(A[0, 0]))
    kind = 'O' if A.dtype == object else A.dtype.kind
    label = None
    lower = False
    if r == c and kind != 'O':
        if kind == 'c':
            H = np.conj(A.T)
            same = (A == H) | (np.isnan(A.real) & np.isnan(H.real))
            if same.all():
                label, lower = '[Hermitian]', True
        else:
            same = (A == A.T) | (np.isnan(A) & np.isnan(A.T))
            if same.all():
                label, lower = '[symmetric]', True
    S = [[(_elem_str(A[i, j], kind) if (not lower or j <= i) else '') for j in range(c)] for i in range(r)]
    W = max(len(s) for row in S for s in row)
    RW = len(str(r))
    # columns per block: whole line (row label, frame, closing bar) within 79 characters
    per = 1
    while per < c and (RW + 4) + 2 + (per + 1) * W + per * 3 + 2 + 1 <= 79:
        per += 1
    out = []
    if label:
        out.append(label)
    blocks = [list(range(k, min(k + per, c))) for k in range(0, c, per)]
    nb = len(blocks)
    for b, cols in enumerate(blocks):
        first, last = b == 0, b == nb - 1
        inner = 2 + len(cols) * W + (len(cols) - 1) * 3 + 2
        head = ' ' * (RW + 4) + ''.join(('  ' if k == 0 else '   ') + str(j + 1).rjust(W) for k, j in enumerate(cols))
        out.append(head)
        frame = ' ' * (RW + 3) + ('+' if first else ' ') + '-' * inner + ('+' if last else '')
        out.append(frame)
        for i in range(r):
            cells = '   '.join(S[i][j].rjust(W) for j in cols)
            line = '  ' + str(i + 1).rjust(RW) + (' |' if first else '  ') + '  ' + cells
            if last:
                line += '  |'
            out.append(line)
        out.append(frame)
    return '\n'.join(out) + '\n'


# =========================================================================== printf
_PF_RE = re.compile(r'%(-)?(0)?(\d+)?(?:\.(\d+))?([fgesx])(c)?')


def _unescape(s):
    out = []
    i, n = 0, len(s)
    while i < n:
        ch = s[i]
        if ch == '\\' and i + 1 < n:
            nx = s[i + 1]
            if nx == 'n':
                out.append('\n')
                i += 2
                continue
            if nx == 't':
                out.append('\t')
                i += 2
                continue
            if nx == '\\':
                out.append('\\')
                i += 2
                continue
            if nx == 'r':
                i += 2
                continue
        out.append(ch)
        i += 1
    return ''.join(out)


def _gfmt_wd(x, w, d, left):
    """Stata's %w.dg: d significant digits; exponential form when the exponent is below -4 or
    above d (mantissa with d-1 decimals, zeros kept), otherwise fixed with trailing zeros dropped;
    one character of the width is kept for the sign, so digits are dropped to fit w-1."""
    if x != x:
        s = '.'
        return s.ljust(w) if left else s.rjust(w)
    neg = x < 0
    ax = abs(x)
    room = w - 1

    def expo(dec):
        m, e = f'{ax:.{dec}e}'.split('e')
        e = int(e)
        return f'{m}e{"+" if e >= 0 else "-"}{abs(e):02d}'
    if ax == 0:
        s = '0'
    else:
        e = int(f'{ax:.{d - 1}e}'.split('e')[1])
        if e < -4 or e > d:
            dec = d - 1
            s = expo(dec)
            while len(s) > room and dec > 1:
                dec -= 1
                s = expo(dec)
        else:
            dec = max(0, d - 1 - e)
            while True:
                s = f'{ax:.{dec}f}'
                if '.' in s:
                    s = s.rstrip('0').rstrip('.')
                if s.startswith('0.'):
                    s = s[1:]
                if len(s) <= room or dec == 0:
                    break
                dec -= 1
            if s in ('', '.'):
                s = '0'
    s = ('-' + s) if neg else s
    if len(s) >= w and not neg:
        s = ' ' + s
    return s.ljust(w) if left else s.rjust(w)


def _fmt_arg(spec, v, where):
    m = _PF_RE.fullmatch(spec)
    left, zero, w, d, typ, comma = m.groups()
    if type(v) is np.ndarray:
        v = _scalar(v, where)
    if typ == 's':
        if type(v) is not str:
            raise _err('real found where string required', 3256, where)
        if w:
            return v.ljust(int(w)) if left else v.rjust(int(w))
        return v
    if typ == 'x':
        raise _err('invalid %fmt', 3302, where)
    if type(v) is str:
        raise _err('string found where real required', 3253, where)
    if type(v) is complex:
        v = v.real
    x = float(v)
    if not w:
        if d is not None:
            if x != x:
                return '.'
            if typ == 'e':
                return f'{x:.{int(d)}e}'
            if typ == 'f':
                return f'{x:.{int(d)}f}'
        if x != x:
            return '.'
        if typ == 'e':
            return f'{x:.4e}'
        return g_fmt(x, 11)
    if typ == 'g' and d is not None and int(d) > 0 and not comma:
        return _gfmt_wd(x, int(w), int(d), bool(left))
    s = fmt_num(x, spec)
    if typ == 'f' and 'e' in s:
        # %w.df too narrow: Stata switches to exponential form with a slot for the sign
        s = s.strip()
        if not s.startswith('-'):
            s = ' ' + s
        s = s.ljust(int(w)) if left else s.rjust(int(w))
    return s


def _sprintf(args, where='printf()', partial=None):
    if not args:
        raise _err('expected format', 3001, where)
    f = _scalar(args[0], where)
    if type(f) is not str:
        raise _err('real found where string required', 3256, where)
    f = _unescape(f)
    vals = args[1:]
    out = [] if partial is None else partial
    k = 0
    i, n = 0, len(f)
    while i < n:
        ch = f[i]
        if ch != '%':
            out.append(ch)
            i += 1
            continue
        if f.startswith('%%', i):
            out.append('%')
            i += 2
            continue
        m = _PF_RE.match(f, i)
        if not m:
            raise _err('invalid %fmt', 3302, where)
        if k >= len(vals):
            raise _err('too few arguments for format', 3001, where)
        out.append(_fmt_arg(m.group(0), vals[k], where))
        k += 1
        i = m.end()
    return ''.join(out)


def _expand_tabs(s):
    if '\t' not in s:
        return s
    lines = s.split('\n')
    return '\n'.join(ln.expandtabs(8) for ln in lines)


# =========================================================================== builtins
def state(ip):
    st = ip.__dict__.get('mata_vars')
    if st is None:
        st = {}
        ip.__dict__['mata_vars'] = st
    return st


def _emit(ip, text):
    """Write Mata output. As in Stata's log, an output line longer than 79 characters is broken
    and continued on a line starting with "> "."""
    if not text:
        return
    text = _expand_tabs(text)
    col = ip.__dict__.get('mata_col', 0)
    out = []
    for k, seg in enumerate(text.split('\n')):
        if k:
            out.append('\n')
            col = 0
        while col + len(seg) > 79:
            take = 79 - col
            out.append(seg[:take] + '\n> ')
            seg = seg[take:]
            col = 2
        out.append(seg)
        col += len(seg)
    ip.__dict__['mata_col'] = col
    ip.write(''.join(out), 'txt')


def _real_arr(v, where):
    a = _mat(v)
    if a.dtype == object:
        raise _err('string found where real required', 3253, where)
    return a


def _square(a, where):
    if a.shape[0] != a.shape[1]:
        raise _err('square matrix required', 3205, where)


def _has_missing(a):
    if a.dtype == object:
        return False
    return bool(np.isnan(a.real).any() or (a.dtype.kind == 'c' and np.isnan(a.imag).any()))


def f_J(ip, a):
    if len(a) != 3:
        raise _err('expected 3 arguments', 3001, 'J()')
    r, c = _int(a[0], 'J()'), _int(a[1], 'J()')
    v = a[2]
    if r < 0 or c < 0:
        raise _err('invalid dimension', 3300, 'J()')
    if type(v) is np.ndarray:
        return _norm(np.tile(v, (r, c)))
    if type(v) is str:
        A = np.empty((r, c), dtype=object)
        A[:] = v
        return _norm(A)
    if type(v) is complex:
        return _norm(np.full((r, c), v, dtype=complex))
    return _norm(np.full((r, c), float(v)))


def f_I(ip, a):
    n = _int(a[0], 'I()')
    m = _int(a[1], 'I()') if len(a) > 1 else n
    return _norm(np.eye(n, m))


def _count_args(a, lo, hi, name):
    if not (lo <= len(a) <= hi):
        raise _err('wrong number of arguments', 3001, name)


def f_rows(ip, a):
    return float(_shape(a[0])[0])


def f_cols(ip, a):
    return float(_shape(a[0])[1])


def f_length(ip, a):
    r, c = _shape(a[0])
    return float(r * c)


def f_sum(ip, a):
    A = _real_arr(a[0], 'sum()')
    if A.size == 0:
        return 0.0
    if A.dtype.kind == 'c':
        return complex(np.nansum(A.real) + 1j * np.nansum(A.imag))
    return float(np.nansum(A))


def f_colsum(ip, a):
    A = _real_arr(a[0], 'colsum()')
    if A.dtype.kind == 'c':
        return _norm((np.nansum(A.real, axis=0) + 1j * np.nansum(A.imag, axis=0)).reshape(1, -1))
    return _norm(np.nansum(A, axis=0).reshape(1, -1))


def f_rowsum(ip, a):
    A = _real_arr(a[0], 'rowsum()')
    if A.dtype.kind == 'c':
        return _norm((np.nansum(A.real, axis=1) + 1j * np.nansum(A.imag, axis=1)).reshape(-1, 1))
    return _norm(np.nansum(A, axis=1).reshape(-1, 1))


def f_mean(ip, a):
    A = _real_arr(a[0], 'mean()')
    if A.dtype.kind == 'c':
        ok = ~np.isnan(A.real).any(axis=1)
    else:
        ok = ~np.isnan(A).any(axis=1)
    B = A[ok]
    if B.shape[0] == 0:
        return _norm(np.full((1, A.shape[1]), NAN))
    return _norm(B.mean(axis=0).reshape(1, -1))


def _minmax(a, fn, name):
    A = _mat(a[0])
    if A.dtype == object:
        vals = [x for x in A.ravel()]
        return (max if fn == 'max' else min)(vals) if vals else ''
    R = A.real if A.dtype.kind == 'c' else A
    R = R[~np.isnan(R)]
    if R.size == 0:
        return NAN
    return float(R.max() if fn == 'max' else R.min())


def f_max(ip, a):
    return _minmax(a, 'max', 'max()')


def f_min(ip, a):
    return _minmax(a, 'min', 'min()')


def _colrow_minmax(a, axis, fn):
    A = _real_arr(a[0], fn + '()').real
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = (np.nanmax if 'max' in fn else np.nanmin)(A, axis=axis)
    return _norm(r.reshape(1, -1) if axis == 0 else r.reshape(-1, 1))


def _elementwise(fn_real, fn_cplx=None, name=''):
    def f(ip, a):
        v = a[0]
        if type(v) is float:
            if v != v:
                return NAN
            try:
                r = fn_real(v)
            except (ValueError, OverflowError, ZeroDivisionError):
                return NAN
            if type(r) is complex:
                return r
            return r if r - r == 0 else NAN
        if type(v) is complex:
            if fn_cplx is None:
                raise _err('complex found where real required', 3253, name)
            return fn_cplx(np.array([[v]]))[0, 0].item()
        A = _real_arr(v, name)
        with np.errstate(all='ignore'):
            if A.dtype.kind == 'c':
                if fn_cplx is None:
                    raise _err('complex found where real required', 3253, name)
                R = fn_cplx(A)
            else:
                R = np.vectorize(lambda x: _safe(fn_real, x), otypes=[float])(A) if A.size else A.copy()
        return _norm(R)
    return f


def _safe(fn, x):
    if x != x:
        return NAN
    try:
        r = fn(x)
    except (ValueError, OverflowError, ZeroDivisionError):
        return NAN
    return r if r - r == 0 else NAN


def _round(x, u=1.0):
    if x != x or u != u:
        return NAN
    if u == 0:
        return x
    return math.floor(x / u + 0.5) * u


def f_round(ip, a):
    if len(a) == 1:
        return _elementwise(lambda x: float(math.floor(x + 0.5)), None, 'round()')(ip, a)
    u = _real_scalar(a[1], 'round()')
    v = a[0]
    if type(v) is float:
        return _round(v, u)
    A = _real_arr(v, 'round()')
    return _norm(np.vectorize(lambda x: _round(x, u), otypes=[float])(A))


def f_mod(ip, a):
    x, y = a[0], a[1]
    if type(x) is float and type(y) is float:
        if x != x or y != y or y == 0:
            return NAN
        return x - y * math.floor(x / y)
    X, Y = _real_arr(x, 'mod()'), _real_arr(y, 'mod()')
    with np.errstate(all='ignore'):
        R = X - Y * np.floor(X / Y)
    return _norm(np.where(Y == 0, NAN, R))


def _sqrt_real(x):
    if x < 0:
        return NAN
    return math.sqrt(x)


def _ln_real(x):
    if x <= 0:
        return NAN
    return math.log(x)


def f_abs(ip, a):
    v = a[0]
    if type(v) is float:
        return abs(v)
    if type(v) is complex:
        return abs(v)
    A = _real_arr(v, 'abs()')
    return _norm(np.abs(A).astype(float))


def f_Re(ip, a):
    v = a[0]
    if type(v) is float:
        return v
    if type(v) is complex:
        return v.real
    A = _real_arr(v, 'Re()')
    return _norm(A.real.astype(float).copy())


def f_Im(ip, a):
    v = a[0]
    if type(v) is float:
        return 0.0
    if type(v) is complex:
        return v.imag
    A = _real_arr(v, 'Im()')
    if A.dtype.kind == 'c':
        return _norm(A.imag.copy())
    return _norm(np.zeros(A.shape))


def f_C(ip, a):
    if len(a) == 1:
        v = a[0]
        if type(v) is float or type(v) is complex:
            return complex(v)
        return _norm(_real_arr(v, 'C()').astype(complex))
    R, I_ = _real_arr(a[0], 'C()'), _real_arr(a[1], 'C()')
    if not _c_conformable(R.shape, I_.shape):
        raise _err('conformability error', 3200, 'C()')
    return _norm((R.real + 1j * I_.real).astype(complex))


def f_conj(ip, a):
    v = a[0]
    if type(v) is complex:
        return v.conjugate()
    if type(v) is np.ndarray and v.dtype.kind == 'c':
        return np.conj(v)
    return v


def f_transposeonly(ip, a):
    v = a[0]
    return v.T.copy() if type(v) is np.ndarray else v


def _sort_perm(A, idx, where):
    r, c = A.shape
    keys = [int(k) for k in _real_arr(idx, where).ravel()]
    for k in keys:
        if k == 0 or abs(k) > c:
            raise _err('subscript invalid', 3301, where)
    perm = list(range(r))
    for k in reversed(keys):
        col = A[:, abs(k) - 1]
        if A.dtype == object:
            keyf = lambda i, col=col: col[i]
        else:
            colr = col.real if A.dtype.kind == 'c' else col
            keyf = lambda i, col=colr: (1, 0.0) if col[i] != col[i] else (0, col[i])
        perm.sort(key=keyf, reverse=(k < 0))
    return perm


def f_sort(ip, a):
    A = _mat(a[0])
    perm = _sort_perm(A, a[1], 'sort()')
    return _norm(A[perm].copy())


def f_order(ip, a):
    A = _mat(a[0])
    perm = _sort_perm(A, a[1], 'order()')
    return _norm(np.array(perm, dtype=float).reshape(-1, 1) + 1)


def f_det(ip, a):
    A = _real_arr(a[0], 'det()')
    _square(A, 'det()')
    if A.size == 0:
        return 1.0
    if _has_missing(A):
        return NAN
    d = np.linalg.det(A)
    return _py(d)


def f_trace(ip, a):
    A = _real_arr(a[0], 'trace()')
    _square(A, 'trace()')
    return _py(np.trace(A)) if A.size else 0.0


def _inv(A, where):
    A = _real_arr(A, where)
    _square(A, where)
    n = A.shape[0]
    if n == 0:
        return A.copy()
    if _has_missing(A):
        return np.full(A.shape, NAN, dtype=A.dtype)
    try:
        R = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return np.full(A.shape, NAN, dtype=A.dtype)
    if not np.isfinite(R).all():
        return np.full(A.shape, NAN, dtype=A.dtype)
    # treat as singular when the reciprocal condition number is negligible (Stata returns missing)
    try:
        rc = 1.0 / (np.linalg.norm(A, 1) * np.linalg.norm(R, 1))
        if rc < 1e-16 * n:
            return np.full(A.shape, NAN, dtype=A.dtype)
    except (FloatingPointError, ZeroDivisionError):
        pass
    return R


def f_luinv(ip, a):
    return _norm(_inv(a[0], 'luinv()'))


def f_qrinv(ip, a):
    A = _real_arr(a[0], 'qrinv()')
    if A.shape[0] == A.shape[1]:
        return _norm(_inv(A, 'qrinv()'))
    return _norm(np.linalg.pinv(A))


def f_pinv(ip, a):
    return _norm(np.linalg.pinv(_real_arr(a[0], 'pinv()')))


def f_invsym(ip, a):
    A = _real_arr(a[0], 'invsym()')
    _square(A, 'invsym()')
    if A.size == 0:
        return A.copy()
    if _has_missing(A):
        return _norm(np.full(A.shape, NAN))
    return _norm(_invsym_np(A.real))


def f_cholesky(ip, a):
    A = _real_arr(a[0], 'cholesky()')
    _square(A, 'cholesky()')
    if A.size == 0:
        return A.copy()
    try:
        L = np.linalg.cholesky(A)
        if not np.isfinite(L).all():
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        # not positive definite: Stata returns a lower triangle of missing values
        return _norm(np.where(np.tri(A.shape[0], dtype=bool), NAN, 0.0))
    return _norm(L)


def f_cholinv(ip, a):
    A = _real_arr(a[0], 'cholinv()')
    _square(A, 'cholinv()')
    try:
        L = np.linalg.cholesky(A)
        if not np.isfinite(L).all():
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        return _norm(np.full(A.shape, NAN))
    Li = np.linalg.inv(L)
    R = Li.T @ Li
    return _norm((R + R.T) / 2)


def f_lusolve(ip, a):
    A, B = _real_arr(a[0], 'lusolve()'), _real_arr(a[1], 'lusolve()')
    _square(A, 'lusolve()')
    if A.shape[0] != B.shape[0]:
        raise _err('conformability error', 3200, 'lusolve()')
    Ai = _inv(A, 'lusolve()')
    if np.isnan(Ai).any():
        return _norm(np.full((A.shape[1], B.shape[1]), NAN))
    try:
        return _norm(np.linalg.solve(A, B))
    except np.linalg.LinAlgError:
        return _norm(np.full((A.shape[1], B.shape[1]), NAN))


def _order_desc(vals):
    """Stata's order for eigenvalues: descending modulus; ties keep the reverse of LAPACK's order."""
    asc = np.argsort(np.abs(vals), kind='stable')
    return asc[::-1]


def f_eigensystem(ip, a, setters):
    A = _real_arr(a[0], 'eigensystem()')
    _square(A, 'eigensystem()')
    if _has_missing(A):
        raise _err('matrix has missing values', 504, 'eigensystem()')
    w, X = np.linalg.eig(A)
    o = _order_desc(w)
    w = w[o].astype(complex)
    X = X[:, o].astype(complex)
    setters[1](_norm(X))
    setters[2](_norm(w.reshape(1, -1)))
    return None


def f_eigenvalues(ip, a):
    A = _real_arr(a[0], 'eigenvalues()')
    _square(A, 'eigenvalues()')
    if _has_missing(A):
        raise _err('matrix has missing values', 504, 'eigenvalues()')
    w = np.linalg.eigvals(A)
    o = _order_desc(w)
    return _norm(w[o].astype(complex).reshape(1, -1))


def _symeig(A, where):
    A = _real_arr(A, where)
    _square(A, where)
    if _has_missing(A):
        raise _err('matrix has missing values', 504, where)
    try:
        import scipy.linalg as sl
        w, X = sl.eigh(A, driver='evr')
    except Exception:   # noqa: BLE001
        w, X = np.linalg.eigh(A)
    return w[::-1].copy(), X[:, ::-1].copy()


def f_symeigensystem(ip, a, setters):
    w, X = _symeig(a[0], 'symeigensystem()')
    setters[1](_norm(X))
    setters[2](_norm(w.reshape(1, -1)))
    return None


def f_symeigenvalues(ip, a):
    w, _ = _symeig(a[0], 'symeigenvalues()')
    return _norm(w.reshape(1, -1))


def f_geigensystem(ip, a, setters):
    A = _real_arr(a[0], 'geigensystem()')
    B = _real_arr(a[1], 'geigensystem()')
    _square(A, 'geigensystem()')
    if A.shape != B.shape:
        raise _err('conformability error', 3200, 'geigensystem()')
    if _has_missing(A) or _has_missing(B):
        raise _err('matrix has missing values', 504, 'geigensystem()')
    from scipy.linalg import lapack
    if A.dtype.kind == 'c' or B.dtype.kind == 'c':
        alpha, beta, vl, vr, work, info = lapack.zggev(A.T.copy(), B.T.copy(), compute_vl=1, compute_vr=0)
        X = np.asarray(vl, dtype=complex)
        w = np.asarray(alpha, dtype=complex)
        v = np.asarray(beta)
    else:
        # Stata hands its row-major matrices to LAPACK, i.e. works with the transposes and their
        # left eigenvectors; reproducing that gives Stata's scaling of w and v
        alphar, alphai, beta, vl, vr, work, info = lapack.dggev(A.T.copy(), B.T.copy(), compute_vl=1, compute_vr=0)
        n = A.shape[0]
        w = alphar + 1j * alphai
        X = np.zeros((n, n), dtype=complex)
        j = 0
        while j < n:
            if alphai[j] != 0 and j + 1 < n:
                X[:, j] = vl[:, j] + 1j * vl[:, j + 1]
                X[:, j + 1] = vl[:, j] - 1j * vl[:, j + 1]
                j += 2
            else:
                X[:, j] = vl[:, j]
                j += 1
        v = np.asarray(beta, dtype=float)
    if info != 0:
        raise _err('eigenvalues could not be computed', 3352, 'geigensystem()')
    with np.errstate(all='ignore'):
        lam = np.where(v != 0, np.abs(w) / np.where(v == 0, 1, np.abs(v)), INF)
    o = _order_desc(lam)
    setters[2](_norm(X[:, o]))
    setters[3](_norm(w[o].reshape(1, -1)))
    if np.iscomplexobj(v):
        setters[4](_norm(v[o].reshape(1, -1)))
    else:
        setters[4](_norm(v[o].astype(float).reshape(1, -1)))
    return None


def _rng_dims(a, where):
    r, c = _int(a[0], where), _int(a[1], where)
    if r < 0 or c < 0:
        raise _err('invalid dimension', 3300, where)
    return r, c


def f_rnormal(ip, a):
    if len(a) == 4 and a[0] == 1.0 and a[1] == 1.0 and type(a[2]) is float and type(a[3]) is float:
        m, s = a[2], a[3]
        if m == m and s == s:
            return float(ip.rng.normal(m, s))
        return NAN
    _count_args(a, 4, 4, 'rnormal()')
    r, c = _rng_dims(a, 'rnormal()')
    m, s = a[2], a[3]
    if type(m) is float and type(s) is float:
        if r == 1 and c == 1:
            return float(ip.rng.normal(m, s)) if s == s and m == m else NAN
        return _norm(ip.rng.normal(m, s, (r, c)))
    M, S = _real_arr(m, 'rnormal()'), _real_arr(s, 'rnormal()')
    sh = np.broadcast_shapes(M.shape, S.shape)
    base = np.broadcast_to(M, sh)
    sd = np.broadcast_to(S, sh)
    out = np.tile(ip.rng.standard_normal((r * sh[0], c * sh[1])), 1)
    out = out * np.tile(sd, (r, c)) + np.tile(base, (r, c))
    return _norm(out)


def f_runiform(ip, a):
    _count_args(a, 2, 4, 'runiform()')
    r, c = _rng_dims(a, 'runiform()')
    lo = _real_scalar(a[2]) if len(a) > 2 else 0.0
    hi = _real_scalar(a[3]) if len(a) > 3 else 1.0
    u = ip.rng.uniform01(r * c).reshape(r, c) * (hi - lo) + lo   # filled row by row, as Mata
    return _norm(u)


def f_runiformint(ip, a):
    _count_args(a, 4, 4, 'runiformint()')
    r, c = _rng_dims(a, 'runiformint()')
    lo, hi = _real_scalar(a[2]), _real_scalar(a[3])
    return _norm(ip.rng.runiformint(lo, hi, r * c).reshape(r, c))


def f_rseed(ip, a):
    if a:
        ip.seed = _int(a[0], 'rseed()')
        ip.rng.seed(ip.seed)
        return None
    return 0.0


def f_diag(ip, a):
    A = _mat(a[0])
    if A.shape[0] == 1 or A.shape[1] == 1:
        return _norm(np.diag(A.ravel()))
    return _norm(np.diag(np.diag(A)))


def f_diagonal(ip, a):
    A = _mat(a[0])
    return _norm(np.diag(A).reshape(-1, 1).copy())


def f_printf(ip, a):
    part = []
    try:
        txt = _sprintf(a, partial=part)
    except MataError:
        _emit(ip, ''.join(part))
        raise
    _emit(ip, txt)
    return None


def f_sprintf(ip, a):
    return _sprintf(a, 'sprintf()')


def f_display(ip, a):
    v = _scalar(a[0], 'display()')
    if type(v) is not str:
        raise _err('real found where string required', 3256, 'display()')
    txt = re.sub(r'\{(txt|text|res|result|err|error|inp|input|com|bf|sf|it)\}', '', v)
    txt = re.sub(r'\{hline (\d+)\}', lambda m: '-' * int(m.group(1)), txt)
    _emit(ip, txt + '\n')
    return None


def f_displayas(ip, a):
    return None


def f_strofreal(ip, a):
    x = _real_scalar(a[0], 'strofreal()')
    if len(a) > 1:
        f = _scalar(a[1], 'strofreal()')
        return fmt_num(x, f).strip()
    return g_fmt(x, 9)


def f_strlen(ip, a):
    v = a[0]
    if type(v) is str:
        return float(len(v))
    A = _mat(v)
    return _norm(np.vectorize(lambda s: float(len(s)), otypes=[float])(A))


def f_isreal(ip, a):
    return 1.0 if _eltype(a[0]) == 'real' else 0.0


def f_iscomplex(ip, a):
    return 1.0 if _eltype(a[0]) == 'complex' else 0.0


def f_isstring(ip, a):
    return 1.0 if _eltype(a[0]) == 'string' else 0.0


def f_missing(ip, a):
    A = _mat(a[0])
    if A.dtype == object:
        return float(sum(1 for s in A.ravel() if s == ''))
    return float(np.isnan(A.real).sum())


def f_hasmissing(ip, a):
    return 1.0 if f_missing(ip, a) > 0 else 0.0


def f_norm(ip, a):
    A = _real_arr(a[0], 'norm()')
    return float(np.linalg.norm(A.ravel())) if (A.shape[0] == 1 or A.shape[1] == 1) else float(np.linalg.norm(A, 2))




def f_variance(ip, a):
    A = _real_arr(a[0], 'variance()').real
    A = A[~np.isnan(A).any(axis=1)]
    return _norm(np.atleast_2d(np.cov(A, rowvar=False, ddof=1)))


def f_correlation(ip, a):
    A = _real_arr(a[0], 'correlation()').real
    A = A[~np.isnan(A).any(axis=1)]
    return _norm(np.atleast_2d(np.corrcoef(A, rowvar=False)))


def f_rowshape(ip, a):
    A = _mat(a[0])
    r = _int(a[1], 'rowshape()')
    if r == 0 or A.size % r:
        raise _err('conformability error', 3200, 'rowshape()')
    return _norm(A.reshape(r, -1).copy())


def f_colshape(ip, a):
    A = _mat(a[0])
    c = _int(a[1], 'colshape()')
    if c == 0 or A.size % c:
        raise _err('conformability error', 3200, 'colshape()')
    return _norm(A.reshape(-1, c).copy())


def f_vec(ip, a):
    A = _mat(a[0])
    return _norm(A.T.reshape(-1, 1).copy())


def f_range(ip, a):
    x, y, d = (_real_scalar(v, 'range()') for v in a[:3])
    if d == 0:
        raise _err('invalid', 3300, 'range()')
    n = int(math.floor(abs(y - x) / abs(d) + 1e-9)) + 1
    step = abs(d) if y >= x else -abs(d)
    return _norm((x + step * np.arange(n)).reshape(-1, 1))


def f_st_matrix(ip, a):
    name = _scalar(a[0], 'st_matrix()')
    from . import expr as E
    if len(a) == 1:
        M = ip.matrices.get(name)
        if M is None:
            m = re.match(r'^(r|e)\((\w+)\)$', name)
            if m:
                R = ip.r if m.group(1) == 'r' else ip.e
                M = R.matrices.get(m.group(2))
        if M is None:
            return _norm(np.zeros((0, 0)))
        return _norm(np.array(M.a, dtype=float).copy())
    A = _real_arr(a[1], 'st_matrix()').real
    ip.matrices[name] = E.Matrix(A.copy())
    return None


def f_st_numscalar(ip, a):
    name = _scalar(a[0], 'st_numscalar()')
    if len(a) == 1:
        m = re.match(r'^(r|e)\((\w+)\)$', name)
        if m:
            R = ip.r if m.group(1) == 'r' else ip.e
            return float(R.scalars.get(m.group(2), NAN))
        v = ip.scalars.get(name)
        if v is None or isinstance(v, str):
            return _norm(np.zeros((0, 0)))
        return float(v)
    ip.scalars[name] = float(_real_scalar(a[1], 'st_numscalar()'))
    return None


def f_st_local(ip, a):
    name = _scalar(a[0], 'st_local()')
    if len(a) == 1:
        return ip.locals.get(name, '')
    v = _scalar(a[1], 'st_local()')
    if type(v) is not str:
        raise _err('real found where string required', 3256, 'st_local()')
    ip.locals[name] = v
    return None


def f_st_global(ip, a):
    name = _scalar(a[0], 'st_global()')
    if len(a) == 1:
        return ip.globals.get(name, '')
    v = _scalar(a[1], 'st_global()')
    ip.globals[name] = v if type(v) is str else g_fmt(v, 18)
    return None








BUILTINS = {
    'J': f_J, 'I': f_I, 'rows': f_rows, 'cols': f_cols, 'length': f_length,
    'sum': f_sum, 'quadsum': f_sum, 'colsum': f_colsum, 'quadcolsum': f_colsum,
    'rowsum': f_rowsum, 'quadrowsum': f_rowsum, 'mean': f_mean,
    'max': f_max, 'min': f_min,
    'colmax': lambda ip, a: _colrow_minmax(a, 0, 'colmax'), 'colmin': lambda ip, a: _colrow_minmax(a, 0, 'colmin'),
    'rowmax': lambda ip, a: _colrow_minmax(a, 1, 'rowmax'), 'rowmin': lambda ip, a: _colrow_minmax(a, 1, 'rowmin'),
    'abs': f_abs,
    'sqrt': _elementwise(_sqrt_real, np.sqrt, 'sqrt()'),
    'exp': _elementwise(math.exp, np.exp, 'exp()'),
    'ln': _elementwise(_ln_real, np.log, 'ln()'),
    'log': _elementwise(_ln_real, np.log, 'log()'),
    'log10': _elementwise(lambda x: math.log10(x) if x > 0 else NAN, np.log10, 'log10()'),
    'sin': _elementwise(math.sin, np.sin, 'sin()'), 'cos': _elementwise(math.cos, np.cos, 'cos()'),
    'tan': _elementwise(math.tan, np.tan, 'tan()'), 'atan': _elementwise(math.atan, np.arctan, 'atan()'),
    'floor': _elementwise(lambda x: float(math.floor(x)), None, 'floor()'),
    'ceil': _elementwise(lambda x: float(math.ceil(x)), None, 'ceil()'),
    'trunc': _elementwise(lambda x: float(math.trunc(x)), None, 'trunc()'),
    'sign': _elementwise(lambda x: float((x > 0) - (x < 0)), None, 'sign()'),
    'round': f_round, 'mod': f_mod,
    'Re': f_Re, 'Im': f_Im, 'C': f_C, 'conj': f_conj, 'transposeonly': f_transposeonly,
    'sort': f_sort, 'order': f_order, 'det': f_det, 'trace': f_trace,
    'luinv': f_luinv, 'qrinv': f_qrinv, 'pinv': f_pinv, 'invsym': f_invsym,
    'cholesky': f_cholesky, 'cholinv': f_cholinv, 'lusolve': f_lusolve, 'qrsolve': f_lusolve,
    'cholsolve': f_lusolve,
    'eigenvalues': f_eigenvalues, 'symeigenvalues': f_symeigenvalues,
    'rnormal': f_rnormal, 'runiform': f_runiform, 'runiformint': f_runiformint, 'rseed': f_rseed,
    'diag': f_diag, 'diagonal': f_diagonal,
    'printf': f_printf, 'sprintf': f_sprintf, 'display': f_display, 'displayas': f_displayas,
    'strofreal': f_strofreal, 'strlen': f_strlen, 'ustrlen': f_strlen,
    'isreal': f_isreal, 'iscomplex': f_iscomplex, 'isstring': f_isstring,
    'missing': f_missing, 'hasmissing': f_hasmissing, 'norm': f_norm,
    'variance': f_variance, 'correlation': f_correlation,
    'rowshape': f_rowshape, 'colshape': f_colshape, 'vec': f_vec, 'range': f_range,
    'st_matrix': f_st_matrix, 'st_numscalar': f_st_numscalar, 'st_local': f_st_local,
    'st_global': f_st_global,
}
# functions with output arguments: name -> (function, positions of the arguments it sets)
OUTARG = {
    'eigensystem': (f_eigensystem, (1, 2)),
    'symeigensystem': (f_symeigensystem, (1, 2)),
    'geigensystem': (f_geigensystem, (2, 3, 4)),
}


# =========================================================================== user functions
class FuncPtr:
    """&f(): the address of a function (only used to hand an evaluator to optimize())."""
    __slots__ = ('name',)

    def __init__(self, name):
        self.name = name


class UFunc:
    __slots__ = ('name', 'params', 'nreq', 'rettype', 'py', 'nbytes')

    def __init__(self, name, params, nreq, rettype, py, nbytes):
        self.name, self.params, self.nreq, self.rettype, self.py, self.nbytes = name, params, nreq, rettype, py, nbytes


def _funcs(ip):
    V = state(ip)
    F = V.get('\x00funcs')
    if F is None:
        F = V['\x00funcs'] = {}
    return F


def _empty():
    return np.zeros((0, 0))


def _node_size(n):
    if isinstance(n, tuple):
        return 1 + sum(_node_size(x) for x in n)
    if isinstance(n, list):
        return sum(_node_size(x) for x in n)
    return 1


def _define_function(ip, node):
    _, name, params, nreq, rettype, body = node
    comp = Compiler(ip, func_mode=True)
    py = comp.function(body)
    # (`mata describe` shows the size of the compiled code; this is only a rough stand-in)
    _funcs(ip)[name] = UFunc(name, params, nreq, rettype, py, 8 * _node_size(body) + 8 * len(params))
    used, made = set(), set()
    _names(body, used, made)
    notes = [f'note: argument {a} unused.' for a in params if a not in used and a not in made]
    if notes:
        _emit(ip, '\n'.join(notes) + '\n')


def _frame_error(e, name):
    """Error raised inside user function `name`: show where it happened, as Stata does."""
    lines = e.text.split('\n')
    tag = f'{"<istmt>":>24}:'
    if len(lines) == 1 and lines[0].startswith(tag):
        lines = [f'{name + "()":>24}:' + lines[0][len(tag):], f'{"<istmt>":>24}:     -  function returned error']
    elif lines and lines[-1].startswith(tag):
        lines.insert(len(lines) - 1, f'{name + "()":>24}:     -  function returned error')
    return MataError('\n'.join(lines), e.rc)


def _run_user(ip, name, vals):
    """Call user function `name` with argument values; returns (result, locals)."""
    F = _funcs(ip).get(name)
    if F is None:
        raise _err(f'{name}() not found', 3499)
    n = len(vals)
    if n < F.nreq or n > len(F.params):
        want = F.nreq if F.nreq == len(F.params) else f'{F.nreq} to {len(F.params)}'
        raise _err(f'expected {want} arguments but received {n}', 3001, name + '()')
    L = {'\x00nargs': float(n)}
    for i in range(n):
        v = vals[i]
        if v is None:
            raise _err('expression has no value (void)', 3000)
        L[F.params[i]] = v
    try:
        r = F.py(ip, L)
    except MataError as e:
        raise _frame_error(e, name) from None
    except KeyError as e:
        raise _frame_error(_err(f'{e.args[0]} not found', 3499), name) from None
    except RecursionError:
        raise _err('stack overflow', 3000, name + '()') from None
    return r, L, F


def _ucall(ip, V, name, vals, names):
    r, L, F = _run_user(ip, name, vals)
    # Mata passes arguments by reference: what the function assigned to a parameter goes back to
    # the caller's variable
    for i, nm in enumerate(names):
        if nm is not None and i < len(vals):
            nv = L.get(F.params[i], _ABSENT)
            if nv is not _ABSENT and nv is not vals[i]:
                V[nm] = nv
    return _empty() if r is None else r


# =========================================================================== Stata data
_VIEWS = {}       # id(array) -> (array, ip, varnames, rows): st_view() views, written through


def _obs_index(ip, spec, where):
    n = ip.data.n
    if type(spec) is float and spec != spec:
        return np.arange(n)
    A = _real_arr(spec, where).real
    if A.size == 0:
        return np.zeros(0, dtype=int)
    if A.shape[1] == 2 and A.shape[0] >= 1 and not (A.shape[0] == 1 and False):
        if A.shape[0] == 1 or A.shape[1] == 2:
            parts = []
            for a, b in A:
                a = 1 if a != a else int(a)
                b = n if b != b else int(b)
                if a < 1 or b > n or a > b + 1:
                    raise _err('invalid observation number', 3500, where)
                parts.append(np.arange(a - 1, b))
            return np.concatenate(parts) if parts else np.zeros(0, dtype=int)
    v = A.ravel()
    if np.isnan(v).any():
        if v.size == 1:
            return np.arange(n)
        raise _err('invalid observation number', 3500, where)
    idx = v.astype(int)
    if idx.size and (idx.min() < 1 or idx.max() > n):
        raise _err('invalid observation number', 3500, where)
    return idx - 1


def _var_list(ip, spec, where):
    d = ip.data
    if type(spec) is float and spec != spec:
        return list(d.vars)
    if _isstr(spec):
        toks = [t for s in _mat(spec).ravel() for t in str(s).split()]
        try:
            return d.expand_varlist(toks)
        except StataError:
            raise _err('invalid Stata variable name', 3500, where) from None
    out = []
    for k in _real_arr(spec, where).real.ravel():
        if k != k or int(k) < 1 or int(k) > len(d.vars):
            raise _err('invalid Stata variable index', 3500, where)
        out.append(d.vars[int(k) - 1])
    return out


def f_st_nobs(ip, a):
    return float(ip.data.n)


def f_st_nvar(ip, a):
    return float(len(ip.data.vars))


def _st_get(ip, a, where, strings):
    _count_args(a, 2, 3, where)
    d = ip.data
    rows = _obs_index(ip, a[0], where)
    names = _var_list(ip, a[1], where)
    cols = []
    for nm in names:
        if d.isstr(nm) != strings:
            if not strings:
                # st_data() returns missing values for a string variable
                cols.append(np.full(len(rows), NAN))
                continue
            raise _err('numeric variable found where string required', 3253, where)
        c = d.cols[nm]
        cols.append(np.asarray(c, dtype=object if strings else float)[rows])
    if cols:
        A = np.column_stack(cols)
        if strings:
            A = A.astype(object)
    else:
        A = np.zeros((len(rows), 0), dtype=object if strings else float)
    if len(a) > 2 and not strings:
        sel = a[2]
        if type(sel) is float and sel == 0:
            A = A[~np.isnan(A).any(axis=1)] if A.size else A
        elif _isstr(sel) and _scalar(sel) != '':
            sv = np.asarray(d.cols[d.resolve(_scalar(sel))], dtype=float)[rows]
            A = A[(sv != 0) & ~np.isnan(sv)]
    return _norm(A.copy())


def f_st_data(ip, a):
    return _st_get(ip, a, 'st_data()', False)


def f_st_sdata(ip, a):
    return _st_get(ip, a, 'st_sdata()', True)


def _st_put(ip, a, where, strings):
    _count_args(a, 3, 3, where)
    d = ip.data
    rows = _obs_index(ip, a[0], where)
    names = _var_list(ip, a[1], where)
    X = _mat(a[2])
    if (X.dtype == object) != strings:
        raise _err('type mismatch', 3250, where)
    if X.shape == (1, 1):
        X = np.broadcast_to(X, (len(rows), len(names)))
    if X.shape != (len(rows), len(names)):
        raise _err('conformability error', 3200, where)
    for j, nm in enumerate(names):
        if d.isstr(nm) != strings:
            raise _err('type mismatch', 3250, where)
        col = np.array(d.cols[nm], dtype=object if strings else float)
        col[rows] = X[:, j].real if not strings and X.dtype.kind == 'c' else X[:, j]
        d.set_col(nm, col)
    return None


def f_st_store(ip, a):
    return _st_put(ip, a, 'st_store()', False)


def f_st_sstore(ip, a):
    return _st_put(ip, a, 'st_sstore()', True)


def f_st_addobs(ip, a):
    n = _int(a[0], 'st_addobs()')
    if n < 0:
        raise _err('invalid number of observations', 3300, 'st_addobs()')
    ip.data.set_obs(ip.data.n + n)
    return None


def f_st_addvar(ip, a):
    _count_args(a, 2, 3, 'st_addvar()')
    d = ip.data
    names = [t for s in _mat(a[1]).ravel() for t in str(s).split()]
    types = [str(s) for s in _mat(a[0]).ravel()]
    if len(types) == 1:
        types = types * len(names)
    if len(types) != len(names):
        raise _err('conformability error', 3200, 'st_addvar()')
    idx = []
    for typ, nm in zip(types, names):
        if d.has(nm):
            raise _err(f'variable {nm} already defined', 110, 'st_addvar()')
        if typ.startswith('str'):
            d.add_var(nm, [''] * d.n, typ if typ != 'strL' else 'strL')
        else:
            d.add_var(nm, np.full(d.n, np.nan), typ)
        idx.append(float(len(d.vars)))
    if len(idx) == 1:
        return idx[0]
    return np.array([idx])


def f_st_varindex(ip, a):
    d = ip.data
    names = [t for s in _mat(a[0]).ravel() for t in str(s).split()]
    out = []
    for nm in names:
        r = d.resolve(nm, allow_abbrev=bool(len(a) > 1 and _truth(a[1])), required=False)
        out.append(float(d.vars.index(r) + 1) if r else NAN)
    if len(out) == 1:
        return out[0]
    return np.array([out])


def f_st_view(ip, a, setters):
    _count_args(a, 3, 4, 'st_view()')
    vals = [a[1], a[2]] + ([a[3]] if len(a) > 3 else [])
    A = _st_get(ip, vals, 'st_view()', False)
    A = _mat(A).copy() if type(A) is np.ndarray else np.array([[A]])
    rows = _obs_index(ip, a[1], 'st_view()')
    names = _var_list(ip, a[2], 'st_view()')
    if len(a) > 3:
        rows = rows[:A.shape[0]]
    _VIEWS[id(A)] = (A, ip, names, rows)
    setters[0](A)
    return None


def _view_set(base, i, j, v):
    """Element (i, j) of an st_view() view was set: store it in the dataset too."""
    ent = _VIEWS.get(id(base))
    if ent is None or ent[0] is not base:
        return
    _, ip, names, rows = ent
    d = ip.data
    nm = names[j]
    col = np.array(d.cols[nm], dtype=float)
    col[rows[i]] = v
    d.set_col(nm, col)


def _view_rebind(old, new):
    ent = _VIEWS.pop(id(old), None)
    if ent is None or ent[0] is not old or type(new) is not np.ndarray or new.shape != old.shape:
        return
    _, ip, names, rows = ent
    d = ip.data
    for j, nm in enumerate(names):
        col = np.array(d.cols[nm], dtype=float)
        col[rows] = new[:, j].real
        d.set_col(nm, col)
    _VIEWS[id(new)] = (new, ip, names, rows)


def _stata_matrix(ip, name, where):
    M = ip.matrices.get(name)
    if M is None:
        m = re.match(r'^(r|e)\((\w+)\)$', name)
        if m:
            R = ip.r if m.group(1) == 'r' else ip.e
            M = R.matrices.get(m.group(2))
    if M is None:
        raise _err(f'matrix {name} not found', 3499, where)
    return M


def _stripe(ip, a, which):
    where = f'st_matrix{which}stripe()'
    name = _scalar(a[0], where)
    M = _stata_matrix(ip, name, where)
    names = M.colnames if which == 'col' else M.rownames
    if len(a) == 1:
        S = np.empty((len(names), 2), dtype=object)
        for k, nm in enumerate(names):
            eq, _, n2 = nm.rpartition(':')
            S[k, 0], S[k, 1] = eq, n2
        return _norm(S)
    S = _mat(a[1])
    if S.dtype != object or S.shape != (len(names), 2):
        raise _err('conformability error', 3200, where)
    new = [f'{e}:{n2}' if e else str(n2) for e, n2 in S]
    if which == 'col':
        M.colnames = new
    else:
        M.rownames = new
    return None


def f_st_matrixcolstripe(ip, a):
    return _stripe(ip, a, 'col')


def f_st_matrixrowstripe(ip, a):
    return _stripe(ip, a, 'row')


def f_st_strscalar(ip, a):
    name = _scalar(a[0], 'st_strscalar()')
    if len(a) == 1:
        v = ip.scalars.get(name, '')
        return v if isinstance(v, str) else ''
    ip.scalars[name] = str(_scalar(a[1], 'st_strscalar()'))
    return None


# =========================================================================== matrix functions
def _with_const(A, c):
    A = _real_arr(A, 'cross()').real
    if type(c) is not float:
        c = _real_scalar(c, 'cross()')
    if c != 0:
        A = np.hstack([A, np.ones((A.shape[0], 1))])
    return A


def _cross(a, where):
    n = len(a)
    if n == 2:
        X, xc, w, Z, zc = a[0], 0.0, None, a[1], 0.0
    elif n == 3:
        X, w, Z = a
        xc = zc = 0.0
    elif n == 4:
        X, xc, Z, zc = a
        w = None
    elif n == 5:
        X, xc, w, Z, zc = a
    else:
        raise _err('wrong number of arguments', 3001, where)
    same = X is Z or (type(X) is np.ndarray and type(Z) is np.ndarray and X.shape == Z.shape and
                      np.array_equal(X, Z, equal_nan=True)) or (type(X) is float and X == Z)
    same = same and xc == zc
    Xa, Za = _with_const(X, xc), _with_const(Z, zc)
    if Xa.shape[0] != Za.shape[0]:
        raise _err('conformability error', 3200, where)
    ok = ~np.isnan(Xa).any(axis=1) & ~np.isnan(Za).any(axis=1)
    if w is not None:
        W = _real_arr(w, where).real
        if W.shape == (1, 1):
            W = np.full((Xa.shape[0], 1), W[0, 0])
        if W.shape != (Xa.shape[0], 1):
            raise _err('conformability error', 3200, where)
        ok &= ~np.isnan(W[:, 0])
        R = Xa[ok].T @ (W[ok] * Za[ok])
    else:
        R = Xa[ok].T @ Za[ok]
    if same and R.shape[0] == R.shape[1]:
        R = (R + R.T) / 2
    return _norm(R)


def f_cross2(ip, a):
    return _cross(a, 'cross()')


def f_quadcross(ip, a):
    return _cross(a, 'quadcross()')


def f_vech(ip, a):
    A = _mat(a[0])
    _square(A, 'vech()')
    n = A.shape[0]
    return _norm(np.array([A[i, j] for j in range(n) for i in range(j, n)], dtype=A.dtype).reshape(-1, 1))


def f_invvech(ip, a):
    v = _mat(a[0]).ravel()
    n = int(round((math.sqrt(8 * len(v) + 1) - 1) / 2))
    if n * (n + 1) // 2 != len(v):
        raise _err('conformability error', 3200, 'invvech()')
    A = np.zeros((n, n), dtype=v.dtype)
    k = 0
    for j in range(n):
        for i in range(j, n):
            A[i, j] = A[j, i] = v[k]
            k += 1
    return _norm(A)


def f_svd(ip, a, setters):
    A = _real_arr(a[0], 'svd()')
    if _has_missing(A):
        raise _err('matrix has missing values', 504, 'svd()')
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    setters[1](_norm(U))
    setters[2](_norm(s.reshape(-1, 1)))
    setters[3](_norm(Vt))
    return None


def f_svdsv(ip, a):
    A = _real_arr(a[0], 'svdsv()')
    if _has_missing(A):
        raise _err('matrix has missing values', 504, 'svdsv()')
    return _norm(np.linalg.svd(A, compute_uv=False).reshape(-1, 1))


def f_select(ip, a):
    X = _mat(a[0])
    v = _real_arr(a[1], 'select()').real
    r, c = X.shape
    if v.shape == (1, 1) and not (r == 1 and c == 1):
        if r == 1:
            v = np.full((1, c), v[0, 0])
        else:
            v = np.full((r, 1), v[0, 0])
    if v.shape[0] == 1 and v.shape[1] == c and not (v.shape[1] == 1 and r != 1):
        keep = v[0] != 0
        return _norm(X[:, keep].copy())
    if v.shape[1] == 1 and v.shape[0] == r:
        keep = v[:, 0] != 0
        return _norm(X[keep, :].copy())
    raise _err('conformability error', 3200, 'select()')


def f_selectindex(ip, a):
    v = _real_arr(a[0], 'selectindex()').real
    idx = np.flatnonzero(v.ravel() != 0).astype(float) + 1
    if v.shape[0] == 1 and v.shape[1] != 1:
        return _norm(idx.reshape(1, -1))
    return _norm(idx.reshape(-1, 1))


def _miss_mask(A):
    if A.dtype == object:
        return A == ''
    return np.isnan(A.real)


def f_colmissing(ip, a):
    return _norm(_miss_mask(_mat(a[0])).sum(axis=0).astype(float).reshape(1, -1))


def f_rowmissing(ip, a):
    return _norm(_miss_mask(_mat(a[0])).sum(axis=1).astype(float).reshape(-1, 1))


def f_nonmissing(ip, a):
    A = _mat(a[0])
    return float(A.size - _miss_mask(A).sum())


def f_editmissing(ip, a):
    A = _mat(a[0]).copy()
    v = _scalar(a[1], 'editmissing()')
    if A.dtype == object:
        A[A == ''] = v
    else:
        if type(v) is complex and A.dtype.kind == 'f':
            A = A.astype(complex)
        A[np.isnan(A.real)] = v
    return _norm(A)


def f_uniqrows(ip, a):
    A = _mat(a[0])
    if A.size == 0:
        return _norm(A.copy())
    if A.dtype == object:
        keys = [tuple(r) for r in A]
    else:
        R = A.real
        keys = [tuple((1, 0.0) if x != x else (0, x) for x in r) for r in R]
    order = sorted(range(A.shape[0]), key=lambda i: keys[i])
    out = []
    last = None
    for i in order:
        if last is None or keys[i] != keys[last]:
            out.append(i)
        last = i
    return _norm(A[out].copy())


def f_rank(ip, a):
    A = _real_arr(a[0], 'rank()')
    return float(np.linalg.matrix_rank(A)) if A.size else 0.0


def f_runningsum(ip, a):
    A = _real_arr(a[0], 'runningsum()')
    r = np.cumsum(np.nan_to_num(A.ravel(), nan=0.0))
    return _norm(r.reshape(A.shape))


def f_rangen(ip, a):
    x, y = _real_scalar(a[0], 'rangen()'), _real_scalar(a[1], 'rangen()')
    n = _int(a[2], 'rangen()')
    if n <= 0:
        return _norm(np.zeros((0, 1)))
    if n == 1:
        return x
    return _norm(np.array([x + (y - x) * k / (n - 1) for k in range(n)]).reshape(-1, 1))


# =========================================================================== distributions
def _dist(fn, args, where):
    if all(type(x) is float for x in args):
        with np.errstate(all='ignore'):
            try:
                r = float(fn(*args))
            except (ValueError, OverflowError, ZeroDivisionError):
                return NAN
        return r if r - r == 0 else NAN
    arrs = [_real_arr(x, where).real for x in args]
    shape = arrs[0].shape
    for A in arrs[1:]:
        if A.shape != (1, 1):
            if shape == (1, 1):
                shape = A.shape
            elif A.shape != shape:
                raise _err('conformability error', 3200, where)
    with np.errstate(all='ignore'):
        R = np.asarray(fn(*arrs), dtype=float)
    R = np.where(np.isfinite(R), R, NAN)
    return _norm(np.broadcast_to(R, shape).copy())


def _sp():
    import scipy.special as ss
    return ss


def _normalden(*x):
    ss = _sp()
    if len(x) == 1:
        return np.exp(-0.5 * np.square(x[0])) / math.sqrt(2 * math.pi)
    if len(x) == 2:
        z, s = x[0], x[1]
        m = 0.0
    else:
        z, m, s = x
    s = np.where(np.asarray(s) > 0, s, np.nan)
    del ss
    return np.exp(-0.5 * np.square((np.asarray(z) - m) / s)) / (math.sqrt(2 * math.pi) * s)


def _invttail(df, p):
    ss = _sp()
    p = np.asarray(p, dtype=float)
    return np.where((p > 0) & (p < 1), -ss.stdtrit(df, np.clip(p, 1e-300, 1)), np.nan)


def _invFtail(d1, d2, p):
    from scipy import stats
    p = np.asarray(p, dtype=float)
    return np.where((p > 0) & (p < 1), stats.f.isf(p, d1, d2), np.nan)


def _invchi2tail(df, p):
    ss = _sp()
    p = np.asarray(p, dtype=float)
    return np.where((p > 0) & (p < 1), ss.chdtri(df, p), np.nan)


def _invnormal(p):
    ss = _sp()
    p = np.asarray(p, dtype=float)
    return np.where((p > 0) & (p < 1), ss.ndtri(p), np.nan)


def _dfn(name, k, fn):
    def f(ip, a):
        if len(a) not in (k if isinstance(k, tuple) else (k,)):
            raise _err('wrong number of arguments', 3001, name + '()')
        return _dist(fn, a, name + '()')
    return f


_DIST_FUNCS = {
    'normal': (1, lambda z: _sp().ndtr(z)),
    'invnormal': (1, _invnormal),
    'lnnormal': (1, lambda z: _sp().log_ndtr(z)),
    'normalden': ((1, 2, 3), _normalden),
    'lnnormalden': ((1, 2, 3), lambda *x: np.log(_normalden(*x))),
    't': (2, lambda df, x: _sp().stdtr(df, x)),
    'ttail': (2, lambda df, x: _sp().stdtr(df, -np.asarray(x, dtype=float))),
    'invt': (2, lambda df, p: _sp().stdtrit(df, p)),
    'invttail': (2, _invttail),
    'tden': (2, lambda df, x: __import__('scipy.stats', fromlist=['t']).t.pdf(x, df)),
    'chi2': (2, lambda df, x: _sp().chdtr(df, x)),
    'chi2tail': (2, lambda df, x: _sp().chdtrc(df, x)),
    'invchi2': (2, lambda df, p: _sp().chdtri(df, 1 - np.asarray(p, dtype=float))),
    'invchi2tail': (2, _invchi2tail),
    'F': (3, lambda d1, d2, x: _sp().fdtr(d1, d2, x)),
    'Ftail': (3, lambda d1, d2, x: _sp().fdtrc(d1, d2, x)),
    'invF': (3, lambda d1, d2, p: _sp().fdtri(d1, d2, p)),
    'invFtail': (3, _invFtail),
    'lngamma': (1, lambda x: _sp().gammaln(x)),
    'gamma': (1, lambda x: _sp().gamma(x)),
    'digamma': (1, lambda x: _sp().digamma(x)),
    'lnfactorial': (1, lambda x: _sp().gammaln(np.asarray(x, dtype=float) + 1)),
    'factorial': (1, lambda x: _sp().gamma(np.asarray(x, dtype=float) + 1)),
    'comb': (2, lambda n, k: _sp().comb(n, k)),
    'logit': (1, lambda p: np.log(np.asarray(p, dtype=float) / (1 - np.asarray(p, dtype=float)))),
    'invlogit': (1, lambda x: _sp().expit(x)),
}


# =========================================================================== strings
def _str_elementwise(fn, where):
    def f(ip, a):
        v = a[0]
        rest = a[1:]
        for x in rest:
            if type(x) is np.ndarray and x.shape != (1, 1):
                raise _err('conformability error', 3200, where)
        rest = [_scalar(x, where) for x in rest]
        if type(v) is str:
            return fn(v, *rest)
        A = _mat(v)
        if A.dtype != object:
            raise _err('real found where string required', 3256, where)
        out = np.empty(A.shape, dtype=object)
        for idx, s in np.ndenumerate(A):
            out[idx] = fn(s, *rest)
        if out.size and not isinstance(out.flat[0], str):
            out = out.astype(float)
        return _norm(out)
    return f


def _substr(s, b, n=NAN):
    L = len(s)
    if b != b:
        return ''
    b = int(b)
    if b < 0:
        b = L + b + 1
    if b < 1 or b > L:
        return ''
    if n != n:
        n = L
    n = int(n)
    if n < 0:
        return ''
    return s[b - 1:b - 1 + n]


def _subinstr(s, old, new, cnt=NAN):
    if cnt != cnt:
        return s.replace(old, new)
    return s.replace(old, new, int(cnt))


def _strtoreal(s):
    try:
        x = float(s.strip())
    except ValueError:
        return NAN
    return x if x - x == 0 else NAN


_STR_FUNCS = {
    'substr': _substr, 'usubstr': _substr,
    'strtrim': lambda s: s.strip(' '), 'stritrim': lambda s: re.sub(' +', ' ', s),
    'strltrim': lambda s: s.lstrip(' '), 'strrtrim': lambda s: s.rstrip(' '),
    'strupper': lambda s: s.upper(), 'strlower': lambda s: s.lower(),
    'strproper': lambda s: s.title(), 'strreverse': lambda s: s[::-1],
    'subinstr': _subinstr,
    'strpos': lambda s, t: float(s.find(t) + 1), 'strtoreal': _strtoreal,
    'strdup': lambda s, n: s * int(n),
}


# =========================================================================== optimize()
class OptState:
    def __init__(self):
        self.evaluator = None
        self.evtype = 'd0'
        self.p0 = None
        self.scalar_p = False
        self.which = 'max'
        self.technique = 'nr'
        self.args = {}
        self.nargs = 0
        self.trace = 'value'
        self.maxiter = 16000
        self.ptol, self.vtol, self.nrtol = 1e-6, 1e-7, 1e-5
        self.ignorenrtol = False
        self.res = None
        # kept from one optimize() call to the next on the same problem, as in Stata
        self.deriv_scale = None
        self.backup = 0


def _opt(a, where):
    S = a[0] if a else None
    if not isinstance(S, OptState):
        raise _err('optimize() structure expected', 3000, where)
    return S


def f_optimize_init(ip, a):
    return OptState()


def f_optimize_init_evaluator(ip, a):
    S = _opt(a, 'optimize_init_evaluator()')
    if len(a) < 2 or not isinstance(a[1], FuncPtr):
        raise _err('pointer to function expected', 3000, 'optimize_init_evaluator()')
    S.evaluator = a[1].name
    return None


def f_optimize_init_evaluatortype(ip, a):
    S = _opt(a, 'optimize_init_evaluatortype()')
    t = str(_scalar(a[1], 'optimize_init_evaluatortype()')).strip()
    t = t.replace('debug', '')
    if t not in ('d0', 'd1', 'd2', 'gf0', 'gf1', 'gf2', 'v0', 'v1', 'v2'):
        raise _err(f'"{t}" invalid', 3498, 'optimize_init_evaluatortype()')
    S.evtype = t
    return None


def f_optimize_init_params(ip, a):
    S = _opt(a, 'optimize_init_params()')
    if len(a) == 1:
        return _empty() if S.p0 is None else _norm(S.p0.reshape(1, -1).copy())
    p = _real_arr(a[1], 'optimize_init_params()').real
    S.scalar_p = p.shape == (1, 1)
    S.p0 = p.ravel().astype(float).copy()
    return None


def f_optimize_init_which(ip, a):
    S = _opt(a, 'optimize_init_which()')
    w = str(_scalar(a[1], 'optimize_init_which()')).strip()
    if w not in ('max', 'min'):
        raise _err(f'"{w}" invalid', 3498, 'optimize_init_which()')
    S.which = w
    return None


def f_optimize_init_technique(ip, a):
    S = _opt(a, 'optimize_init_technique()')
    t = str(_scalar(a[1], 'optimize_init_technique()')).strip().split()[0].lower()
    if t not in ('nr', 'bfgs', 'dfp', 'bhhh'):
        raise _Unsupported(f'optimize technique "{t}"')
    S.technique = t
    return None


def f_optimize_init_argument(ip, a):
    S = _opt(a, 'optimize_init_argument()')
    k = _int(a[1], 'optimize_init_argument()')
    if not 1 <= k <= 9:
        raise _err('invalid argument number', 3300, 'optimize_init_argument()')
    S.args[k] = a[2]
    S.nargs = max(S.nargs, k)
    return None


def f_optimize_init_narguments(ip, a):
    S = _opt(a, 'optimize_init_narguments()')
    S.nargs = _int(a[1], 'optimize_init_narguments()')
    return None


def f_optimize_init_tracelevel(ip, a):
    S = _opt(a, 'optimize_init_tracelevel()')
    S.trace = str(_scalar(a[1], 'optimize_init_tracelevel()')).strip()
    return None


def _opt_setter(attr, conv):
    def f(ip, a):
        S = _opt(a, f'optimize_init_{attr}()')
        if len(a) == 1:
            return float(getattr(S, attr))
        setattr(S, attr, conv(a[1]))
        return None
    return f


def f_optimize_init_conv_ignorenrtol(ip, a):
    S = _opt(a, 'optimize_init_conv_ignorenrtol()')
    S.ignorenrtol = str(_scalar(a[1])).strip() == 'on'
    return None


class _OptFail(Exception):
    pass


def _opt_eval(ip, S, F, p, todo):
    """Run the evaluator at p. Returns (f, g or None, H or None) for the function as written."""
    nparam = len(F.params)
    args = []
    for k in range(1, S.nargs + 1):
        if k not in S.args:
            raise _err(f'argument {k} not set', 3498, 'optimize()')
        args.append(S.args[k])
    pv = float(p[0]) if S.scalar_p else p.reshape(1, -1).copy()
    vals = [float(todo), pv] + args + [NAN, _empty(), _empty()]
    if len(vals) != nparam:
        raise _err(f'evaluator {F.name}() expects {nparam} arguments but optimize() passes {len(vals)}',
                   3001, 'optimize()')
    r, L, _ = _run_user(ip, F.name, vals)
    v = L.get(F.params[-3], NAN)
    if type(v) is np.ndarray:
        v = float(np.sum(v.real)) if v.size else NAN
    elif type(v) is complex:
        v = v.real
    elif type(v) is not float:
        v = NAN
    g = H = None
    if todo >= 1 and S.evtype not in ('d0', 'gf0', 'v0'):
        g0 = L.get(F.params[-2])
        if g0 is not None and _shape(g0)[0] * _shape(g0)[1] > 0:
            G = _real_arr(g0, 'optimize()').real
            if S.evtype in ('gf1', 'gf2') and G.shape[0] > 1:
                G = G.sum(axis=0, keepdims=True)
            g = G.ravel().astype(float)
    if todo >= 2 and S.evtype in ('d2', 'gf2', 'v2'):
        H0 = L.get(F.params[-1])
        if H0 is not None and _shape(H0)[0] * _shape(H0)[1] > 0:
            H = _real_arr(H0, 'optimize()').real.astype(float)
    return v, g, H


def _floatround(x):
    return float(np.float32(x))


class _Deriv:
    """Numerical derivatives the way Stata's deriv() computes them for optimize() with d0
    evaluators: for each parameter a step h = (|p|+1e-3)*1e-3 times a scale that is searched
    (and remembered from one call to the next) so that the function changes by a relative
    1e-8..1e-7 (1e-4..1e-3, "weak goals", at iteration 0); the perturbation is rounded to float
    precision; central differences for the gradient and second differences for the Hessian."""

    def __init__(self, Fv, k):
        self.F = Fv
        self.scale = [1.0] * k
        self.weak = True

    def f_at(self, p, i, delta):
        q = p.copy()
        q[i] = p[i] + _floatround(delta)
        return self.F(q)

    def _goals(self, value, weak):
        g0, g1 = (1e-4, 1e-3) if weak else (1e-8, 1e-7)
        return g0, g1

    def search(self, p, i, value, h, scale):
        """Returns (scale, fph, fmh)."""
        g0, g1 = self._goals(value, self.weak)
        ming = min(g0 * 1e-2, 1e-10)
        G0 = (abs(value) + g0) * g0
        G1 = (abs(value) + g1) * g1
        MG = (G0 + G1) / 2
        MING = (abs(value) + ming) * ming
        fmh = self.f_at(p, i, -h * scale)
        if fmh != fmh:
            return self.missing(p, i, value, h, scale)
        scale0, fm0 = scale, fmh
        dv = abs(value - fmh)
        scale1 = dv1 = 0.0
        scale2 = dv2 = 0.0
        it = 1
        while it <= 20 and (dv < G0 or dv > G1):
            if dv < MING:
                new = 2 * scale
            elif it == 1:
                new = _ipol_lin(MG, scale, dv, scale1, dv1)
            else:
                new = _ipol_quad(MG, scale, dv, scale1, dv1, scale2, dv2)
            if new != new or new <= 0 or (dv > G1 and new > scale) or (dv < G0 and new < scale):
                new = 2 * scale if dv < G0 else scale / 2
            scale2, dv2 = scale1, dv1
            scale1, dv1 = scale, dv
            scale = new
            fmh = self.f_at(p, i, -h * scale)
            if fmh != fmh:
                return self.missing(p, i, value, h, scale)
            dv = abs(value - fmh)
            it += 1
        met = not (dv < G0 or dv > G1)
        if not met:
            scale, fmh = scale0, fm0
        fph = self.f_at(p, i, h * scale)
        if fph != fph:
            return self.missing(p, i, value, h, scale)
        if not met:
            return self.search2(p, i, value, h, scale, fph, fmh)
        return scale, fph, fmh

    def missing(self, p, i, value, h, scale):
        fp = fm = NAN
        for _ in range(50):
            scale /= 2
            fm = self.f_at(p, i, -h * scale)
            if fm == fm:
                fp = self.f_at(p, i, h * scale)
            if fm == fm and fp == fp:
                break
        if fm != fm or fp != fp:
            raise _err('could not calculate numerical derivatives -- discontinuous region with '
                       'missing values encountered', 430, 'optimize()')
        return self.search2(p, i, value, h, scale, fp, fm)

    def search2(self, p, i, value, h, scale, fph, fmh):
        """Two-sided step search (when the one-sided one failed)."""
        g0, g1 = 1e-8, 1e-7
        ming = min(g0 * 1e-4, 1e-12)
        G0 = (abs(value) + g0) * g0
        G1 = (abs(value) + g1) * g1
        MG = (G0 + G1) / 2
        MING = (abs(value) + ming) * ming
        dv = (abs(value - fph) + abs(value - fmh)) / 2
        bestdv, bestscale = dv, scale
        scale1 = dv1 = scale2 = dv2 = 0.0
        it = 1
        while it <= 40 and (dv < G0 or dv > G1):
            if dv < MING:
                new = 2 * scale
            elif it == 1:
                new = _ipol_lin(MG, scale, dv, scale1, dv1)
            else:
                new = _ipol_quad(MG, scale, dv, scale1, dv1, scale2, dv2)
            if new != new or new <= 0 or (dv > G1 and new > scale) or (dv < G0 and new < scale):
                new = 2 * scale if dv < G0 else scale / 2
            scale2, dv2 = scale1, dv1
            scale1, dv1 = scale, dv
            scale = new
            fmh = self.f_at(p, i, -h * scale)
            if fmh == fmh:
                fph = self.f_at(p, i, h * scale)
            if fmh != fmh or fph != fph:
                if bestdv >= MING:
                    scale = bestscale
                    return scale, self.f_at(p, i, h * scale), self.f_at(p, i, -h * scale)
                raise _err('could not calculate numerical derivatives -- discontinuous region with '
                           'missing values encountered', 430, 'optimize()')
            dv = (abs(value - fph) + abs(value - fmh)) / 2
            if dv > 1.1 * bestdv or (dv >= 0.9 * bestdv and scale < bestscale):
                bestdv, bestscale = dv, scale
            it += 1
        if dv < G0 or dv > G1:
            if bestdv >= MING:
                scale = bestscale
                fmh = self.f_at(p, i, -h * scale)
                fph = self.f_at(p, i, h * scale)
            else:
                raise _err('could not calculate numerical derivatives -- flat or discontinuous '
                           'region encountered', 430, 'optimize()')
        return scale, fph, fmh

    def step(self, p, i, value):
        h = (abs(p[i]) + 1e-3) * 1e-3
        scale = self.scale[i] or 1.0
        scale, fph, fmh = self.search(p, i, value, h, scale)
        self.scale[i] = scale
        return _floatround(h * scale), fph, fmh

    def gradient(self, p, value):
        k = len(p)
        g = np.zeros(k)
        for i in range(k):
            hi, fp, fm = self.step(p, i, value)
            g[i] = (fp - fm) / (2 * hi) if hi else 0.0
        return g

    def hessian(self, p, value):
        k = len(p)
        g = np.zeros(k)
        H = np.zeros((k, k))
        hs, fps, fms = [0.0] * k, [0.0] * k, [0.0] * k
        for i in range(k):
            hi, fp, fm = self.step(p, i, value)
            g[i] = (fp - fm) / (2 * hi)
            hs[i], fps[i], fms[i] = hi, fp, fm
            H[i, i] = (fp - 2 * value + fm) / (hi * hi)
            for j in range(i):
                q = p.copy()
                q[i] = p[i] + _floatround(hi)
                q[j] = p[j] + _floatround(hs[j])
                fpp = self.F(q)
                q[i] = p[i] + _floatround(-hi)
                q[j] = p[j] + _floatround(-hs[j])
                fmm = self.F(q)
                H[i, j] = H[j, i] = (fpp + fmm + 2 * value - fp - fm - fps[j] - fms[j]) / (2 * hi * hs[j])
        return g, H


def _ipol_lin(x, y0, x0, y1, x1):
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 != x0 else NAN


def _ipol_quad(x, y0, x0, y1, x1, y2, x2):
    try:
        return (y0 * (x - x1) * (x - x2) / ((x0 - x1) * (x0 - x2))
                + y1 * (x - x0) * (x - x2) / ((x1 - x0) * (x1 - x2))
                + y2 * (x - x0) * (x - x1) / ((x2 - x0) * (x2 - x1)))
    except ZeroDivisionError:
        return NAN


def _d1_hessian(Gv, p):
    """Hessian of a d1 evaluator: central differences of its gradient, h = (|p|+1e-4)*1e-4."""
    k = len(p)
    H = np.zeros((k, k))
    for i in range(k):
        h = (abs(p[i]) + 1e-4) * 1e-4
        q = p.copy()
        q[i] = p[i] + h
        gp = Gv(q)
        q[i] = p[i] - h
        gm = Gv(q)
        H[i, :] = (gp - gm) / (2 * h)
    return (H + H.T) / 2


def _check_concave(H, invH):
    """As optimize() decides it: the generalised inverse of -H dropped no column (or only columns
    whose Hessian diagonal is exactly 0)."""
    dV = np.diag(invH) == 0
    if not dV.any():
        return True
    dH = np.diag(H) == 0
    if not dH.any():
        return False
    return not bool((dV & ~dH).any())


def _run_optimize(ip, S):
    """optimize() with the Newton-Raphson or BFGS/DFP technique, following the step logic of
    Stata's optimize(): Newton step g*invsym(-H); if it improves the function, keep stepping
    forward by 1/8, 1/4, 1/2, ... of it while that helps; otherwise halve it (up to 60 times);
    a Hessian that is not negative definite is made so by inflating its diagonal; BFGS starts
    from the identity matrix. Convergence: (mreldif(p) <= ptol or reldif(f) <= vtol) and
    g*invsym(-H)*g' < nrtol. Derivatives of d0/d1 evaluators are numerical."""
    if S.evaluator is None:
        raise _err('evaluator not set', 3498, 'optimize()')
    F = _funcs(ip).get(S.evaluator)
    if F is None:
        raise _err(f'{S.evaluator}() not found', 3499, 'optimize()')
    if S.p0 is None:
        raise _err('initial values not set', 3498, 'optimize()')
    sign = 1.0 if S.which == 'max' else -1.0
    show = S.trace not in ('none', 'off')
    quasi = S.technique in ('bfgs', 'dfp')
    has_g = S.evtype not in ('d0', 'gf0', 'v0')
    has_H = S.evtype in ('d2', 'gf2', 'v2')

    def Fv(q):          # the objective being maximised
        v = _opt_eval(ip, S, F, q, 0)[0]
        return sign * v if v == v else NAN

    def Gv(q):
        _, g_, _ = _opt_eval(ip, S, F, q, 1)
        if g_ is None:
            raise _err('evaluator did not set the gradient', 3498, 'optimize()')
        return sign * g_

    D = _Deriv(Fv, len(S.p0))
    if S.deriv_scale is not None and len(S.deriv_scale) == len(S.p0):
        D.scale = list(S.deriv_scale)

    def full(q, need_H):
        v, g_, H_ = _opt_eval(ip, S, F, q, 2 if need_H else 1)
        if v != v:
            return NAN, None, None
        f0 = sign * v
        HH = None
        if has_g:
            if g_ is None:
                raise _err('evaluator did not set the gradient', 3498, 'optimize()')
            gg = sign * g_
            if need_H:
                HH = sign * H_ if (has_H and H_ is not None) else _d1_hessian(Gv, q)
        elif need_H:
            gg, HH = D.hessian(q, f0)
        else:
            gg = D.gradient(q, f0)
        return f0, gg, HH

    st = {'reset': 0}

    def bfgs_update(p_new, g_new):
        V = st['V']
        db = p_new - st['oldp']
        dg = g_new - st['oldg']
        dbdgp = float(db @ dg)
        dgHdgp = float(dg @ V @ dg)
        if abs(dbdgp * dgHdgp) > 1e-8 * float(dg @ dg) * float(db @ db):
            d = db / dbdgp - (V @ dg) / dgHdgp
            V = V - np.outer(db, db) / dbdgp + dgHdgp * np.outer(d, d) - np.outer(V @ dg, dg @ V.T) / dgHdgp
            V = (V + V.T) / 2
            if not np.all(np.isfinite(V)):
                raise _err('Hessian is unstable', 3360, 'optimize()')
            st['V'] = V
        else:
            if st['reset'] < 10:
                if show:
                    name = 'BFGS' if S.technique == 'bfgs' else 'DFP'
                    _emit(ip, f'{name} stepping has contracted, resetting {name} Hessian\n')
                st['V'] = np.eye(len(p_new))
                st['reset'] += 1
            else:
                raise _err('flat or discontinuous region encountered', 3360, 'optimize()')
        st['oldp'], st['oldg'] = p_new.copy(), g_new.copy()

    p = S.p0.astype(float).copy()
    f, g, H = full(p, not quasi)
    if f != f:
        raise _err('initial values not feasible', 1400, 'optimize()')
    D.weak = False          # weak goals for numerical derivatives only at iteration 0
    if quasi:
        st['V'], st['oldp'], st['oldg'] = np.eye(len(p)), p.copy(), g.copy()
    log = [f]
    backup = S.backup
    converged = False
    hessian = None

    def print_line(it, val, concave, backup_):
        if not show:
            return
        msg = '  (not concave)' if not concave else ('  (backed up)' if backup_ >= 6 else '  ')
        lab = f'Iteration {it}:'
        _emit(ip, f'{lab:<13} f(p) = {fmt_num(sign * val, "%10.0g")}{msg}\n')

    def inv_of(Hc):
        return st['V'] if quasi else _invsym_np(-Hc)

    it = 1
    while it <= S.maxiter:
        p0, v0 = p.copy(), f
        Hc = st['V'] if quasi else H
        invH = inv_of(H)
        concave = _check_concave(Hc, invH)
        print_line(it - 1, v0, concave, backup)
        if concave:
            delta = g @ invH
            start = 1 / 8
        else:
            # m-marquardt: inflate the diagonal of H until it is concave, then scale the step
            Hm = H.copy()
            adj = 1.1
            tr0 = float(np.trace(invH))
            while True:
                Hm = Hm - adj * np.diag(np.abs(np.diag(Hm)))
                invH = _invsym_np(-Hm)
                if _check_concave(Hm, invH):
                    break
                adj *= 2
                if adj > 1e30:
                    break
            adj = tr0 / float(np.trace(invH)) if np.trace(invH) != 0 else 0
            if adj > 0:
                invH = adj * invH
            delta = g @ invH
            if len(log) <= 2:
                eps = 1e-2
            else:
                eps = min(1e-2, max(1e-8, 0.1 * (log[-1] - log[-2]) / abs(log[-2]) if log[-2] else 1e-8))
            gd = float(g @ delta)
            c = eps * abs(v0) / gd if gd else 2.0
            if c != c:
                c = 2.0
            delta = c * delta
            start = 1.0
        # step: full step, then forward (start, x2, ...) while it helps, or halve back
        p = p0 + delta
        fv = Fv(p)
        if fv != fv or fv < v0:
            iback = 1
            while iback <= 60 and (fv != fv or fv < v0):
                p = (p + p0) / 2
                fv = Fv(p)
                iback += 1
            if iback > 60:
                p = p0.copy()
            backup = iback - 1
        else:
            d = start * delta
            while True:
                v1, p1 = fv, p
                p = p1 + d
                fv = Fv(p)
                d = 2 * d
                if not (fv == fv and fv > v1):
                    break
            fv, p = v1, p1
            backup = 0
        f, g, Hn = full(p, not quasi)
        if f != f:
            raise _err('discontinuous region encountered', 430, 'optimize()')
        if quasi:
            bfgs_update(p, g)
        else:
            H = Hn
        # convergence
        pdif = float(np.max(np.abs(p - p0) / (np.abs(p0) + 1)))
        vdif = abs(f - v0) / (abs(v0) + 1)
        conv = pdif <= S.ptol or vdif <= S.vtol
        if conv and not S.ignorenrtol:
            Hc = st['V'] if quasi else H
            invH = inv_of(H)
            if _check_concave(Hc, invH):
                conv = abs(float(g @ invH @ g)) < S.nrtol
            else:
                conv = False
            if conv and quasi:
                _, _, Ht = full(p, True)
                iHt = _invsym_np(-Ht)
                conv = _check_concave(Ht, iHt) and abs(float(g @ iHt @ g)) < S.nrtol
                if conv:
                    hessian = Ht
        log.append(f)
        it += 1
        if conv:
            converged = True
            break
    # final line
    Hc = st['V'] if quasi else H
    print_line(it - 1, f, _check_concave(Hc, inv_of(H)), backup)
    if not converged and show:
        _emit(ip, 'convergence not achieved\n')
    if quasi:
        if hessian is None:
            hessian = full(p, True)[2]
        H = hessian
    V = _invsym_np(-H)
    S.backup = backup
    S.deriv_scale = list(D.scale)
    S.res = {'p': p.copy(), 'value': sign * f, 'g': sign * g, 'H': sign * H, 'V': (V + V.T) / 2,
             'iterations': float(it), 'converged': 1.0 if converged else 0.0}
    return S.res


def _invsym_np(A):
    """Stata's invsym(): generalised inverse of a symmetric matrix. Columns are swept in
    decreasing order of their diagonal element; one whose pivot is not positive (or negligible)
    is dropped, its row and column of the result set to 0."""
    A = np.asarray(A, dtype=float)
    A = (A + A.T) / 2
    n = A.shape[0]
    if n == 0:
        return A.copy()
    dmax = float(np.max(np.abs(np.diag(A)))) if n else 0.0
    keep = []
    for k in sorted(range(n), key=lambda q: -A[q, q]):
        akk = A[k, k]
        if keep:
            Sk = A[np.ix_(keep, keep)]
            b = A[keep, k]
            try:
                piv = akk - float(b @ np.linalg.solve(Sk, b))
            except np.linalg.LinAlgError:
                piv = 0.0
        else:
            piv = akk
        if piv > 1e-13 * max(abs(akk), 1e-300) and piv > 1e-13 * dmax * 1e-3 and np.isfinite(piv):
            keep.append(k)
    R = np.zeros((n, n))
    if keep:
        ks = sorted(keep)
        sub = np.linalg.inv(A[np.ix_(ks, ks)])
        R[np.ix_(ks, ks)] = (sub + sub.T) / 2
    return R


def _pout(S, p):
    return float(p[0]) if S.scalar_p else _norm(p.reshape(1, -1).copy())


def f_optimize(ip, a):
    S = _opt(a, 'optimize()')
    r = _run_optimize(ip, S)
    return _pout(S, r['p'])


def f__optimize(ip, a):
    S = _opt(a, '_optimize()')
    try:
        _run_optimize(ip, S)
    except MataError as e:
        return float(e.rc)
    return 0.0


def _res(key, fmt=None):
    def f(ip, a):
        S = _opt(a, f'optimize_result_{key}()')
        if S.res is None:
            raise _err('optimize() not run', 3498, f'optimize_result_{key}()')
        v = S.res[key]
        if key == 'p':
            return _pout(S, v)
        if key == 'g':
            return _norm(np.asarray(v).reshape(1, -1).copy())
        if type(v) is np.ndarray:
            return _norm(v.copy())
        return v
    return f


BUILTINS.update({
    'st_nobs': f_st_nobs, 'st_nvar': f_st_nvar, 'st_data': f_st_data, 'st_sdata': f_st_sdata,
    'st_store': f_st_store, 'st_sstore': f_st_sstore, 'st_addobs': f_st_addobs, 'st_addvar': f_st_addvar,
    'st_varindex': f_st_varindex, 'st_matrixcolstripe': f_st_matrixcolstripe,
    'st_matrixrowstripe': f_st_matrixrowstripe, 'st_strscalar': f_st_strscalar,
    'cross': f_cross2, 'quadcross': f_quadcross, 'vech': f_vech, 'invvech': f_invvech, 'svdsv': f_svdsv,
    'select': f_select, 'selectindex': f_selectindex, 'colmissing': f_colmissing,
    'rowmissing': f_rowmissing, 'nonmissing': f_nonmissing, 'editmissing': f_editmissing,
    'uniqrows': f_uniqrows, 'rank': f_rank, 'runningsum': f_runningsum, 'rangen': f_rangen,
    'optimize_init': f_optimize_init, 'optimize_init_evaluator': f_optimize_init_evaluator,
    'optimize_init_evaluatortype': f_optimize_init_evaluatortype,
    'optimize_init_params': f_optimize_init_params, 'optimize_init_which': f_optimize_init_which,
    'optimize_init_technique': f_optimize_init_technique, 'optimize_init_argument': f_optimize_init_argument,
    'optimize_init_narguments': f_optimize_init_narguments,
    'optimize_init_tracelevel': f_optimize_init_tracelevel,
    'optimize_init_conv_maxiter': _opt_setter('maxiter', lambda v: _int(v)),
    'optimize_init_conv_ptol': _opt_setter('ptol', lambda v: _real_scalar(v)),
    'optimize_init_conv_vtol': _opt_setter('vtol', lambda v: _real_scalar(v)),
    'optimize_init_conv_nrtol': _opt_setter('nrtol', lambda v: _real_scalar(v)),
    'optimize_init_conv_ignorenrtol': f_optimize_init_conv_ignorenrtol,
    'optimize': f_optimize, '_optimize': f__optimize,
    'optimize_result_params': _res('p'), 'optimize_result_value': _res('value'),
    'optimize_result_gradient': _res('g'), 'optimize_result_Hessian': _res('H'),
    'optimize_result_V': _res('V'), 'optimize_result_V_oim': _res('V'),
    'optimize_result_iterations': _res('iterations'), 'optimize_result_converged': _res('converged'),
})
for _nm, (_k, _fn) in _DIST_FUNCS.items():
    BUILTINS[_nm] = _dfn(_nm, _k, _fn)
for _nm, _fn in _STR_FUNCS.items():
    BUILTINS[_nm] = _str_elementwise(_fn, _nm + '()')
OUTARG['st_view'] = (f_st_view, (0,))
OUTARG['svd'] = (f_svd, (1, 2, 3))


# =========================================================================== compiler
# Each Mata statement is translated into the source of a small Python function (variables live in
# the dict V) and compiled with exec: loops become Python loops, break/continue map directly, and
# the operators call the helpers above, which keep a fast path for real scalars.

def _add(a, b):
    if type(a) is float and type(b) is float:
        r = a + b
        return r if r - r == 0 else NAN
    return _plus_minus('+', a, b)


def _sub(a, b):
    if type(a) is float and type(b) is float:
        r = a - b
        return r if r - r == 0 else NAN
    return _plus_minus('-', a, b)


def _cmpf(op, a, b):
    if type(a) is float and type(b) is float and a == a and b == b:
        if op == '==':
            return 1.0 if a == b else 0.0
        if op == '<':
            return 1.0 if a < b else 0.0
        if op == '>':
            return 1.0 if a > b else 0.0
        if op == '<=':
            return 1.0 if a <= b else 0.0
        if op == '>=':
            return 1.0 if a >= b else 0.0
        return 1.0 if a != b else 0.0
    return _compare(op, a, b)


def _tr(v):
    if type(v) is float:
        return v != 0
    return _truth(v)


def _sub1(b, k):
    if type(b) is np.ndarray and type(k) is float and k == k and b.dtype.kind == 'f':
        r, c = b.shape
        kk = int(k) - 1
        if r == 1 and 0 <= kk < c:
            return float(b[0, kk])
        if c == 1 and 0 <= kk < r:
            return float(b[kk, 0])
    return _subscript(b, (k,))


def _sub2(b, i, j):
    if type(b) is np.ndarray and type(i) is float and type(j) is float and i == i and j == j and \
            b.dtype.kind == 'f':
        r, c = b.shape
        ii, jj = int(i) - 1, int(j) - 1
        if 0 <= ii < r and 0 <= jj < c:
            return float(b[ii, jj])
    return _subscript(b, (i, j))


def _own(V, v):
    """Value about to be stored in a variable: arrays are never shared between variables (so that
    elements can be set in place); void is an error."""
    if type(v) is np.ndarray:
        for w in V.values():
            if w is v:
                return v.copy()
        return v
    if v is None:
        raise _err('expression has no value (void)', 3000)
    return v


def _asgn(V, nm, v):
    v = _own(V, v)
    V[nm] = v
    return v


def _base(V, nm):
    try:
        return V[nm]
    except KeyError:
        raise _err(f'{nm} not found', 3499) from None


def _set1(V, nm, k, v):
    base = V.get(nm, _ABSENT)
    if type(v) is float and type(base) is np.ndarray and base.dtype.kind == 'f' and type(k) is float and k == k:
        r, c = base.shape
        kk = int(k) - 1
        if r == 1 and 0 <= kk < c:
            base[0, kk] = v
            if _VIEWS:
                _view_set(base, 0, kk, v)
            return v
        if c == 1 and 0 <= kk < r:
            base[kk, 0] = v
            if _VIEWS:
                _view_set(base, kk, 0, v)
            return v
        raise _err('subscript invalid', 3301)
    if v is None:
        raise _err('expression has no value (void)', 3000)
    if base is _ABSENT:
        raise _err(f'{nm} not found', 3499)
    new = _norm(_set_sub(base, (k,), v))
    if _VIEWS:
        _view_rebind(base, new)
    V[nm] = new
    return v


def _set2(V, nm, i, j, v):
    base = V.get(nm, _ABSENT)
    if type(v) is float and type(base) is np.ndarray and base.dtype.kind == 'f' and \
            type(i) is float and type(j) is float and i == i and j == j:
        r, c = base.shape
        ii, jj = int(i) - 1, int(j) - 1
        if 0 <= ii < r and 0 <= jj < c:
            base[ii, jj] = v
            if _VIEWS:
                _view_set(base, ii, jj, v)
            return v
        raise _err('subscript invalid', 3301)
    if v is None:
        raise _err('expression has no value (void)', 3000)
    if base is _ABSENT:
        raise _err(f'{nm} not found', 3499)
    new = _norm(_set_sub(base, (i, j), v))
    if _VIEWS:
        _view_rebind(base, new)
    V[nm] = new
    return v


def _setr(V, nm, spec, v):
    if v is None:
        raise _err('expression has no value (void)', 3000)
    V[nm] = _norm(_set_rsub(_base(V, nm), spec, v))
    return v


def _incv(old, d):
    if type(old) is float:
        r = old + d
        return r if r - r == 0 else NAN
    if type(old) is np.ndarray:
        return _colon_arith('+', old, d, None)
    return _plus_minus('+', old, d)


def _show(ip, v):
    if v is not None:
        _emit(ip, format_value(v))


def _outcall(ip, V, fn, args, outs):
    setters = {k: (lambda v, nm=nm: V.__setitem__(nm, v)) for k, nm in outs.items()}
    for k, nm in outs.items():
        args[k] = V.get(nm)
    return fn(ip, args, setters)


def _kron(a, b):
    return _norm(np.kron(_farr(a), _farr(b)))


def _bad_loop_jump(kind):
    raise _cerr(f'{kind} not within loop', 3000)


_CG_NS = {
    'NAN': NAN, '_add': _add, '_sub': _sub, '_times': _times, '_divide': _divide, '_pow': _pow,
    '_colon_arith': _colon_arith, '_cmpf': _cmpf, '_colon_compare': _colon_compare,
    '_colon_logic': _colon_logic, '_join': _join, '_range': _range, '_kron': _kron, '_neg': _neg,
    '_not': _not, '_trans': _trans, '_tr': _tr, '_truth': _truth, '_sub1': _sub1, '_sub2': _sub2,
    '_rsubscript': _rsubscript, '_own': _own, '_asgn': _asgn, '_set1': _set1, '_set2': _set2,
    '_setr': _setr, '_incv': _incv, '_show': _show, '_outcall': _outcall, '_base': _base,
    '_bad_loop_jump': _bad_loop_jump, 'type': type, 'float': float,
}
_BINOP_FN = {'+': '_add', '-': '_sub', '*': '_times', '/': '_divide', '^': '_pow'}


class Compiler:
    def __init__(self, ip, func_mode=False):
        self.ip = ip
        self.V = state(ip)
        self.consts = {}
        self.ntmp = 0
        self.func_mode = func_mode      # compiling the body of a user function

    def const(self, v):
        if type(v) is float:
            return 'NAN' if v != v else repr(v)
        nm = f'_k{len(self.consts)}'
        self.consts[nm] = v
        return nm

    def tmp(self):
        self.ntmp += 1
        return f'_t{self.ntmp}'

    # ----------------------------------------------------------- expressions -> Python source
    def ex(self, n):
        k = n[0]
        if k == 'const':
            return self.const(n[1])
        if k == 'name':
            return f'V[{n[1]!r}]'
        if k == 'bin':
            op, a, b = n[1], self.ex(n[2]), self.ex(n[3])
            if op in _BINOP_FN:
                return f'{_BINOP_FN[op]}({a}, {b})'
            if op in (':+', ':-', ':*', ':/', ':^'):
                return f'_colon_arith({op[1]!r}, {a}, {b}, None)'
            if op in ('==', '!=', '<', '>', '<=', '>='):
                return f'_cmpf({op!r}, {a}, {b})'
            if op in (':==', ':!=', ':<', ':>', ':<=', ':>='):
                return f'_colon_compare({op[1:]!r}, {a}, {b})'
            if op in ('&', '&&'):
                return f'(1.0 if (_tr({a}) and _tr({b})) else 0.0)'
            if op in ('|', '||'):
                return f'(1.0 if (_tr({a}) or _tr({b})) else 0.0)'
            if op in (':&', ':|'):
                return f'_colon_logic({op!r}, {a}, {b})'
            if op in (',', '\\'):
                return f'_join({op!r}, {a}, {b})'
            if op in ('..', '::'):
                return f'_range({op!r}, {a}, {b})'
            if op == '#':
                return f'_kron({a}, {b})'
            raise _cerr('invalid expression', 3000)
        if k == 'neg':
            return f'_neg({self.ex(n[1])})'
        if k == 'not':
            return f'_not({self.ex(n[1])})'
        if k == 'trans':
            return f'_trans({self.ex(n[1])})'
        if k == 'tern':
            return f'({self.ex(n[2])} if _tr({self.ex(n[1])}) else {self.ex(n[3])})'
        if k == 'index':
            b = self.ex(n[1])
            if len(n[2]) == 2:
                return f'_sub2({b}, {self.ex(n[2][0])}, {self.ex(n[2][1])})'
            return f'_sub1({b}, {self.ex(n[2][0])})'
        if k == 'rindex':
            return f'_rsubscript({self.ex(n[1])}, {self.ex(n[2])})'
        if k == 'call':
            return self.call(n[1], n[2])
        if k == 'fptr':
            return self.const(FuncPtr(n[1]))
        if k == 'assign':
            return self.assign_expr(n[1], self.ex(n[2]))
        if k in ('preinc', 'predec', 'postinc', 'postdec'):
            return self.incdec_expr(k, n[1])
        raise _cerr('invalid expression', 3000)

    def _lv_target(self, lv):
        if lv[0] == 'name':
            return lv[1]
        if lv[0] in ('index', 'rindex') and lv[1][0] == 'name':
            return lv[1][1]
        raise _cerr('invalid lval', 3000)

    def assign_expr(self, lv, val):
        nm = self._lv_target(lv)
        if lv[0] == 'name':
            return f'_asgn(V, {nm!r}, {val})'
        if lv[0] == 'index':
            if len(lv[2]) == 2:
                return f'_set2(V, {nm!r}, {self.ex(lv[2][0])}, {self.ex(lv[2][1])}, {val})'
            return f'_set1(V, {nm!r}, {self.ex(lv[2][0])}, {val})'
        return f'_setr(V, {nm!r}, {self.ex(lv[2])}, {val})'

    def incdec_expr(self, kind, lv):
        d = '1.0' if kind in ('preinc', 'postinc') else '-1.0'
        cur = self.ex(lv)
        new = self.assign_expr(lv, f'_incv({cur}, {d})')
        if kind.startswith('pre'):
            return new
        # post: value before the change
        return f'(lambda _o: ({new}, _o)[1])({cur})'

    def call(self, name, args):
        if name in OUTARG:
            fn, pos = OUTARG[name]
            if len(args) < max(pos) + 1:
                raise _err(f'{name}() expects {max(pos) + 1} arguments', 3001)
            outs = {}
            vals = []
            for k, x in enumerate(args):
                if k in pos:
                    if x[0] != 'name':
                        raise _cerr('invalid lval', 3000)
                    outs[k] = x[1]
                    vals.append('None')
                else:
                    vals.append(self.ex(x))
            fnm = self.const(fn)
            return f'_outcall(ip, V, {fnm}, [{", ".join(vals)}], {outs!r})'
        if name == 'args':
            return "V.get('\\x00nargs', 0.0)"
        fn = BUILTINS.get(name)
        if fn is None:
            if self.func_mode or name in _funcs(self.ip):
                # user function: arguments that are plain variables are passed by reference
                names = tuple(x[1] if x[0] == 'name' else None for x in args)
                return f'_ucall(ip, V, {name!r}, [{", ".join(self.ex(x) for x in args)}], {names!r})'
            raise _cerr(f'{name}() not found', 3499)
        fnm = self.const(fn)
        return f'{fnm}(ip, [{", ".join(self.ex(x) for x in args)}])'

    # ----------------------------------------------------------- statements -> Python source lines
    def st(self, n, ind, out, loops):
        p = '    ' * ind
        k = n[0]
        if k == 'expr':
            e = n[1]
            if e[0] == 'assign' and e[1][0] == 'name':
                t = self.tmp()
                out.append(f'{p}{t} = {self.ex(e[2])}')
                out.append(f'{p}if type({t}) is not float: {t} = _own(V, {t})')
                out.append(f'{p}V[{e[1][1]!r}] = {t}')
            elif e[0] in ('assign', 'preinc', 'predec', 'postinc', 'postdec'):
                if e[0] in ('postinc', 'postdec'):
                    e = ('preinc' if e[0] == 'postinc' else 'predec', e[1])
                out.append(f'{p}{self.ex(e)}')
            else:
                out.append(f'{p}_show(ip, {self.ex(e)})')
            return
        if k == 'block':
            if not n[1]:
                out.append(f'{p}pass')
            for s in n[1]:
                self.st(s, ind, out, loops)
            return
        if k == 'for':
            init, cond, step, body = n[1], n[2], n[3], n[4]
            if init:
                self.st(('expr', init), ind, out, loops)
            flag = self.tmp()
            out.append(f'{p}{flag} = False')
            out.append(f'{p}while True:')
            q = p + '    '
            if step:
                out.append(f'{q}if {flag}:')
                self.st(('expr', step), ind + 2, out, loops)
                out.append(f'{q}else:')
                out.append(f'{q}    {flag} = True')
            if cond:
                c = self.tmp()
                out.append(f'{q}{c} = {self.ex(cond)}')
                out.append(f'{q}if not ({c} != 0 if type({c}) is float else _tr({c})): break')
            self.st(body, ind + 1, out, loops + 1)
            return
        if k == 'while':
            out.append(f'{p}while _tr({self.ex(n[1])}):')
            self.st(n[2], ind + 1, out, loops + 1)
            return
        if k == 'dowhile':
            flag = self.tmp()
            out.append(f'{p}{flag} = False')
            out.append(f'{p}while True:')
            out.append(f'{p}    if {flag} and not _tr({self.ex(n[2])}): break')
            out.append(f'{p}    {flag} = True')
            self.st(n[1], ind + 1, out, loops + 1)
            return
        if k == 'if':
            c = self.tmp()
            out.append(f'{p}{c} = {self.ex(n[1])}')
            out.append(f'{p}if ({c} != 0 if type({c}) is float else _tr({c})):')
            self.st(n[2], ind + 1, out, loops)
            if n[3]:
                out.append(f'{p}else:')
                self.st(n[3], ind + 1, out, loops)
            return
        if k in ('break', 'continue'):
            if loops:
                out.append(f'{p}{k}')
            else:
                out.append(f'{p}_bad_loop_jump({k!r})')
            return
        if k == 'matacmd':
            out.append(f'{p}mata_command(ip, {self.const(n[1])})')
            return
        if k == 'return':
            out.append(f'{p}return {self.ex(n[1])}' if n[1] is not None else f'{p}return None')
            return
        if k == 'decl':
            out.append(f'{p}pass')
            return
        if k == 'funcdef':
            out.append(f'{p}_define_function(ip, {self.const(n)})')
            return
        raise _cerr('invalid statement', 3000)

    def _namespace(self):
        ns = dict(_CG_NS)
        ns.update(self.consts)
        ns['mata_command'] = mata_command
        ns['_ucall'] = _ucall
        ns['_define_function'] = _define_function
        return ns

    def stmt(self, n):
        """Compile one statement into a callable taking no argument."""
        out = ['def _mata_stmt(V, ip):']
        self.st(n, 1, out, 0)
        src = '\n'.join(out)
        ns = self._namespace()
        exec(compile(src, '<mata>', 'exec'), ns)
        f = ns['_mata_stmt']
        V, ip = self.V, self.ip
        return lambda: f(V, ip)

    def function(self, body):
        """Compile the body of a user function into f(ip, V), V being the dict of its locals."""
        out = ['def _mata_fn(ip, V):']
        self.st(body, 1, out, 0)
        out.append('    return None')
        ns = self._namespace()
        exec(compile('\n'.join(out), '<mata function>', 'exec'), ns)
        return ns['_mata_fn']


# =========================================================================== mata commands
def _describe_type(v):
    if isinstance(v, OptState):
        return 8, 'struct optimize_struct scalar', ''
    if isinstance(v, FuncPtr):
        return 8, 'pointer scalar', ''
    t = _eltype(v)
    r, c = _shape(v)
    if r == 1 and c == 1:
        org = 'scalar'
        ext = ''
    elif r == 1:
        org, ext = 'rowvector', f'[{c}]'
    elif c == 1:
        org, ext = 'colvector', f'[{r}]'
    else:
        org, ext = 'matrix', f'[{r},{c}]'
    if t == 'string':
        A = _mat(v)
        nbytes = sum(len(str(s)) + 8 for s in A.ravel()) if A.size else 0
    elif t == 'complex':
        nbytes = 16 * r * c
    else:
        nbytes = 8 * r * c
    return nbytes, f'{t} {org}', ext


def mata_command(ip, words):
    V = state(ip)
    if not words:
        return None
    w = words[0]
    if w == 'clear':
        V.clear()
        _VIEWS.clear()
        return None
    if w in ('describe', 'desc', 'des', 'd'):
        lines = ['', f'{"# bytes":>13}   {"type":<28}name and extent', DASHES]
        for nm, F in sorted(_funcs(ip).items()):
            lines.append(f'{F.nbytes:>13}   {F.rettype:<28}{nm}()')
        for nm in sorted(V):
            if nm.startswith('\x00'):
                continue
            nbytes, typ, ext = _describe_type(V[nm])
            lines.append(f'{nbytes:>13}   {typ:<28}{nm}{ext}')
        lines.append(DASHES)
        _emit(ip, '\n'.join(lines) + '\n')
        return None
    if w == 'drop':
        for nm in words[1:]:
            V.pop(nm, None)
        return None
    if w in ('set', 'query', 'mlib', 'mosave', 'matsave', 'matuse', 'rename', 'stata', 'which', 'memory', 'help'):
        if w == 'rename' and len(words) == 3 and words[1] in V:
            V[words[2]] = V.pop(words[1])
            return None
        if w in ('set', 'query', 'memory', 'help', 'which'):
            return None
        raise _Unsupported(f'mata {w}')
    raise _cerr(f'invalid mata command: mata {" ".join(words)}', 3000)


# =========================================================================== driver
class _Feeder:
    """Hands physical lines to the parser, echoing them (": " for the first line of a statement,
    "> " for continuation lines) as Stata does."""

    def __init__(self, ip, lines, echo):
        self.ip = ip
        self.lines = lines
        self.k = 0
        self.echo = echo
        self.first = True

    def has_more(self):
        return self.k < len(self.lines)

    def fetch(self):
        if self.k >= len(self.lines):
            return None
        raw = self.lines[self.k]
        self.k += 1
        if self.echo:
            prefix = ': ' if self.first else '> '
            self.ip.out.write(self.ip._wrap_echo(prefix + raw.rstrip()), 'cmd')
        self.first = False
        src = raw
        if '`' in src:
            src = self.ip.expand(src)
        toks, cont = tokenize(src)
        if not cont:
            toks.append(NL)
        return toks


def _names(n, used, made):
    """Variables read (used) and assigned (made) in an AST node."""
    if not isinstance(n, tuple) or not n:
        return
    k = n[0]
    if k == 'name':
        used.add(n[1])
        return
    if k in ('const', 'matacmd', 'funcdef', 'fptr', 'decl'):
        return
    if k == 'assign':
        lv = n[1]
        if lv[0] == 'name':
            made.add(lv[1])
        else:
            _names(lv, used, made)
        _names(n[2], used, made)
        return
    if k == 'call':
        for a in n[2]:
            _names(a, used, made)
        return
    for x in n[1:]:
        if isinstance(x, tuple):
            _names(x, used, made)
        elif isinstance(x, list):
            for y in x:
                _names(y, used, made)


def _parse_chunk(feeder):
    """Read one input chunk (a line plus any continuation lines) and parse its statements."""
    feeder.first = True
    p = Parser(feeder.fetch, _funcs(feeder.ip))
    if not p._more():
        return None, []
    stmts = []
    while not p.at_buffer_end():
        stmts.append(p.statement())
    return p, stmts


def _run_chunk(ip, feeder):
    """Parse and execute one chunk. Returns (had_statements). Raises MataError/_Unsupported."""
    comp = Compiler(ip)
    try:
        p, stmts = _parse_chunk(feeder)
    except MataError:
        # skip the rest of a statement that failed to parse: nothing to do, lines already consumed
        raise
    if not stmts:
        return False
    V = state(ip)
    for s in stmts:
        # Mata compiles a statement before running it: a variable that is used but neither exists
        # nor is assigned anywhere in the statement is an error even on a branch never taken
        used, made = set(), set()
        _names(s, used, made)
        for nm in sorted(used - made):
            if nm not in V:
                raise _err(f'{nm} not found', 3499)
        f = comp.stmt(s)
        try:
            f()
        except KeyError as e:
            # a variable assigned only on a branch that was not taken
            raise _err(f'{e.args[0]} not found', 3499) from None
    return True


def _unsupported_msg(what):
    return (f'Stata Web: this Mata feature is not supported ({what}).\n'
            '(Stata Web chỉ chạy mata rút gọn: không có function, struct, class, con trỏ, thư viện .mlib.)')


def run_block(ip, raw_lines, colon, echo):
    """Run the physical lines of a `mata` / `mata:` block (without the closing `end`)."""
    feeder = _Feeder(ip, raw_lines, echo)
    ip.__dict__['mata_col'] = 0
    if echo:
        ip.out.write(HEADER + '\n', 'txt')
    while feeder.has_more():
        try:
            had = _run_chunk(ip, feeder)
        except (MataError, _Unsupported, StataError, ArithmeticError, ValueError, TypeError, IndexError,
                np.linalg.LinAlgError) as e:
            if isinstance(e, _Unsupported):
                text, rc = _unsupported_msg(e), 3000
            elif isinstance(e, MataError):
                text, rc = e.text, e.rc
            elif isinstance(e, StataError):
                text, rc = e.msg, e.rc
            else:
                text, rc = f'{"<istmt>":>24}:  3000  internal error ({type(e).__name__}: {e})', 3000
            if colon:
                rest = len(raw_lines) - feeder.k
                tail = ''
                if rest > 0:
                    tail = f'\n({rest} line{"s" if rest != 1 else ""} skipped)'
                raise StataError(text + tail + '\n' + DASHES, rc)
            ip.__dict__['mata_col'] = 0
            ip.err(text + '\n')
            ip.out.write(f'r({rc});\n', 'err')
            _emit(ip, '\n')
            continue
        if had:
            _emit(ip, '\n')
    if echo:
        ip.out.write(': end\n' + DASHES + '\n', 'cmd')


def run_line(ip, text):
    """`mata: stmt` (or `mata stmt` for a mata command such as `mata clear`)."""
    feeder = _Feeder(ip, [text], False)
    ip.__dict__['mata_col'] = 0
    try:
        _run_chunk(ip, feeder)
    except _Unsupported as e:
        raise StataError(_unsupported_msg(e), 3000)
    except MataError as e:
        raise StataError(e.text, e.rc)
