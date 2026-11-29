"""Stata-style number/string formatting (%fmt directives and %w.0g display)."""
import math
import re

import numpy as np

_FMT_RE = re.compile(r'^%(-)?(0)?(\d+)?(?:\.(\d+))?([fgecs])(c)?$')


def is_missing(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def _strip0(s):
    # drop leading zero: 0.5 -> .5, -0.5 -> -.5
    if s.startswith('0.'):
        return s[1:]
    if s.startswith('-0.'):
        return '-' + s[2:]
    return s


def g_fmt(x, w=9):
    """Emulate Stata %w.0g: at most w chars, max digits, no trailing zeros."""
    if is_missing(x):
        return '.'
    x = float(x)
    if x == 0:
        return '0'
    if math.isinf(x):
        return '.'
    neg = x < 0
    ax = abs(x)
    room = w - 1  # one character is kept for the sign, as in Stata
    # exponential form: max(1, w-7) decimals, trailing zeros kept (Stata: %9.0g -> 3.70e-06)
    expdec = max(1, w - 7)

    def expform():
        s = f'{ax:.{expdec}e}'
        mant, ex = s.split('e')
        exn = int(ex)
        return f'{mant}e{"+" if exn >= 0 else "-"}{abs(exn):02d}'
    best = None
    if ax >= 1:
        # fixed form only while the integer part leaves room for at least one more character
        intd = len(str(int(ax)))
        if intd <= w - 2:
            for dec in range(max(0, room - intd - 1), -1, -1):
                s = f'{ax:.{dec}f}'
                if '.' in s:
                    s = s.rstrip('0').rstrip('.')
                if len(s) <= room:
                    if len(s.split('.')[0]) <= w - 2:
                        best = s
                    break
    else:
        # fixed form for |x| < 1 if it keeps at least as many significant digits as the exponential form
        for dec in range(room - 1, 0, -1):
            raw = f'{ax:.{dec}f}'
            s = _strip0(raw.rstrip('0').rstrip('.') if '.' in raw else raw)
            if len(s) <= room:
                if raw.startswith('1'):
                    best = s if len(s) <= room else None
                    break
                lead = -int(math.floor(math.log10(ax))) - 1   # zeros after the point, before rounding
                sig = dec - lead
                if sig >= expdec + 1 and s not in ('', '.', '0'):
                    best = s
                break
    if best is None:
        best = expform()
    return ('-' + best) if neg else best


def _commas(intpart):
    return f'{int(intpart):,}'


def fmt_num(x, fmt):
    """Apply a Stata %fmt to a number; returns string padded to width."""
    fs = fmt.strip()
    if fs.startswith('%t') or fs.startswith('%-t'):
        from .funcs_extra import tfmt
        r = tfmt(x, fs)
        if r is not None:
            return r
    m = _FMT_RE.match(fs)
    if not m:
        return g_fmt(x)
    left, zero, w, d, typ, comma = m.groups()
    w = int(w) if w else 0
    if typ == 's':
        s = str(x)
    elif is_missing(x):
        s = '.'
    else:
        x = float(x)
        if typ == 'f':
            dd = int(d) if d is not None else 0
            if comma:
                s = f'{x:,.{dd}f}'
            else:
                s = f'{x:.{dd}f}'
            if s in ('-0', ) or re.fullmatch(r'-0\.0*', s):
                s = s[1:]
            if dd > 0 and not comma and w and len(s) > w:
                s = _strip0(s)
            if len(s) > w and w and dd > 0:
                # Stata falls back to g when it does not fit
                s = g_fmt(x, w)
        elif typ == 'g':
            dd = int(d) if d else 0
            if dd == 0:
                s = g_fmt(x, w if w else 9)
                if comma:
                    try:
                        if float(s) == int(float(s)) and 'e' not in s:
                            s = f'{int(float(s)):,}'
                    except ValueError:
                        pass
            else:
                s = f'{x:.{dd}g}'
                s = _strip0(s)
        elif typ == 'e':
            dd = int(d) if d is not None else 2
            s = f'{x:.{dd}e}'
        else:
            s = str(x)
    if zero and not left and typ == 'f':
        return s.rjust(w, '0') if w else s
    if left:
        return s.ljust(w)
    return s.rjust(w)


def fmt_any(v, fmt=None):
    if isinstance(v, str):
        if fmt:
            m = _FMT_RE.match(fmt)
            if m and m.group(5) == 's':
                return fmt_num(v, fmt)
        return v
    if fmt:
        return fmt_num(v, fmt)
    return g_fmt(v, 9).strip()


def num_to_macro(x):
    """String form of a number stored in a macro / displayed by `=exp' (Stata: %18.0g, i.e. up to
    16 significant digits: 1/3 -> .3333333333333333, 1e16 -> 1.00000000000e+16)."""
    if is_missing(x):
        return '.'
    if isinstance(x, (int, np.integer)) and abs(int(x)) < 10 ** 15:
        return str(int(x))
    x = float(x)
    if math.isinf(x) or abs(x) >= 8.988e307:
        return '.'
    if x == int(x) and abs(x) < 1e15:
        return str(int(x))
    return g_fmt(x, 18).strip()


def display_num(x):
    """Default numeric display in `display` (Stata uses %10.0g-like, max 8 sig digits)."""
    if is_missing(x):
        return '.'
    x = float(x)
    if x == int(x) and abs(x) < 1e10:
        return str(int(x))
    return g_fmt(x, 10).strip()


def abbrev(name, w=12):
    """Stata abbreviation of a name to width w using ~."""
    if len(name) <= w:
        return name
    return name[: w - 2] + '~' + name[-1:]


def comma_int(n):
    try:
        return f'{int(n):,}'
    except (TypeError, ValueError):
        return '.'
