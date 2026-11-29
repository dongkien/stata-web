"""Stata emulator for teaching causal inference (runs in Pyodide)."""
import numpy as _np


def _raise_on_nan(fn):
    """numpy in Pyodide (WebAssembly LAPACK) returns NaN instead of raising LinAlgError for a singular
    or non positive-definite matrix. The engine relies on the exception to fall back (pinv, Marquardt
    steps...), so make inv/solve/cholesky raise exactly as native numpy does."""
    def wrapped(a, *args, **kw):
        r = fn(a, *args, **kw)
        if isinstance(r, _np.ndarray) and r.size and not _np.all(_np.isfinite(r)):
            ins = [_np.asarray(a)] + [_np.asarray(x) for x in args if isinstance(x, (list, tuple, _np.ndarray))]
            if all(x.dtype.kind in 'fciu' and _np.all(_np.isfinite(x)) for x in ins):
                raise _np.linalg.LinAlgError('Singular matrix')
        return r
    wrapped.__wrapped__ = fn
    wrapped.__name__ = getattr(fn, '__name__', 'linalg')
    return wrapped


for _name in ('inv', 'solve', 'cholesky'):
    _f = getattr(_np.linalg, _name)
    if not hasattr(_f, '__wrapped__'):
        setattr(_np.linalg, _name, _raise_on_nan(_f))

from .interp import Interp, load_commands  # noqa: E402

load_commands()

__all__ = ['Interp']
