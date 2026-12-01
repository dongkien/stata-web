"""In-memory Stata dataset."""
import copy
import fnmatch
import re

import numpy as np

from .errors import StataError

NUM_TYPES = ('byte', 'int', 'long', 'float', 'double')


def is_str_type(t):
    return t.startswith('str')


def store_cast(arr, typ):
    """Round values to the storage precision of a Stata type."""
    if is_str_type(typ):
        return arr
    a = np.asarray(arr, dtype=float)
    if typ == 'float':
        with np.errstate(over='ignore', invalid='ignore'):
            return a.astype(np.float32).astype(np.float64)
    if typ in ('byte', 'int', 'long'):
        out = a.copy()
        ok = ~np.isnan(out)
        out[ok] = np.trunc(out[ok])
        return out
    return a


def promote_type(typ, arr):
    """Promotion used by replace: integer types become float/double if needed."""
    if is_str_type(typ):
        return typ
    a = np.asarray(arr, dtype=float)
    ok = a[~np.isnan(a)]
    if typ in ('byte', 'int', 'long'):
        if ok.size and np.any(ok != np.trunc(ok)):
            return 'float' if typ in ('byte', 'int') else 'double'
        if ok.size:
            mx, mn = ok.max(), ok.min()
            if typ == 'byte' and (mx > 100 or mn < -127):
                typ = 'int'
            if typ == 'int' and (mx > 32740 or mn < -32767):
                typ = 'long'
            if typ == 'long' and (mx > 2147483620 or mn < -2147483647):
                typ = 'double'
    return typ


class Data:
    def __init__(self):
        self.vars = []
        self.cols = {}
        self.types = {}
        self.varlab = {}
        self.vallab = {}      # var -> label name
        self.formats = {}
        self.labels = {}      # label name -> {value: text}
        self.sortedby = []
        self.notes = []
        self.label = ''
        self.chars = {}
        self.ts = None        # dict(panel=, time=, delta=1)
        self.n = 0
        self.filename = ''
        self.timestamp = ''
        self.saved_fp = None   # fingerprint when last loaded/saved (describe's "changed")

    # ------------------------------------------------------------------
    def copy(self):
        d = Data()
        d.vars = list(self.vars)
        d.cols = {k: v.copy() for k, v in self.cols.items()}
        d.types = dict(self.types)
        d.varlab = dict(self.varlab)
        d.vallab = dict(self.vallab)
        d.formats = dict(self.formats)
        d.labels = copy.deepcopy(self.labels)
        d.sortedby = list(self.sortedby)
        d.notes = list(self.notes)
        d.label = self.label
        d.ts = dict(self.ts) if self.ts else None
        d.chars = {k: dict(v) for k, v in self.chars.items()}
        d.n = self.n
        d.filename = self.filename
        d.timestamp = self.timestamp
        d.saved_fp = self.saved_fp
        return d

    def fingerprint(self):
        """Hash of the dataset contents and attributes; the order of observations is ignored, since
        Stata's sort does not mark the data as changed."""
        import hashlib
        h = hashlib.md5()
        meta = (self.vars, [self.types[v] for v in self.vars], [self.formats.get(v) for v in self.vars],
                sorted(self.varlab.items()), sorted(self.vallab.items()),
                sorted((k, sorted(v.items())) for k, v in self.labels.items()), self.label, self.n,
                sorted((k, sorted(v.items())) for k, v in self.chars.items()), list(self.notes))
        h.update(repr(meta).encode('utf-8', 'replace'))
        acc = np.zeros(self.n, dtype=np.uint64)
        mul = np.uint64(1000003)
        with np.errstate(over='ignore'):
            for v in self.vars:
                col = self.cols[v]
                if is_str_type(self.types[v]):
                    hv = np.array([hash(str(x)) & 0xFFFFFFFFFFFFFFFF for x in col], dtype=np.uint64)
                else:
                    a = np.array(col, dtype=np.float64)
                    a[np.isnan(a)] = 1.2345e300
                    hv = a.view(np.uint64)
                acc = (acc * mul) ^ hv
            h.update(str(int(acc.sum(dtype=np.uint64))).encode())
        return h.hexdigest()

    def changed(self):
        """describe's r(changed): the data differ from the version last used or saved."""
        if self.saved_fp is None:
            return bool(self.vars or self.n)
        return self.fingerprint() != self.saved_fp

    @property
    def N(self):
        return self.n

    def set_obs(self, n):
        if n < self.n:
            raise StataError('observations cannot be reduced with set obs', 198)
        add = n - self.n
        for v in self.vars:
            if is_str_type(self.types[v]):
                self.cols[v] = np.concatenate([self.cols[v], np.array([''] * add, dtype=object)])
            else:
                self.cols[v] = np.concatenate([self.cols[v], np.full(add, np.nan)])
        self.n = n

    def has(self, name):
        return name in self.cols

    def isstr(self, name):
        return is_str_type(self.types[name])

    # ------------------------------------------------------------------
    def resolve(self, name, allow_abbrev=True, required=True):
        """Resolve a (possibly abbreviated or ~ wildcard) variable name."""
        if name in self.cols:
            return name
        if '~' in name:
            pat = name.replace('~', '*')
            m = [v for v in self.vars if fnmatch.fnmatchcase(v, pat)]
            if len(m) == 1:
                return m[0]
            if len(m) > 1:
                raise StataError(f'{name} ambiguous abbreviation', 111)
        elif allow_abbrev:
            m = [v for v in self.vars if v.startswith(name)]
            if len(m) == 1:
                return m[0]
            if len(m) > 1:
                raise StataError(f'{name} ambiguous abbreviation', 111)
        if required:
            raise StataError(f'variable {name} not found', 111)
        return None

    def expand_varlist(self, tokens, allow_new=False):
        out = []
        for t in tokens:
            if t in ('_all', '*') and not allow_new:
                out.extend(self.vars)
                continue
            if '-' in t and not t.startswith('-') and '*' not in t:
                a, b = t.split('-', 1)
                a, b = self.resolve(a), self.resolve(b)
                i, j = self.vars.index(a), self.vars.index(b)
                out.extend(self.vars[i:j + 1])
                continue
            if '*' in t or '?' in t:
                m = [v for v in self.vars if fnmatch.fnmatchcase(v, t)]
                if not m:
                    raise StataError(f'variable {t} not found', 111)
                out.extend(m)
                continue
            if allow_new and t not in self.cols:
                out.append(t)
            else:
                out.append(self.resolve(t))
        return out

    # ------------------------------------------------------------------
    def add_var(self, name, values, typ='float', fmt=None, label=None):
        check_name(name)
        if name in self.cols:
            raise StataError(f'variable {name} already defined', 110)
        if is_str_type(typ):
            vals = np.array(values, dtype=object)
        else:
            vals = store_cast(values, typ)
        self.vars.append(name)
        self.cols[name] = vals
        self.types[name] = typ
        self.formats[name] = fmt or default_format(typ)
        if label:
            self.varlab[name] = label

    def set_col(self, name, values):
        typ = self.types[name]
        if is_str_type(typ):
            self.cols[name] = np.array(values, dtype=object)
            mx = max((len(str(s)) for s in self.cols[name]), default=1)
            self.types[name] = 'str%d' % max(1, mx)
        else:
            self.cols[name] = store_cast(values, typ)

    def drop_vars(self, names):
        for n in names:
            self.vars.remove(n)
            for d in (self.cols, self.types, self.varlab, self.vallab, self.formats, self.chars):
                d.pop(n, None)
        if self.ts and (self.ts.get('panel') in names or self.ts.get('time') in names):
            self.ts = None
        self.sortedby = [s for s in self.sortedby if s not in names]
        if not self.vars:
            # Stata: dropping every variable also drops the observations
            self.n = 0

    def keep_obs(self, mask):
        mask = np.asarray(mask, dtype=bool)
        for v in self.vars:
            self.cols[v] = self.cols[v][mask]
        self.n = int(mask.sum())

    def reorder(self, idx):
        for v in self.vars:
            self.cols[v] = self.cols[v][idx]

    def rename(self, old, new):
        check_name(new)
        if new in self.cols:
            raise StataError(f'{new} already defined', 110)
        i = self.vars.index(old)
        self.vars[i] = new
        for d in (self.cols, self.types, self.varlab, self.vallab, self.formats, self.chars):
            if old in d:
                d[new] = d.pop(old)
        self.sortedby = [new if s == old else s for s in self.sortedby]
        if self.ts:
            for k in ('panel', 'time'):
                if self.ts.get(k) == old:
                    self.ts[k] = new

    def value_text(self, var, value):
        ln = self.vallab.get(var)
        if ln and ln in self.labels:
            lab = self.labels[ln]
            try:
                key = float(value)
            except (TypeError, ValueError):
                return None
            for k, t in lab.items():
                if float(k) == key:
                    return t
        return None

    def sort(self, keys, stable=True):
        if self.n == 0 or not keys:
            self.sortedby = list(keys)
            return
        arrays = []
        for k in reversed(keys):
            a = self.cols[k]
            if is_str_type(self.types[k]):
                arrays.append(np.array([str(s) for s in a], dtype=object))
            else:
                arrays.append(np.where(np.isnan(a), np.inf, a))
        idx = np.lexsort(arrays) if all(a.dtype != object for a in arrays) else _lexsort_obj(arrays)
        self.reorder(idx)
        self.sortedby = list(keys)


def _lexsort_obj(arrays):
    n = len(arrays[0])
    keys = list(zip(*reversed(arrays)))
    return np.array(sorted(range(n), key=lambda i: keys[i]), dtype=int)


_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]{0,31}$')
RESERVED = {'_all', '_b', '_coef', '_cons', '_n', '_N', '_pi', '_pred', '_rc', '_se', '_skip',
            'byte', 'double', 'float', 'if', 'in', 'int', 'long', 'using', 'with'}


def check_name(name):
    if not _NAME_RE.match(name) or name in RESERVED:
        raise StataError(f'{name} invalid name', 198)


def default_format(typ):
    if is_str_type(typ):
        try:
            w = int(typ[3:])
        except ValueError:
            w = 9
        return '%' + str(max(9, w)) + 's'      # Stata: str1-str9 display with %9s
    return {'byte': '%8.0g', 'int': '%8.0g', 'long': '%12.0g', 'float': '%9.0g',
            'double': '%10.0g'}[typ]


# ----------------------------------------------------------------------
_TYPEMAP = {'b': 'byte', 'h': 'int', 'l': 'long', 'f': 'float', 'd': 'double'}


def read_dta(path):
    import pandas as pd
    with pd.io.stata.StataReader(path) as r:
        df = r.read(convert_categoricals=False, convert_missing=False,
                    preserve_dtypes=True, convert_dates=False)
        try:
            varlabels = r.variable_labels()
        except Exception:
            varlabels = {}
        try:
            vlabs = r.value_labels()
        except Exception:
            vlabs = {}
        typlist = list(getattr(r, '_typlist', []))
        fmtlist = list(getattr(r, '_fmtlist', []))
        lbllist = list(getattr(r, '_lbllist', []))
        try:
            dlabel = r.data_label
        except Exception:
            dlabel = ''
        try:
            tstamp = r.time_stamp or ''
        except Exception:  # noqa: BLE001
            tstamp = ''
    d = Data()
    d.n = len(df)
    for i, c in enumerate(df.columns):
        t = typlist[i] if i < len(typlist) else None
        col = df[c]
        if isinstance(t, int) or col.dtype == object:
            typ = 'str%d' % (t if isinstance(t, int) and t > 0 else max(1, int(col.astype(str).str.len().max() or 1)))
            vals = np.array(['' if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in col], dtype=object)
        else:
            typ = _TYPEMAP.get(t, 'double')
            vals = pd.to_numeric(col, errors='coerce').to_numpy(dtype=float)
        d.vars.append(c)
        d.cols[c] = vals
        d.types[c] = typ
        d.formats[c] = fmtlist[i] if i < len(fmtlist) and fmtlist[i] else default_format(typ)
        if varlabels.get(c):
            d.varlab[c] = varlabels[c]
        if i < len(lbllist) and lbllist[i]:
            d.vallab[c] = lbllist[i]
    for name, mp in (vlabs or {}).items():
        d.labels[name] = {float(k): str(v) for k, v in mp.items()}
    d.label = dlabel or ''
    # characteristics (pandas skips them): restore tsset/xtset settings saved in the file, as Stata does
    try:
        chars = _read_chars(path)
    except Exception:  # noqa: BLE001
        chars = {}
    # char list shows the file order; new characteristics go in front (dict order is reversed)
    d.chars = {k: dict(reversed(list(v.items()))) for k, v in chars.items() if k == '_dta' or k in d.cols}
    dta = chars.get('_dta', {})
    tvar = dta.get('_TStvar') or dta.get('tis')
    pvar = dta.get('_TSpanel') or dta.get('iis') or None
    if tvar and tvar in d.cols:
        delta = 1.0
        ds = dta.get('_TSdelta', '')
        if ds:
            try:
                delta = _stata_hex(ds)
            except Exception:  # noqa: BLE001
                delta = 1.0
        d.ts = {'panel': pvar if pvar in d.cols else None, 'time': tvar, 'delta': delta}
    try:
        srt = _read_sortlist(path, len(d.vars))
        d.sortedby = [d.vars[k - 1] for k in srt if 1 <= k <= len(d.vars)]
    except Exception:  # noqa: BLE001
        pass
    d.timestamp = tstamp
    d.saved_fp = d.fingerprint()
    return d


def _read_sortlist(path, nvar):
    """Sort order stored in a .dta file (formats 117-119): 1-based variable numbers."""
    import re as _re
    import struct as _st
    with open(path, 'rb') as fh:
        b = fh.read()
    rel = _re.search(rb'<release>(\d+)</release>', b[:300])
    if not rel:
        return []
    size = 4 if int(rel.group(1)) >= 119 else 2
    lsf = b'<byteorder>LSF' in b[:300]
    i = b.find(b'<sortlist>')
    if i < 0:
        return []
    i += len(b'<sortlist>')
    out = []
    for k in range(nvar + 1):
        raw = b[i + k * size:i + (k + 1) * size]
        if len(raw) < size:
            break
        v = _st.unpack(('<' if lsf else '>') + ('I' if size == 4 else 'H'), raw)[0]
        if v == 0:
            break
        out.append(v)
    return out


def _stata_hex(s):
    """Stata's %21x number '+1.0000000000000X+000' -> float."""
    import re as _re
    m = _re.match(r'^([+-])(\d)\.([0-9a-fA-F]+)X([+-]\d+)$', s.strip())
    if not m:
        return float(s)
    mant = int(m.group(2)) + int(m.group(3), 16) / 16 ** len(m.group(3))
    sign = -1 if m.group(4).startswith('-') else 1
    v = mant * 2.0 ** (sign * int(m.group(4)[1:], 16))   # %21x: exponent is hexadecimal
    return -v if m.group(1) == '-' else v


def _read_chars(path):
    """Characteristics of a .dta file (formats 117-119) as {varname: {charname: value}}."""
    import re as _re
    import struct as _st
    with open(path, 'rb') as fh:
        b = fh.read()
    rel = _re.search(rb'<release>(\d+)</release>', b[:300])
    if not rel:
        return {}
    release = int(rel.group(1))
    lsf = b'<byteorder>LSF' in b[:300]
    nm = 129 if release >= 118 else 33
    i = b.find(b'<characteristics>')
    j = b.find(b'</characteristics>', i)
    if i < 0 or j < 0:
        return {}
    sec = b[i + len(b'<characteristics>'):j]
    out = {}
    k = 0
    while True:
        k = sec.find(b'<ch>', k)
        if k < 0:
            break
        L = _st.unpack('<I' if lsf else '>I', sec[k + 4:k + 8])[0]
        body = sec[k + 8:k + 8 + L]
        v = body[:nm].split(b'\0')[0].decode('utf-8', 'replace')
        c = body[nm:2 * nm].split(b'\0')[0].decode('utf-8', 'replace')
        val = body[2 * nm:].split(b'\0')[0].decode('utf-8', 'replace')
        out.setdefault(v, {})[c] = val
        k = k + 8 + L
    return out


def _fix_varnames(path, names):
    """pandas' to_stata renames variables that are Mata reserved words (local -> _local); Stata
    itself accepts them. Put the intended names back into the <varnames> block (format 118)."""
    try:
        with open(path, 'rb') as fh:
            raw = bytearray(fh.read())
        a = raw.find(b'<varnames>')
        b = raw.find(b'</varnames>')
        if a < 0 or b < 0:
            return
        a += len(b'<varnames>')
        w = (b - a) // max(len(names), 1)
        if w * len(names) != b - a or w < 33:
            return
        changed = False
        for i, nm in enumerate(names):
            ent = bytes(raw[a + i * w:a + (i + 1) * w]).split(b'\0', 1)[0].decode('utf-8', 'replace')
            if ent != nm and len(nm.encode()) < w:
                raw[a + i * w:a + (i + 1) * w] = nm.encode().ljust(w, b'\0')
                changed = True
        if changed:
            with open(path, 'wb') as fh:
                fh.write(bytes(raw))
    except OSError:
        pass


def write_dta(d, path):
    import pandas as pd
    cols = {}
    convert = {}
    for v in d.vars:
        if d.isstr(v):
            cols[v] = pd.Series(list(d.cols[v]), dtype=object)
        else:
            t = d.types[v]
            a = d.cols[v]
            if t in ('byte', 'int', 'long') and not np.isnan(a).any():
                dt = {'byte': 'int8', 'int': 'int16', 'long': 'int32'}[t]
                try:
                    cols[v] = pd.Series(a.astype(dt))
                except (OverflowError, ValueError):
                    cols[v] = pd.Series(a)
            elif t == 'float':
                cols[v] = pd.Series(a.astype(np.float32))
            else:
                cols[v] = pd.Series(a)
    df = pd.DataFrame(cols)
    vlabs = {}
    for v, ln in d.vallab.items():
        if ln in d.labels and not d.isstr(v):
            col = d.cols[v]
            ok = col[~np.isnan(col)]
            if ok.size and np.all(ok == np.trunc(ok)):
                vlabs[v] = {int(k): t for k, t in d.labels[ln].items()}
                df[v] = df[v].astype('float64')
    try:
        df.to_stata(path, write_index=False, version=118,
                    variable_labels={k: v[:80] for k, v in d.varlab.items() if k in d.cols},
                    value_labels=vlabs or None, data_label=(d.label or None))
    except TypeError:
        df.to_stata(path, write_index=False, version=118,
                    variable_labels={k: v[:80] for k, v in d.varlab.items() if k in d.cols})
    _fix_varnames(path, d.vars)
    try:
        _write_sortlist(path, [d.vars.index(v) + 1 for v in d.sortedby if v in d.vars])
    except Exception:  # noqa: BLE001
        pass
    try:
        _write_formats_chars(path, d)
    except Exception:  # noqa: BLE001
        pass


def _hex21x(v):
    """float -> Stata's %21x text ('+1.0000000000000X+000'), as tsset stores _TSdelta."""
    if v == 0:
        return '+0.0000000000000X-3ff'
    sgn = '-' if v < 0 else '+'
    h = float(abs(v)).hex()            # '0x1.8000000000000p+1'
    mant, ex = h[2:].split('p')
    a, b = mant.split('.') if '.' in mant else (mant, '0')
    b = (b + '0' * 13)[:13]
    e = int(ex)
    return '%s%s.%sX%s%03x' % (sgn, a, b, '-' if e < 0 else '+', abs(e))


def _write_formats_chars(path, d):
    """pandas writes default display formats and no characteristics; store the engine's
    formats and the characteristics (with tsset/xtset settings), as Stata's save does."""
    import re as _re
    import struct as _st
    with open(path, 'rb') as fh:
        b = bytearray(fh.read())
    rel = _re.search(rb'<release>(\d+)</release>', bytes(b[:300]))
    if not rel or int(rel.group(1)) < 118:
        return
    lsf = b'<byteorder>LSF' in bytes(b[:300])
    q = '<Q' if lsf else '>Q'
    I4 = '<I' if lsf else '>I'
    # formats: 57 bytes per variable
    i = b.find(b'<formats>')
    if i >= 0:
        i += len(b'<formats>')
        for k, v in enumerate(d.vars):
            f = (d.formats.get(v) or '').encode('utf-8')[:56]
            if f.startswith(b'%'):
                b[i + 57 * k:i + 57 * (k + 1)] = f + b'\0' * (57 - len(f))
    # characteristics
    chars = {}
    for owner, cd in (d.chars or {}).items():
        if owner == '_dta' or owner in d.cols:
            for c, val in reversed(list(cd.items())):
                chars.setdefault(owner, {})[c] = val
    if '_dta' in chars:
        chars['_dta'] = {k: v for k, v in chars['_dta'].items() if not k.startswith('_TS') and k not in ('tis', 'iis')}
        if not chars['_dta']:
            del chars['_dta']
    if d.ts and d.ts.get('time') in d.cols:
        dta = chars.get('_dta', {})
        if d.ts.get('panel'):
            dta['iis'] = d.ts['panel']
            dta['_TSpanel'] = d.ts['panel']
        dta['tis'] = d.ts['time']
        dta['_TSdelta'] = _hex21x(float(d.ts.get('delta') or 1.0))
        dta['_TSitrvl'] = '1'
        dta['_TStvar'] = d.ts['time']
        chars['_dta'] = dta
    if not chars:
        return
    body = b''
    for owner, cd in chars.items():
        for c, val in cd.items():
            ent = owner.encode('utf-8')[:128].ljust(129, b'\0') + c.encode('utf-8')[:128].ljust(129, b'\0') + \
                str(val).encode('utf-8') + b'\0'
            body += b'<ch>' + _st.pack(I4, len(ent)) + ent + b'</ch>'
    i = b.find(b'<characteristics>')
    j = b.find(b'</characteristics>', i)
    if i < 0 or j < 0:
        return
    i += len(b'<characteristics>')
    old = j - i
    b[i:j] = body
    shift = len(body) - old
    m = b.find(b'<map>')
    if m >= 0 and shift:
        m += len(b'<map>')
        offs = [_st.unpack(q, bytes(b[m + 8 * k:m + 8 * k + 8]))[0] for k in range(14)]
        for k in range(9, 14):
            offs[k] += shift
        b[m:m + 112] = b''.join(_st.pack(q, o) for o in offs)
    with open(path, 'wb') as fh:
        fh.write(bytes(b))


def _write_sortlist(path, idx):
    """pandas leaves the sort list of the .dta empty; store the sort order as Stata does."""
    import re as _re
    import struct as _st
    if not idx:
        return
    with open(path, 'r+b') as fh:
        b = fh.read()
        rel = _re.search(rb'<release>(\d+)</release>', b[:300])
        i = b.find(b'<sortlist>')
        j = b.find(b'</sortlist>')
        if not rel or i < 0 or j < 0:
            return
        size = 4 if int(rel.group(1)) >= 119 else 2
        i += len(b'<sortlist>')
        if (len(idx) + 1) * size > j - i:
            return
        fmt = ('<' if b'<byteorder>LSF' in b[:300] else '>') + ('I' if size == 4 else 'H')
        fh.seek(i)
        fh.write(b''.join(_st.pack(fmt, k) for k in idx))
