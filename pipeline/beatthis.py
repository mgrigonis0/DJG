"""Downbeat finder: the "small0" network of Beat This! (Foscarin, Schlüter & Widmer, ISMIR 2024; code and weights MIT,
github.com/CPJKU/beat_this), run with numpy only, so it works on Intel Macs where no ONNX/PyTorch runtime is available.

models/beatthis_small0.json + .npz: the official ONNX export of small0 (openmirlab/beat-this-onnx, SHA-256 74b5d843...)
with everything that does not depend on the input folded away for a fixed 500-frame (10 s) window. Outputs match
onnxruntime to within 1e-5 (tests/test_beatthis.py; build notes in the project's downbeat/README.md).

Speed: the network only listens to 10 s slices, one per minute, plus extra slices that bisect any gap where two slices
disagree about where bar 1 is (a stray half bar or odd beats) until the change is pinned down. Tested on 8 tracks and
16 copies with 1 bar or 2 beats inserted: bar lines agree with listening to the whole track 93-95% of the time.
"""
import json, os, sys
import numpy as np
import librosa
from numba import njit

HERE = getattr(sys, '_MEIPASS', None) or os.path.dirname(os.path.abspath(__file__))   # packaged app: models/ is in its folder
FR = 500                     # frames per slice (50 per second)
BORDER = 6                   # frames at each slice edge that are not used
EVERY = 3000                 # one slice every 60 s
CONF = .15                   # a slice decides bar 1 if its best phase beats the next by this much (mean probability),
REL = .35                    # or by this share of the best, when the network hears downbeats only faintly
COST = 4.0                   # cost of changing bar-1 phase between beats (in summed downbeat probability)

# ---- network -------------------------------------------------------------------------------------------------------
_EA = np.array([-2.72614225801306e-10, 2.77068142495902e-08, -2.10102402082508e-06, -5.69250639462346e-05,
                -7.34990630326855e-04, -2.95459980854025e-03, -1.60960333262415e-02], np.float32)
_EB = np.array([-1.45660718464996e-05, -2.13374055278905e-04, -1.68282697438203e-03, -7.37332916720468e-03,
                -1.42647390514189e-02], np.float32)


@njit(cache=True, fastmath=True, error_model='numpy')
def _erf_flat(y, out):
    """float32 erf (Eigen's rational approximation, max error 5e-7). error_model='numpy' drops numba's divide-by-zero
    check, which otherwise stops the loop from running 8 values at a time (4x faster)."""
    for i in range(y.size):
        v = min(max(y[i], np.float32(-4.)), np.float32(4.))
        x2 = v * v
        p = np.float32(_EA[0])
        for k in range(1, 7):
            p = p * x2 + _EA[k]
        q = np.float32(_EB[0])
        for k in range(1, 5):
            q = q * x2 + _EB[k]
        out[i] = v * p / q


@njit(cache=True, fastmath=True, error_model='numpy')
def _erf1(v):
    """one value of _erf_flat (same code and flags)"""
    v = min(max(v, np.float32(-4.)), np.float32(4.))
    x2 = v * v
    p = np.float32(_EA[0])
    for k in range(1, 7):
        p = p * x2 + _EA[k]
    q = np.float32(_EB[0])
    for k in range(1, 5):
        q = q * x2 + _EB[k]
    return v * p / q


def _erf(x):
    out = np.empty(x.size, np.float32)          # a separate output array: in place, the loop is not vectorised
    _erf_flat(x.reshape(-1), out)
    return out.reshape(x.shape)


@njit(cache=True, fastmath=True, error_model='numpy', inline='always')
def _expf(x):
    """float32 exp for x <= 0 (Cephes expf polynomial, about 1 ulp), written so the loop runs 8 values at a time;
    numba calls the C library's expf one value at a time, which made softmax the slowest step of the network"""
    x = max(x, np.float32(-87.0))
    fx = np.floor(x * np.float32(1.44269504088896341) + np.float32(0.5))
    r = x - fx * np.float32(0.693359375) - fx * np.float32(-2.12194440e-4)
    p = np.float32(1.9875691500E-4)
    p = p * r + np.float32(1.3981999507E-3)
    p = p * r + np.float32(8.3334519073E-3)
    p = p * r + np.float32(4.1665795894E-2)
    p = p * r + np.float32(1.6666665459E-1)
    p = p * r + np.float32(5.0000001201E-1)
    t = p * (r * r) + r + np.float32(1.0)
    return t * np.int32((np.int32(fx) + np.int32(127)) * np.int32(8388608)).view(np.float32)


@njit(cache=True, fastmath=True, error_model='numpy')
def _softmax_rows(y):
    """softmax over each row, in place"""
    n, m = y.shape
    for i in range(n):
        row = y[i]
        mx = row[0]
        for j in range(1, m):
            mx = max(mx, row[j])
        s = np.float32(0.)
        for j in range(m):
            v = _expf(row[j] - mx)
            row[j] = v
            s += v
        inv = np.float32(1.) / s
        for j in range(m):
            row[j] *= inv


def _softmax(x, inplace=False):
    y = x if inplace else x.copy()
    _softmax_rows(y.reshape(-1, y.shape[-1]))
    return y


_DT = {1: np.float32, 6: np.int32, 7: np.int64, 9: np.bool_, 11: np.float64}


def _conv(x, w, b, strides, pads):
    x = np.pad(x, ((0, 0), (0, 0), (pads[0], pads[2]), (pads[1], pads[3])))
    N, C, H, W = x.shape
    O, _, kh, kw = w.shape
    sh, sw = strides
    Ho = (H - kh) // sh + 1
    Wo = (W - kw) // sw + 1
    cols = np.empty((N, C, kh, kw, Ho, Wo), x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j] = x[:, :, i:i + sh * Ho:sh, j:j + sw * Wo:sw]
    if N == 1:      # one matrix product (same values as the einsum, 20% faster)
        y = (w.reshape(O, -1) @ cols.reshape(C * kh * kw, Ho * Wo)).reshape(1, O, Ho, Wo)
    else:
        y = np.einsum('nckluv,ockl->nouv', cols, w, optimize=True)
    if b is not None:
        y = y + b[None, :, None, None]
    return y.astype(np.float32)


def _op(op, A, I):
    if op == 'Add': return [I[0] + I[1]]
    if op == 'Mul': return [I[0] * I[1]]
    if op == 'Div': return [I[0] / I[1]]
    if op == 'Neg': return [-I[0]]
    if op == 'MatMul': return [np.matmul(I[0], I[1])]
    if op == 'Erf': return [_erf(np.ascontiguousarray(I[0], np.float32))]
    if op == 'Sigmoid': return [(1 / (1 + np.exp(-I[0]))).astype(np.float32)]
    if op == 'Softmax':
        assert A.get('axis', -1) in (-1, I[0].ndim - 1)
        return [_softmax(np.ascontiguousarray(I[0], np.float32))]
    if op == 'Reshape':
        sh = [int(v) for v in I[1]]
        sh = [I[0].shape[i] if (v == 0 and not A.get('allowzero', 0)) else v for i, v in enumerate(sh)]
        return [I[0].reshape(sh)]
    if op == 'Transpose': return [np.transpose(I[0], A.get('perm'))]
    if op == 'Unsqueeze':
        x = I[0]
        for a in sorted(int(v) for v in np.atleast_1d(I[1])):
            x = np.expand_dims(x, a if a >= 0 else a + x.ndim + 1)
        return [x]
    if op == 'Squeeze':
        return [np.squeeze(I[0], axis=tuple(int(v) for v in np.atleast_1d(I[1]))) if len(I) > 1 and I[1] is not None
                else np.squeeze(I[0])]
    if op == 'Concat': return [np.concatenate(I, axis=A['axis'])]
    if op == 'Cast': return [I[0].astype(_DT[A['to']], copy=False)]
    if op == 'Slice':
        x = I[0]
        st, en = I[1], I[2]
        ax = I[3] if len(I) > 3 and I[3] is not None else range(len(st))
        sp = I[4] if len(I) > 4 and I[4] is not None else [1] * len(st)
        sl = [slice(None)] * x.ndim
        for s, e, a, p in zip(st, en, ax, sp):
            a, s, e, p = int(a), int(s), int(e), int(p)
            n = x.shape[a]
            assert p > 0
            s = max(0, min(n, s + n if s < 0 else s))
            e = max(0, min(n, e + n if e < 0 else e))
            sl[a] = slice(s, e, p)
        return [x[tuple(sl)]]
    if op == 'Split':
        ax = A.get('axis', 0)
        if len(I) > 1 and I[1] is not None:
            idx = np.cumsum(I[1])[:-1]
        else:
            n = A['num_outputs']
            idx = [I[0].shape[ax] // n * k for k in range(1, n)]
        return list(np.split(I[0], idx, axis=ax))
    if op == 'Expand': return [I[0] * np.ones(tuple(int(v) for v in I[1]), I[0].dtype)]
    if op == 'ReduceL2':
        axes = tuple(A['axes']) if 'axes' in A else (tuple(int(v) for v in I[1]) if len(I) > 1 else None)
        return [np.sqrt((I[0] ** 2).sum(axis=axes, keepdims=bool(A.get('keepdims', 1))))]
    if op == 'Clip':
        lo = I[1] if len(I) > 1 and I[1] is not None else None
        hi = I[2] if len(I) > 2 and I[2] is not None else None
        return [np.clip(I[0], lo, hi)]
    if op == 'Conv':
        return [_conv(I[0], I[1], I[2] if len(I) > 2 else None, A.get('strides', (1, 1)), A.get('pads', (0, 0, 0, 0)))]
    if op == 'BatchNormalization':
        x, s, b, m, v = I
        sh = (1, -1) + (1,) * (x.ndim - 2)
        return [((x - m.reshape(sh)) / np.sqrt(v.reshape(sh) + A.get('epsilon', 1e-5)) * s.reshape(sh)
                 + b.reshape(sh)).astype(x.dtype)]
    raise NotImplementedError(op)


_M = None


def _model():
    global _M
    if _M is None:
        g = json.load(open(os.path.join(HERE, 'models', 'beatthis_small0.json')))
        z = np.load(os.path.join(HERE, 'models', 'beatthis_small0.npz'))
        _M = (g, {k: z[k] for k in z.files})
    return _M


# ---- fused element-wise chains -------------------------------------------------------------------------------------
# Runs of element-wise steps whose in-between results are used only by the next step are done in one pass over memory,
# in float32, with the same operations in the same order as the separate steps (no fast-math), so the values match.
# Shapes and layouts are checked at run time; anything unexpected runs the original steps.
@njit(cache=True, error_model='numpy')
def _k_gelu(x, c, one, h, out):
    # Div(x, c) -> Erf -> Add(., one) -> Mul(x, .) -> Mul(., h)
    for i in range(x.size):
        v = x[i]
        out[i] = (v * (_erf1(v / c) + one)) * h


@njit(cache=True, error_model='numpy')
def _k_norm(x, d, s, g, out):
    # Div(x, Expand(d)) -> Mul(., s) -> Mul(., g): x (rows, n), d (rows,), g (n,)
    r, n = x.shape
    for i in range(r):
        di = d[i]
        for j in range(n):
            out[i, j] = ((x[i, j] / di) * s) * g[j]


@njit(cache=True, error_model='numpy')
def _k_rot(x, cs, s, y, out):
    # Mul(x, cs) -> Mul(., s) -> Add(., y): x, y, out (rows, n), cs (n,)
    r, n = x.shape
    for i in range(r):
        for j in range(n):
            out[i, j] = ((x[i, j] * cs[j]) * s) + y[i, j]


@njit(cache=True, error_model='numpy')
def _k_badd(b, x, y, out):
    # Add(b, x) -> Add(., y): b (n,), x, y, out (rows, n)
    r, n = x.shape
    for i in range(r):
        for j in range(n):
            out[i, j] = (b[j] + x[i, j]) + y[i, j]


def _f32c(a):
    return a.dtype == np.float32 and a.flags.c_contiguous


def _run_fused(kind, I):
    """I: the chain's outside inputs. Returns the result, or None to fall back to the separate steps."""
    if kind == 'gelu':
        x, c, one, h = I
        if not _f32c(x) or c.size != 1 or one.size != 1 or h.size != 1:
            return None
        out = np.empty_like(x)
        _k_gelu(x.reshape(-1), np.float32(c), np.float32(one), np.float32(h), out.reshape(-1))
        return out
    if kind == 'norm':
        x, d, shp, s, g = I
        x = np.ascontiguousarray(x)                 # a transposed view here: one copy still beats three passes
        if (not _f32c(x) or tuple(int(v) for v in shp) != x.shape or d.shape != x.shape[:-1] + (1,) or s.size != 1
                or g.shape != (x.shape[-1],) or d.dtype != np.float32 or g.dtype != np.float32):
            return None
        out = np.empty_like(x)
        _k_norm(x.reshape(-1, x.shape[-1]), np.ascontiguousarray(d).reshape(-1), np.float32(s), g,
                out.reshape(-1, x.shape[-1]))
        return out
    if kind == 'rot':
        x, cs, s, y = I
        x = np.ascontiguousarray(x)
        y = np.ascontiguousarray(y)
        if (not _f32c(x) or not _f32c(y) or x.shape != y.shape or cs.dtype != np.float32 or s.size != 1
                or cs.ndim > x.ndim or x.shape[x.ndim - cs.ndim:] != cs.shape):
            return None
        out = np.empty_like(x)
        n = cs.size
        _k_rot(x.reshape(-1, n), np.ascontiguousarray(cs).reshape(-1), np.float32(s), y.reshape(-1, n), out.reshape(-1, n))
        return out
    if kind == 'badd':
        b, x, y = I
        if not _f32c(x) or not _f32c(y) or x.shape != y.shape or b.dtype != np.float32 or b.ndim != 1 or b.shape[0] != x.shape[-1]:
            return None
        out = np.empty_like(x)
        n = b.shape[0]
        _k_badd(b, x.reshape(-1, n), y.reshape(-1, n), out.reshape(-1, n))
        return out
    if kind == 'attn':
        # softmax(a @ b) @ v one head at a time: the same matrix products (numpy's stacked matmul makes the same call per
        # head) and the same row softmax, but the 500 x 500 score matrix of one head (1 MB) stays in cache instead of
        # all heads' scores (up to 32 MB) going out to memory and back three times
        a, b, v = I
        if (a.ndim < 3 or a.ndim != b.ndim or a.ndim != v.ndim or a.shape[:-2] != b.shape[:-2] or a.shape[:-2] != v.shape[:-2]
                or a.shape[-1] != b.shape[-2] or b.shape[-1] != v.shape[-2]
                or a.dtype != np.float32 or b.dtype != np.float32 or v.dtype != np.float32):
            return None
        out = np.empty(a.shape[:-1] + (v.shape[-1],), np.float32)
        S = np.empty((a.shape[-2], b.shape[-1]), np.float32)
        for idx in np.ndindex(a.shape[:-2]):
            np.matmul(a[idx], b[idx], out=S)
            _softmax_rows(S)
            np.matmul(S, v[idx], out=out[idx])
        return out
    return None


def _fuse(steps, consts, nuses):
    """Find the chains above in the step list. Returns {index of a chain's last step: (kind, outside inputs, chain steps)}."""
    by_out = {}
    for k, (op, A, ins, o) in enumerate(steps):
        for s in o:
            by_out[s] = k

    def single(s):
        return nuses.get(s, 0) == 1

    def other(ins, s):
        return ins[1] if ins[0] == s else ins[0]

    def scalar(s):
        return s in consts and consts[s].size == 1

    found = {}
    used = set()
    users = {}
    for k, (op, A, ins, o) in enumerate(steps):
        for s in ins:
            if s is not None:
                users.setdefault(s, []).append(k)

    def nxt(k):
        o = steps[k][3][0]
        u = users.get(o, [])
        return u[0] if len(u) == 1 and single(o) else None

    for k, (op, A, ins, o) in enumerate(steps):
        if k in used:
            continue
        try:
            if op == 'Div' and scalar(ins[1]):                                            # GELU
                k1 = nxt(k); k2 = nxt(k1); k3 = nxt(k2); k4 = nxt(k3)
                st = [steps[j] for j in (k1, k2, k3, k4)]
                x = ins[0]
                if ([t[0] for t in st] == ['Erf', 'Add', 'Mul', 'Mul'] and scalar(other(st[1][2], st[0][3][0]))
                        and other(st[2][2], st[1][3][0]) == x and scalar(other(st[3][2], st[2][3][0]))):
                    found[k4] = ('gelu', [x, ins[1], other(st[1][2], st[0][3][0]), other(st[3][2], st[2][3][0])],
                                 [k, k1, k2, k3, k4])
                    used.update([k, k1, k2, k3, k4])
                    continue
            if op == 'Expand':                                                            # norm after the L2 norm
                k1 = nxt(k); k2 = nxt(k1); k3 = nxt(k2)
                st = [steps[j] for j in (k1, k2, k3)]
                if ([t[0] for t in st] == ['Div', 'Mul', 'Mul'] and st[0][2][1] == o[0] and ins[1] in consts
                        and scalar(other(st[1][2], st[0][3][0])) and other(st[2][2], st[1][3][0]) in consts):
                    found[k3] = ('norm', [st[0][2][0], ins[0], ins[1], other(st[1][2], st[0][3][0]),
                                          other(st[2][2], st[1][3][0])], [k, k1, k2, k3])
                    used.update([k, k1, k2, k3])
                    continue
            if op == 'Mul' and ins[1] in consts and ins[0] not in consts and not scalar(ins[1]):   # rotary half
                k1 = nxt(k); k2 = nxt(k1)
                st = [steps[j] for j in (k1, k2)]
                if ([t[0] for t in st] == ['Mul', 'Add'] and scalar(other(st[0][2], o[0]))
                        and other(st[1][2], st[0][3][0]) not in consts):
                    found[k2] = ('rot', [ins[0], ins[1], other(st[0][2], o[0]), other(st[1][2], st[0][3][0])], [k, k1, k2])
                    used.update([k, k1, k2])
                    continue
            if op == 'MatMul' and ins[0] not in consts and ins[1] not in consts:            # attention
                k1 = nxt(k); k2 = nxt(k1)
                if (steps[k1][0] == 'Softmax' and steps[k1][1].get('axis', -1) == -1 and steps[k2][0] == 'MatMul'
                        and steps[k2][2][0] == steps[k1][3][0] and steps[k2][2][1] not in consts):
                    found[k2] = ('attn', [ins[0], ins[1], steps[k2][2][1]], [k, k1, k2])
                    used.update([k, k1, k2])
                    continue
            if op == 'Add' and ins[0] in consts and ins[1] not in consts and consts[ins[0]].ndim == 1:   # bias + residual
                k1 = nxt(k)
                if steps[k1][0] == 'Add' and other(steps[k1][2], o[0]) not in consts:
                    found[k1] = ('badd', [ins[0], ins[1], other(steps[k1][2], o[0])], [k, k1])
                    used.update([k, k1])
                    continue
        except (TypeError, IndexError):
            pass
    return found


_ELT = {'Add': np.add, 'Mul': np.multiply, 'Div': np.divide}
_P = None


def _plan():
    """The model's graph as a list of steps over numbered slots, with the slots each step is the last reader of, so
    intermediate arrays are freed as soon as they are used up and can be overwritten in place (less memory traffic)."""
    global _P
    if _P is None:
        g, C = _model()
        names = {}

        def slot(n):
            return names.setdefault(n, len(names))
        consts = {slot(k): v for k, v in C.items()}
        inp = slot(g['input'])
        steps = [(op, A, [slot(i) if i else None for i in ins], [slot(o) for o in outs]) for op, A, ins, outs in g['plan']]
        outs = [slot(o) for o in g['outputs']]
        nuses = {}
        for _, _, ins, _ in steps:
            for s in ins:
                if s is not None:
                    nuses[s] = nuses.get(s, 0) + 1
        for s in outs:
            nuses[s] = nuses.get(s, 0) + 1
        found = _fuse(steps, consts, nuses)
        skip = {j for f in found.values() for j in f[2][:-1]}
        new = []
        for k, st in enumerate(steps):
            if k in skip:
                continue
            if k in found:
                kind, ext, chain = found[k]
                new.append(('Fused', dict(kind=kind, steps=[steps[j] for j in chain]), ext, st[3]))
            else:
                new.append(st)
        steps = new
        last = {}
        for k, (_, _, ins, _) in enumerate(steps):
            for s in ins:
                if s is not None and s not in consts:
                    last[s] = k
        free = [[] for _ in steps]
        for s, k in last.items():
            if s not in outs:
                free[k].append(s)
        _P = (len(names), consts, inp, steps, free, outs)
    return _P


def _sole(a, refs):
    """a is a float32 array that owns its memory and nothing else (no view, no other slot) refers to it"""
    return a.dtype == np.float32 and a.flags.owndata and a.flags.c_contiguous and sys.getrefcount(a) <= refs


def network(spect):
    """spect: (500, 128) float32 log-mel frames -> (beat, downbeat) logits, 500 each"""
    n, consts, inp, steps, free, outs = _plan()
    V = [None] * n
    for s, v in consts.items():
        V[s] = v
    V[inp] = spect[None].astype(np.float32)
    for k, (op, A, ins, o) in enumerate(steps):
        I = [V[i] if i is not None else None for i in ins]
        dead = free[k]
        for s in dead:
            V[s] = None
        if op == 'Fused':
            r = _run_fused(A['kind'], I)
            if r is None:                                           # unexpected shapes: run the chain's own steps
                W = dict(zip(ins, I))
                for op2, A2, ins2, o2 in A['steps']:
                    for s2, v2 in zip(o2, _op(op2, A2, [W[i] if i is not None else None for i in ins2])):
                        W[s2] = v2
                r = W[o[0]]
            r = [r]
        elif op in _ELT and ins[0] in dead and ins[1] != ins[0] and _sole(I[0], 3) \
                and np.broadcast_shapes(I[0].shape, I[1].shape) == I[0].shape and np.result_type(I[0], I[1]) == np.float32:
            r = [_ELT[op](I[0], I[1], out=I[0])]                   # same arithmetic, written over a used-up input
        elif op == 'Softmax':
            x = I[0]
            assert A.get('axis', -1) in (-1, x.ndim - 1)
            ip = ins[0] in dead and _sole(x, 4)                   # refs: I, x, the argument, getrefcount's own
            r = [_softmax(x if ip else np.ascontiguousarray(x, np.float32), ip)]
        else:
            r = _op(op, A, I)
        del I
        for s, v in zip(o, r):
            V[s] = v
        r = v = None            # so the next step sees its inputs' true reference counts (in-place reuse)
    return V[outs[0]][0], V[outs[1]][0]


# ---- input features (Beat This's frontend: 22050 Hz mono, n_fft 1024, hop 441, periodic Hann, 128 Slaney-scale mel bands without area normalisation, log1p(1000x)) --
_FB = None


def _fb():
    global _FB
    if _FB is None:
        _FB = librosa.filters.mel(sr=22050, n_fft=1024, n_mels=128, fmin=30, fmax=11000, norm=None,
                                  htk=False).T.astype(np.float32)
    return _FB


_WIN = np.hanning(1025)[:-1].astype(np.float32)


def spect_slice(y, st):
    """log-mel frames st .. st+500 of y (zeros outside the track), the same values a whole-track centred STFT gives"""
    n_frames = len(y) // 441 + 1
    a = max(0, st)
    b = min(n_frames, st + FR)
    out = np.zeros((FR, 128), np.float32)
    if b <= a:
        return out
    s0 = a * 441 - 512
    s1 = (b - 1) * 441 + 512
    lp = max(0, -s0)
    rp = max(0, s1 - len(y))
    seg = y[max(0, s0):min(len(y), s1)]
    if lp or rp:
        # reflect padding at the track edges, like center=True
        full = np.pad(y, (512, 512), mode='reflect')
        seg = full[s0 + 512:s1 + 512]
    S = np.abs(librosa.stft(seg, n_fft=1024, hop_length=441, window=_WIN, center=False)) / np.float32(32.)
    m = np.log1p(1000 * (S.T @ _fb()))
    out[a - st:a - st + len(m)] = m[:b - a]
    return out


# ---- bar 1 per beat -------------------------------------------------------------------------------------------------
def phase_path(ev, cost, P=4):
    """phase per beat: beat i is a downbeat when (i - phase) % P == 0; ev[i] is the downbeat evidence of beat i;
    each change of phase costs `cost`. Returns (phases, number of changes)."""
    n = len(ev)
    S = np.zeros(P)
    back = np.zeros((n, P), np.int64)
    ar = np.arange(P)
    for i in range(n):
        e = np.where((i - ar) % P == 0, ev[i], 0.)
        b = int(np.argmax(S))
        sw = S[b] - cost
        back[i] = np.where(S >= sw, ar, b)
        S = np.maximum(S, sw) + e
    p = int(np.argmax(S))
    out = np.zeros(n, np.int64)
    for i in range(n - 1, -1, -1):
        out[i] = p
        p = back[i, p]
    return out, int((np.diff(out) != 0).sum())


def _peaks(x, have):
    """frame positions (sub-frame, parabolic) of the beat-logit peaks above 0 in heard frames"""
    i = np.where(have[1:-1] & (x[1:-1] > 0) & (x[1:-1] >= x[:-2]) & (x[1:-1] > x[2:]))[0] + 1
    a, b, c = x[i - 1], x[i], x[i + 1]
    den = a - 2 * b + c
    return i + np.where(den < 0, .5 * (a - c) / np.where(den < 0, den, -1), 0)


def _grid_fit1(bl, have, ibi0, span=.006):
    """One constant-tempo beat grid (time of beat 0, seconds per beat) through the network's beat peaks in the heard
    slices, or None. librosa's tempo is close but often off by 0.1-0.7% (it settles on round BPMs such as 126.19 for a
    126.0 track), which over a track slides its beats a beat or more. Search tempos within +-0.6% of librosa's for the
    one whose grid the network's peaks, from all heard slices together, line up with best (a weighted Rayleigh
    periodogram); its phase puts the grid on the network's beats. Within that range the beat count across a 60 s gap
    is unambiguous to about +-0.4%; the peaks inside each 10 s slice settle the rest."""
    f = _peaks(bl, have)
    if len(f) < 16:
        return None, 0.
    t = f / 50.
    w = 1 / (1 + np.exp(-bl[np.round(f).astype(int)]))
    cand = ibi0 * (1 + np.linspace(-span, span, 481))
    Z = (w[None, :] * np.exp(2j * np.pi * t[None, :] / cand[:, None])).sum(1) / w.sum()
    i = int(np.argmax(np.abs(Z)))
    ibi = float(cand[i])
    a0 = float(np.angle(Z[i]) / (2 * np.pi) * ibi) % ibi   # beat 0 = the first beat at or after 0 s
    return (a0, ibi), float(np.abs(Z[i]))



RATIOS = (3 / 2, 2 / 3, 5 / 4, 4 / 5, 4 / 3, 3 / 4)   # tempo mix-ups of librosa's tracker to try when nothing fits near it


def grid_fit(bl, have, ibi0, span=.006):
    """The beat grid near librosa's tempo (see _grid_fit1), or None if the network's peaks do not sit on one grid there.
    22 Dec 2026: librosa sometimes locks onto 2/3 or 4/5 of the tempo (84 BPM for a 126 track, 99 for a 124 one); the
    search near it then finds nothing and its wrong tempo was kept. Its tempo times 3/2, 2/3, 5/4, 4/5, 4/3 and 3/4 is
    now tried too, and the best grid is kept if the peaks clearly sit on it. Tracks that fit near librosa's tempo are
    unchanged."""
    g, z = _grid_fit1(bl, have, ibi0, span)
    if z < .5:
        g, z = max((_grid_fit1(bl, have, ibi0 / r, span) for r in RATIOS), key=lambda x: x[1])
    return g if z >= .5 else None

def downbeats(y, bt, ibi0=None):
    """y: 22050 Hz mono audio; bt: beat times (s) from the librosa tracker, ibi0 its seconds per beat. Returns (phase, bt, grid):
    phase = the bar-1 phase of every beat (beat i starts a bar when (i - phase[i]) % 4 == 0), or None if no slice heard
    a clear downbeat (then the caller keeps its own guess); bt = the beat times used; grid = (time of beat 0, seconds
    per beat) fitted to the network's beats, or None if the slices heard too few (then bt is librosa's, unchanged).

    Fixes of 19 Dec 2026 (phrase marks a beat or two off):
    - librosa's tempo is often a little off (Hella: 126.19 BPM for a 126.0 track) and its tracker locks to it, so its
      beats, and the bars laid every 4 beats at that tempo, slide against the music: most of a beat over 4 minutes.
      Its beats also sit 20-100 ms off the network's, so the downbeat window missed the peaks and slices came out
      "unsure". The network's own beats in the heard slices now set the tempo and the grid (grid_fit).
    - a slice counted as sure only if its best phase beat the next by .15 in absolute probability. Where small0 hears
      downbeats only faintly (.2-.5) slices that clearly disagreed were "unsure", no bisection ran, and the Viterbi
      (cost 4 in summed probability) kept one phase for the whole track. A clear relative lead now counts too, and
      the evidence is scaled so a typical heard downbeat counts 1."""
    bt = np.asarray(bt, float).copy()
    n = len(y) // 441 + 1
    d = np.full(n, -50., np.float32)
    bl = np.full(n, -50., np.float32)
    have = np.zeros(n, bool)
    span = {}

    def listen(st):
        st = int(max(-BORDER, min(st, n - FR + BORDER)))
        ob, od = network(spect_slice(y, st))
        a = max(0, st) + (BORDER if st > 0 else 0)
        b = min(n, st + FR) - (BORDER if st + FR < n else 0)
        d[a:b] = od[a - st:b - st]
        bl[a:b] = ob[a - st:b - st]
        have[a:b] = True
        return a, b

    def bfr():
        return np.clip(np.round(bt * 50).astype(int), 0, n - 1)

    def ev_of(bf):
        return 1 / (1 + np.exp(-np.array([d[max(0, f - 2):f + 3].max() for f in bf])))

    def phase_of(st):
        a, b = span[st]
        bf = bfr()
        idx = np.where((bf >= a) & (bf < b))[0]
        if len(idx) < 8:
            return None
        p = ev_of(bf[idx])
        sc = np.array([p[(idx - k) % 4 == 0].mean() if ((idx - k) % 4 == 0).any() else 0 for k in range(4)])
        o = np.sort(sc)
        return int(np.argmax(sc)) if o[-1] - o[-2] > max(.05, min(CONF, REL * o[-1])) else None

    starts = sorted(set(list(range(0, max(1, n - FR), EVERY)) + [max(0, n - FR)]))
    for st in starts:
        span[st] = listen(st)

    # the beat grid from the network's own beats (see grid_fit); librosa's only if the slices heard too few
    if ibi0 is None and len(bt) > 1:
        ibi0 = float(np.polyfit(np.arange(len(bt)), bt, 1)[0])
    g = grid_fit(bl, have, ibi0) if ibi0 else None
    if g is not None:
        a0, ibi = g
        k0 = int(np.ceil(-a0 / ibi - 1e-6))
        k1 = int(np.floor((len(y) / 22050 - a0) / ibi))
        bt = a0 + ibi * np.arange(k0, k1 + 1)

    ph = {st: phase_of(st) for st in starts}

    def bisect(a, b):
        if b - a <= FR:
            return
        m = (a + b) // 2
        span[m] = listen(m)
        ph[m] = phase_of(m)
        if ph[m] is None:
            bisect(a, m)
            bisect(m, b)
            return
        if ph[m] != ph[a]:
            bisect(a, m)
        if ph[m] != ph[b]:
            bisect(m, b)

    ks = [k for k in sorted(ph) if ph[k] is not None]
    if not ks:
        return None, bt, g
    for a, b in zip(ks, ks[1:]):
        if ph[a] != ph[b]:
            bisect(a, b)
    ks = [k for k in sorted(ph) if ph[k] is not None]
    for a, b in zip(ks, ks[1:]):                       # listen to the whole last gap around each change
        if ph[a] != ph[b] and b - a > FR:
            st = a + FR - 2 * BORDER
            while st < b:
                listen(st)
                st += FR - 2 * BORDER
    bf = bfr()
    p = ev_of(bf)
    p[~have[bf]] = 0
    heard = p[have[bf]]
    ref = np.percentile(heard, 90) if len(heard) else 1.
    p = np.minimum(p / max(ref, .05), 1.5)             # a typical heard downbeat counts 1 against COST
    ph, _ = phase_path(p, COST)
    # 22 Dec 2026: a tempo about 1 BPM off (slices a minute apart can't tell 125 from 126: one beat more per minute lines
    # up the same) makes bar 1 drift, and the path moves it one beat at a time, always the same way, every minute or so
    # (short bars in the app). Then try the tempo +-1 and +-2 BPM and keep one under which bar 1 moves at most once.
    sh = [int((ph[i + 1] - ph[i]) % 4) for i in np.where(np.diff(ph) != 0)[0]]
    if g is not None and len(sh) >= 2 and (all(v == 1 for v in sh) or all(v == 3 for v in sh)):
        best = None
        for dk in (-2, -1, 1, 2):
            g2, z2 = _grid_fit1(bl, have, 60 / (60 / g[1] + dk), .002)
            if g2 is None or z2 < .5:
                continue
            a0, ib = g2
            bt2 = a0 + ib * np.arange(int(np.ceil(-a0 / ib - 1e-6)), int(np.floor((len(y) / 22050 - a0) / ib)) + 1)
            bf2 = np.clip(np.round(bt2 * 50).astype(int), 0, n - 1)
            p2 = ev_of(bf2)
            p2[~have[bf2]] = 0
            h2 = p2[have[bf2]]
            p2 = np.minimum(p2 / max(np.percentile(h2, 90) if len(h2) else 1., .05), 1.5)
            ph2, n2 = phase_path(p2, COST)
            if n2 <= 1 and (best is None or n2 < best[0]):
                best = (n2, g2, bt2, ph2)
        if best is not None:
            _, g, bt, ph = best
    return ph, bt, g


def downbeat_phases(y, bt):
    """bar-1 phase per beat of the returned grid only (see downbeats)"""
    return downbeats(y, bt)[0]
