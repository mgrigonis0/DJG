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
CONF = .15                   # a slice decides bar 1 only if its best phase beats the next by this much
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
        if op in _ELT and ins[0] in dead and ins[1] != ins[0] and _sole(I[0], 3) \
                and np.broadcast_shapes(I[0].shape, I[1].shape) == I[0].shape and np.result_type(I[0], I[1]) == np.float32:
            r = [_ELT[op](I[0], I[1], out=I[0])]                   # same arithmetic, written over a used-up input
        elif op == 'Softmax':
            x = I[0]
            assert A.get('axis', -1) in (-1, x.ndim - 1)
            ip = ins[0] in dead and _sole(x, 3)
            r = [_softmax(x if ip else np.ascontiguousarray(x, np.float32), ip)]
        else:
            r = _op(op, A, I)
        del I
        for s, v in zip(o, r):
            V[s] = v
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


def downbeat_phases(y, bt):
    """y: 22050 Hz mono audio; bt: beat times (s). Returns the bar-1 phase of every beat (beat i starts a bar when
    (i - phase[i]) % 4 == 0), or None if no slice heard a clear downbeat (then the caller keeps its own guess)."""
    n = len(y) // 441 + 1
    d = np.full(n, -50., np.float32)
    have = np.zeros(n, bool)
    bf = np.clip(np.round(np.asarray(bt) * 50).astype(int), 0, n - 1)

    def listen(st):
        st = int(max(-BORDER, min(st, n - FR + BORDER)))
        _, od = network(spect_slice(y, st))
        a = max(0, st) + (BORDER if st > 0 else 0)
        b = min(n, st + FR) - (BORDER if st + FR < n else 0)
        d[a:b] = od[a - st:b - st]
        have[a:b] = True
        idx = np.where((bf >= a) & (bf < b))[0]
        if len(idx) < 8:
            return None
        p = 1 / (1 + np.exp(-np.array([d[max(0, bf[i] - 2):bf[i] + 3].max() for i in idx])))
        sc = np.array([p[(idx - k) % 4 == 0].mean() if ((idx - k) % 4 == 0).any() else 0 for k in range(4)])
        o = np.sort(sc)
        return int(np.argmax(sc)) if o[-1] - o[-2] > CONF else None

    starts = sorted(set(list(range(0, max(1, n - FR), EVERY)) + [max(0, n - FR)]))
    ph = {st: listen(st) for st in starts}

    def bisect(a, b):
        if b - a <= FR:
            return
        m = (a + b) // 2
        ph[m] = listen(m)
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
        return None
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
    ev = np.array([d[max(0, f - 2):f + 3].max() if have[f] else -50. for f in bf])
    p = 1 / (1 + np.exp(-ev))
    p[~have[bf]] = 0
    return phase_path(p, COST)[0]
