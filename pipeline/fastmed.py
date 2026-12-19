"""Exact running median (same output as scipy.ndimage.median_filter, mode='reflect') along the last axis."""
import numpy as np, numba

@numba.njit(cache=True, nogil=True)
def _medrows(X, k, out):
    h = k // 2
    n = X.shape[1]
    buf = np.empty(n + 2 * h, X.dtype)
    win = np.empty(k, X.dtype)
    for r in range(X.shape[0]):
        row = X[r]
        # scipy 'reflect': (d c b a | a b c d | d c b a)
        for i in range(n):
            buf[h + i] = row[i]
        for i in range(h):
            buf[h - 1 - i] = row[min(i, n - 1)]
            buf[h + n + i] = row[max(n - 1 - i, 0)]
        for i in range(k):
            win[i] = buf[i]
        win.sort()
        out[r, 0] = win[h]
        for i in range(1, n):
            old = buf[i - 1]; new = buf[i - 1 + k]
            # find old (any equal value is fine)
            lo = 0; hi = k - 1
            while lo < hi:
                m = (lo + hi) // 2
                if win[m] < old: lo = m + 1
                else: hi = m
            p = lo
            # insert new keeping order, removing position p
            if new >= old:
                while p + 1 < k and win[p + 1] < new:
                    win[p] = win[p + 1]; p += 1
            else:
                while p > 0 and win[p - 1] > new:
                    win[p] = win[p - 1]; p -= 1
            win[p] = new
            out[r, i] = win[h]
    return out

def median_last(X, k=31):
    X = np.ascontiguousarray(X)
    return _medrows(X, k, np.empty_like(X))

def hpss_filters(S, k=31):
    """harm = median over time (axis 1), perc = median over frequency (axis 0); both exact."""
    # same memory layout as scipy's output (np.empty_like(S)), so later sums reduce in the same order
    harm = np.empty_like(S); harm[...] = median_last(S, k)
    perc = np.empty_like(S); perc[...] = median_last(np.ascontiguousarray(S.T), k).T
    return harm, perc

@numba.njit(cache=True, nogil=True, error_model="numpy")   # no divide-by-zero check (all divisors are > 0 here): lets the loop vectorise
def _masks(h, p, m1, m2, me, tiny):
    one = np.float32(1.0); half = np.float32(0.5); two = np.float32(2.0)
    for i in range(h.shape[0]):
        a = h[i]; b = p[i]
        # margin 1, split zeros (librosa.util.softmask(harm, perc, power=2, split_zeros=True))
        z = a if a > b else b
        if z < tiny:
            m1[i] = half
        else:
            x = a / z; y = b / z; x = x * x; y = y * y; m1[i] = x / (x + y)
        # margin 2 (softmask(harm, perc * 2, power=2, split_zeros=False))
        b2 = b * two
        z = a if a > b2 else b2
        if z < tiny:
            m2[i] = np.float32(0.0)
        else:
            x = a / z; y = b2 / z; x = x * x; y = y * y; m2[i] = x / (x + y)
        # energy: on power spectrogram medians (harm^2, perc^2), split zeros
        a2 = a * a; bb = b * b
        z = a2 if a2 > bb else bb
        if z < tiny:
            me[i] = half
        else:
            x = a2 / z; y = bb / z; x = x * x; y = y * y; me[i] = x / (x + y)

def hpss_masks(harm, perc):
    """The three soft masks the pipeline needs, in one pass, bit-identical to librosa.util.softmask
    (float32 arithmetic in the same order); same memory layout as harm."""
    assert harm.dtype == np.float32 and harm.flags.f_contiguous and perc.flags.f_contiguous
    m1 = np.empty_like(harm); m2 = np.empty_like(harm); me = np.empty_like(harm)
    f = lambda a: a.T.reshape(-1)
    _masks(f(harm), f(perc), f(m1), f(m2), f(me), np.float32(np.finfo(np.float32).tiny))
    return m1, m2, me
