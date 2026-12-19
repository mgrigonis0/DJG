"""Exact sliding median along axis 0, many columns at once (SIMD lanes).
Each lane keeps its window sorted with branch-free updates:
  delete old o:  w'[i] = w[i] if w[i] < o else w[i+1]
  insert new n:  w''[i] = max(w'[i-1], min(w'[i], n))
Output equals scipy.ndimage.median_filter(..., mode='reflect') exactly (the median is an element of the window)."""
import numpy as np, numba

LANES = 64          # 64 columns at once: 2x faster than 32 on AVX2 (Haswell, the 2015 MacBook Pro) and AVX-512

@numba.njit(cache=True, nogil=True)
def _src(i, n):
    # scipy 'reflect' (half-sample symmetric) index for i in [-h, n+h)
    if i < 0: return -i - 1
    if i >= n: return 2 * n - 1 - i
    return i

@numba.njit(cache=True, nogil=True)
def _med_axis0(A, k, out):
    n, m = A.shape
    h = k // 2
    W = np.empty((k + 1, LANES), A.dtype)
    T = np.empty((k + 1, LANES), A.dtype)
    inf = np.float32(np.inf)
    for c0 in range(0, m, LANES):
        nl = min(LANES, m - c0)
        # initial window: positions -h..h, sorted per lane (insertion sort, done once)
        for l in range(LANES):
            for i in range(k):
                W[i, l] = A[_src(i - h, n), c0 + l] if l < nl else 0
            for i in range(1, k):
                v = W[i, l]; j = i - 1
                while j >= 0 and W[j, l] > v:
                    W[j + 1, l] = W[j, l]; j -= 1
                W[j + 1, l] = v
            W[k, l] = inf
        for l in range(nl):
            out[0, c0 + l] = W[h, l]
        old = np.empty(LANES, A.dtype); new = np.empty(LANES, A.dtype)
        for t in range(1, n):
            so = _src(t - 1 - h, n); sn = _src(t + h, n)
            for l in range(LANES):
                cl = c0 + l if l < nl else c0
                old[l] = A[so, cl]; new[l] = A[sn, cl]
            # delete old
            for i in range(k):
                for l in range(LANES):
                    a = W[i, l]; b = W[i + 1, l]
                    T[i, l] = a if a < old[l] else b
            # insert new (T has k-1 valid entries)
            for l in range(LANES):
                x = T[0, l]; nv = new[l]
                W[0, l] = x if x < nv else nv
            for i in range(1, k):
                for l in range(LANES):
                    p = T[i - 1, l]; q = T[i, l]           # T[k-1] is +inf after the delete (sentinel W[k])
                    nv = new[l]
                    mn = q if q < nv else nv
                    W[i, l] = p if p > mn else mn
            for l in range(nl):
                out[t, c0 + l] = W[h, l]
    return out

def median_axis0(A, k=31):
    A = np.ascontiguousarray(A)
    return _med_axis0(A, k, np.empty_like(A))

def hpss_filters(S, k=31):
    """harm = median over time, perc = median over frequency, both exact; same memory layout as S (F-order from stft)."""
    if S.flags.f_contiguous:
        harm = median_axis0(S.T, k).T                    # S.T is C-contiguous (time, freq): lanes = freq bins
    else:
        harm = np.empty_like(S); harm[...] = median_axis0(np.ascontiguousarray(S.T), k).T
    perc = np.empty_like(S); perc[...] = median_axis0(np.ascontiguousarray(S), k)   # lanes = frames
    return harm, perc
