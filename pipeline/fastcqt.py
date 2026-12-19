"""librosa's CQT multiplies a sparse filter basis by each octave's STFT. scipy first copies the STFT into C order
(a slow transposed copy, ~0.5 s per track). This does the same products, in the same order, reading the STFT as it is."""
import numpy as np
from numba import njit
import librosa.core.constantq as CQ
from librosa.core.spectrum import stft

@njit(cache=True)
def _csr_dot_f(data, indices, indptr, D, out):
    # out[i, j] = sum over the row's stored k (in stored order) of data * D[k, j]; same as scipy csr_matvecs
    nr = indptr.shape[0] - 1; nf = D.shape[1]
    for j in range(nf):
        for i in range(nr):
            acc = out[i, j]
            for p in range(indptr[i], indptr[i + 1]):
                acc += data[p] * D[indices[p], j]
            out[i, j] = acc

def _cqt_response(y, n_fft, hop_length, fft_basis, mode, window="ones", phase=True, dtype=None):
    D = stft(y, n_fft=n_fft, hop_length=hop_length, window=window, pad_mode=mode, dtype=dtype)
    if not phase:
        D = np.abs(D)
    if D.ndim != 2:
        return _orig(y, n_fft, hop_length, fft_basis, mode, window, phase, dtype)
    B = fft_basis.tocsr()
    out = np.zeros((B.shape[0], D.shape[1]), dtype=np.result_type(B.dtype, D.dtype), order='F')
    _csr_dot_f(B.data, B.indices, B.indptr, D, out)
    return out.astype(D.dtype, copy=False)

_orig = CQ.__dict__['__cqt_response']



# The CQT filter bank depends only on its parameters, and the same ones recur on every track (always for the 600-bin
# tuning CQT; for the others whenever two tracks share a tuning), so each worker keeps the banks it has built.
# vqt() rescales the bank it gets in place, so every caller gets its own copy.
_filters_orig = CQ.__dict__['__vqt_filter_fft']
_FCACHE = {}


def _vqt_filter_fft(sr, freqs, filter_scale, norm, sparsity, hop_length=None, window='hann', gamma=0.0,
                    dtype=np.complex64, alpha=None):
    try:
        key = (float(sr), np.asarray(freqs).tobytes(), filter_scale, norm, sparsity, hop_length, window, gamma,
               np.dtype(dtype).str, None if alpha is None else np.asarray(alpha).tobytes())
        hash(key)
    except TypeError:
        key = None
    if key is not None and key in _FCACHE:
        b, n_fft, lengths = _FCACHE[key]
        return b.copy(), n_fft, lengths.copy()
    b, n_fft, lengths = _filters_orig(sr, freqs, filter_scale, norm, sparsity, hop_length=hop_length, window=window,
                                      gamma=gamma, dtype=dtype, alpha=alpha)
    if key is not None:
        if len(_FCACHE) > 64:
            _FCACHE.clear()
        _FCACHE[key] = (b.copy(), n_fft, np.array(lengths, copy=True))
    return b, n_fft, lengths


def install():
    CQ.__dict__['__cqt_response'] = _cqt_response
    CQ.__dict__['__vqt_filter_fft'] = _vqt_filter_fft
