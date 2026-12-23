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
def install():
    CQ.__dict__['__cqt_response'] = _cqt_response
