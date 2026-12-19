"""librosa.istft (librosa 1.1) with two changes that leave every output value the same:
  - the window-sum normalisation divides in place where the window sum is non-zero (np.divide with where=) instead of
    gathering and scattering through a boolean index (that took 40% of the time);
  - the window sum itself is kept per (window, size) and reused, since both inverse STFTs of a track use the same one.
Everything else is librosa's code. Checked identical against librosa on the pipeline's calls."""
import numpy as np
import scipy.fft
import librosa
import librosa.core.spectrum as _sp
from librosa import util
from librosa.filters import get_window, window_sumsquare

_orig = _sp.istft
_overlap_add = _sp.__dict__['__overlap_add']
_WSS = {}


def _wss(window, n_frames, win_length, n_fft, hop_length, dtype):
    key = (window, n_frames, win_length, n_fft, hop_length, np.dtype(dtype).str) if isinstance(window, str) else None
    if key is not None and key in _WSS:
        return _WSS[key]
    w = window_sumsquare(window=window, n_frames=n_frames, win_length=win_length, n_fft=n_fft, hop_length=hop_length,
                         dtype=dtype)
    if key is not None:
        if len(_WSS) > 8:
            _WSS.clear()
        w.setflags(write=False)
        _WSS[key] = w
    return w


def istft(stft_matrix, *, hop_length=None, win_length=None, n_fft=None, window="hann", center=True, dtype=None,
          length=None, out=None):
    if out is not None or stft_matrix.ndim != 2:
        return _orig(stft_matrix, hop_length=hop_length, win_length=win_length, n_fft=n_fft, window=window,
                     center=center, dtype=dtype, length=length, out=out)
    if n_fft is None:
        n_fft = 2 * (stft_matrix.shape[-2] - 1)
    if win_length is None:
        win_length = n_fft
    if hop_length is None:
        hop_length = int(win_length // 4)
    ifft_window = get_window(window, win_length, fftbins=True)
    ifft_window = util.pad_center(ifft_window, size=n_fft)
    ifft_window = util.expand_to(ifft_window, ndim=stft_matrix.ndim, axes=-2)
    if length:
        padded_length = length + 2 * (n_fft // 2) if center else length
        n_frames = min(stft_matrix.shape[-1], int(np.ceil(padded_length / hop_length)))
    else:
        n_frames = stft_matrix.shape[-1]
    if dtype is None:
        dtype = util.dtype_c2r(stft_matrix.dtype)
    shape = list(stft_matrix.shape[:-2])
    expected_signal_len = n_fft + hop_length * (n_frames - 1)
    if length:
        expected_signal_len = length
    elif center:
        expected_signal_len -= 2 * (n_fft // 2)
    shape.append(expected_signal_len)
    y = np.zeros(shape, dtype=dtype)
    if center:
        start_frame = int(np.ceil((n_fft // 2) / hop_length))
        ytmp = ifft_window * scipy.fft.irfft(stft_matrix[..., :start_frame], n=n_fft, axis=-2)
        shape[-1] = n_fft + hop_length * (start_frame - 1)
        head_buffer = np.zeros(shape, dtype=dtype)
        _overlap_add(head_buffer, ytmp, hop_length)
        if y.shape[-1] < shape[-1] - n_fft // 2:
            y[..., :] = head_buffer[..., n_fft // 2: y.shape[-1] + n_fft // 2]
        else:
            y[..., : shape[-1] - n_fft // 2] = head_buffer[..., n_fft // 2:]
        offset = start_frame * hop_length - n_fft // 2
    else:
        start_frame = 0
        offset = 0
    n_columns = int(util.MAX_MEM_BLOCK // (np.prod(stft_matrix.shape[:-1]) * stft_matrix.itemsize))
    n_columns = max(n_columns, 1)
    frame = 0
    for bl_s in range(start_frame, n_frames, n_columns):
        bl_t = min(bl_s + n_columns, n_frames)
        ytmp = ifft_window * scipy.fft.irfft(stft_matrix[..., bl_s:bl_t], n=n_fft, axis=-2)
        _overlap_add(y[..., frame * hop_length + offset:], ytmp, hop_length)
        frame += bl_t - bl_s
    ifft_window_sum = _wss(window, n_frames, win_length, n_fft, hop_length, dtype)
    start = n_fft // 2 if center else 0
    ifft_window_sum = util.fix_length(ifft_window_sum[..., start:], size=y.shape[-1])
    nz = ifft_window_sum > util.tiny(ifft_window_sum)
    np.divide(y, ifft_window_sum, out=y, where=nz)
    return y


def install():
    librosa.istft = istft
    _sp.istft = istft
