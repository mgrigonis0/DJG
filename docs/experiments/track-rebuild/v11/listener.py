"""Our own note listener: for all 88 keys, 86 times a second, how likely a note starts there and how likely one is sounding.
Two networks from different stages of the training answer together, which gives fewer wrong octaves than either alone.
Learned from zero on generated music only (code in listener/). Input: mono sound at 22050 Hz."""
import os
import numpy as np
import librosa
import onnxruntime as ort

RATE, HOP, WINDOWS = 22050, 256, (8192, 2048, 768)      # three looks at the same sound: the long one is sharp in pitch, the short one in time
LOWEST, BINS = 27.5 * 2 ** (-13 / 36), 348              # three steps per key
CHUNK, EDGE = 1024, 128                                 # frames heard at once, and frames at each side that are only context


def _bands(n):
    f = LOWEST * 2 ** (np.arange(-1, BINS + 1) / 36); k = np.arange(n // 2 + 1) * RATE / n; w = RATE / n; out = np.zeros((BINS, n // 2 + 1), np.float32)
    for i in range(BINS):
        a, c, b = f[i], f[i + 1], f[i + 2]; a, b = min(a, c - w), max(b, c + w); out[i] = np.clip(np.minimum((k - a) / (c - a), (b - k) / (b - c)), 0, 1)
    return out


BANDS = [_bands(n) for n in WINDOWS]


def picture(y):
    """loudness per band over time, 0.4 dB steps"""
    X = np.stack([10 * np.log10(B @ (abs(librosa.stft(y, n_fft=n, hop_length=HOP, window='hann')) ** 2 / (n * n / 4 * .375)) + 1e-12) for n, B in zip(WINDOWS, BANDS)])
    return np.clip((X - np.percentile(X[1].max(0), 99) + 80) / .4, 0, 255).astype(np.uint8)


HERE = os.path.dirname(os.path.abspath(__file__))
NETS = (('listener_1.onnx', .3), ('listener_2.onnx', .7))


def listen(y):
    """note sounding, note starting: both frames x 88 keys, 0 to 1"""
    X = picture(np.asarray(y, np.float32)); T = X.shape[2]; o = ort.SessionOptions(); n = os.environ.get('OMP_NUM_THREADS'); o.intra_op_num_threads = int(n) if n else 0
    out = np.zeros((2, 88, T), np.float32); step = CHUNK - 2 * EDGE
    for name, share in NETS:
        s = ort.InferenceSession(os.path.join(HERE, 'models', name), o, providers=['CPUExecutionProvider'])
        for i in range(0, T, step):
            a = i - EDGE; piece = np.zeros((3, BINS, CHUNK), np.float32); u, v = max(0, a), min(T, a + CHUNK); piece[:, :, u - a:v - a] = X[:, :, u:v]
            r = s.run(None, {'x': piece[None]})[0][0]; m = min(step, T - i); out[:, :, i:i + m] += share * r[:, :, EDGE:EDGE + m]
    return out[1].T, out[0].T
