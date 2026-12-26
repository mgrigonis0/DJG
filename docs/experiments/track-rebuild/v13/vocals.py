"""Where somebody sings or speaks, and on which pitch where it holds still. Our own voice listener (voice_listener.onnx), learned only from
CC0 speech recordings turned into singing over generated music. Nothing is written down where it is not sure."""
import os
import numpy as np
import onnxruntime as ort
import librosa
from listener import picture, RATE, BINS
from settle import settled

CHUNK, EDGE = 1536, 256                 # pictures heard at once, and at each side only as context
FPS = RATE / 512                        # the answers come 43 times a second
BAR, STAY, SHORTEST = .7, .4, .12       # sure enough to start a vocal, enough to go on with it, shortest vocal in seconds
KEY = .5                                # sure enough of the key it is on
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def hear(y, rate):
    """mono sound -> how sure a voice sounds (T), and how sure it is on each of the 88 keys (88 x T)"""
    X = picture(np.asarray(librosa.resample(y, orig_sr=rate, target_sr=RATE) if rate != RATE else y, np.float32)); T = X.shape[2]; n = (T + 1) // 2
    o = ort.SessionOptions(); k = os.environ.get('OMP_NUM_THREADS'); o.intra_op_num_threads = int(k) if k else 0
    s = ort.InferenceSession(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'voice_listener.onnx'), o, providers=['CPUExecutionProvider'])
    here, keys, step = np.zeros(n, np.float32), np.zeros((88, n), np.float32), CHUNK - 2 * EDGE
    for i in range(0, T, step):
        a = i - EDGE; piece = np.zeros((3, BINS, CHUNK), np.float32); u, v = max(0, a), min(T, a + CHUNK); piece[:, :, u - a:v - a] = X[:, :, u:v]
        p, q = s.run(None, {'x': piece[None]}); m = min(step // 2, n - i // 2); here[i // 2:i // 2 + m] = p[0][EDGE // 2:EDGE // 2 + m]; keys[:, i // 2:i // 2 + m] = q[0][:, EDGE // 2:EDGE // 2 + m]
    return here, keys


def stretches(here):
    """[a, b) in answers: goes on through short dips, but only where at some point it was sure"""
    on = here > STAY; e = np.flatnonzero(np.diff(np.r_[0, on, 0])); r = []
    for a, b in zip(e[::2], e[1::2]):
        if r and a - r[-1][1] < .1 * FPS: r[-1][1] = b
        else: r.append([a, b])
    return [(a, b) for a, b in r if (here[a:b] > BAR).sum() >= SHORTEST * FPS]


def line(keys, a, b):
    """the pitch in semitones from answer to answer, between the keys too; nothing where no key is sure"""
    k = keys[:, a:b].argmax(0); t = np.arange(b - a); K = np.pad(keys[:, a:b], ((1, 1), (0, 0))); w = np.stack([K[k + d, t] for d in range(3)]); return np.where(w[1] > KEY, k + 21 + (w[2] - w[0]) / w.sum(0), np.nan)


def vocals(here, keys, tuning=0.):
    """what goes into the representation: every vocal with its start and length, and in it only the pitches that hold still"""
    out = []
    for a, b in stretches(here):
        p = line(keys, a, b); pitches = []; e = np.flatnonzero(np.diff(np.r_[0, np.isfinite(p), 0]))
        for i, j in zip(e[::2], e[1::2]):
            for u, v in settled(np.interp(np.arange(2 * (j - i)) / 2, np.arange(j - i), p[i:j])):      # it was made for 86 values a second
                m = float(np.median(p[i + u // 2:max(i + u // 2 + 1, i + v // 2)])); off = m - tuning - round(m - tuning)
                if v - u >= .12 * 2 * FPS and abs(off) < .35: k = int(round(m - tuning)); pitches.append(dict(time=round((a + i + u / 2) / FPS, 3), held=round((v - u) / 2 / FPS, 3), pitch=k, note=f'{NAMES[k % 12]}{k // 12 - 1}'))
        out.append(dict(time=round(a / FPS, 3), length=round((b - a) / FPS, 3), pitches=pitches))
    return out


def sung(q, here, keys):
    """is this note, with a start, an end and a key, the voice itself"""
    a = int(q['t'] * FPS); b = max(a + 2, int(np.ceil(q['e'] * FPS))); k = q['p'] - 21
    if not 0 <= k < 88 or a >= len(here): return False
    s = keys[max(0, k - 1):k + 2, a:b].max(0); return bool(((s > KEY) & (here[a:b] > STAY)).mean() > .5 and here[a:b].max() > BAR)
