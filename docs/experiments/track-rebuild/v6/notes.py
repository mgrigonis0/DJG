"""Finding notes with a trained judge: every possible start is measured (weigh.py), a small model that learned from tracks with known notes says
how likely each one is (first alone, then knowing its neighbours), and only the likely ones are written (pick.py)."""
import os, numpy as np, scipy.ndimage as nd, librosa
from weigh import weigh, FPS
from pick import pick
from holds import Curves, measure, lengths
HERE = os.path.dirname(os.path.abspath(__file__))
INT = (-36, -31, -28, -24, -19, -12, -7, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 7, 12, 19, 24, 28, 31, 36)
KEY, NAME, SURE, BASS = [float(v) for v in os.environ.get('PICK', '.45,.6,.8,.45').split(',')]


def context(t, p, P, ib):
    """what the first look says at the same moment on other keys, just before and after on this key, and in the same place of other bars"""
    fr = np.round(t * 50).astype(int); n = fr.max() + 60; A = np.zeros((n, 168), np.float32); np.maximum.at(A, (fr + 4, p + 19), P[:, 2]); W = np.maximum.reduce([np.roll(A, d, 0) for d in (-2, -1, 0, 1, 2)]); i, k = fr + 4, p + 19
    F = [P[:, 2], P[:, 1] + P[:, 2]] + [W[i, k + d] for d in INT]
    F += [W[i].sum(1), (W[i] > .5).sum(1).astype(float), np.stack([W[i, k % 12 + 12 * o] for o in range(14)], 1).max(1), (W[i] * (np.arange(168) < k[:, None])).sum(1)]
    F += [A[np.clip(i + d, 0, n - 1), k] for d in (-12, -9, -6, -4, 4, 6, 9, 12)]
    for b in (1, 2, 4, 8, 16):
        j = np.round(i + np.array([-3, -2, -1, 1, 2, 3])[:, None] * b * ib * 50).astype(int); ok = (j >= 0) & (j < n - 8); v = np.where(ok, W[np.clip(j, 0, n - 1), k], 0.); c = ok.sum(0); F.append(np.where(c > 0, v.sum(0) / np.maximum(1, c), -1.))
    bz = A.sum(0); nm = np.array([bz[q::12].sum() for q in range(12)]); return np.stack(F + [bz[k], bz[k] / (bz.max() + 1e-9), bz[k] / (1e-9 + nm[k % 12]), nm[k % 12] / (bz.sum() + 1e-9)], 1)


def look(m1, m2, t, p, X, ib):
    P = m1(X); hot = P[:, 1] + P[:, 2] > .03; Q = np.zeros_like(P); Q[:, 0] = 1
    if hot.any(): Q[hot] = m2(np.c_[X, context(t, p, P, ib)][hot])
    return Q


def models():
    import lightgbm as l; b = [l.Booster(model_file=f'{os.environ.get("MODEL", HERE + "/model")}_{k}.txt') for k in (1, 2)]; return [lambda X, m=m: m.predict(X) for m in b]


def heard(net, yc, yn, ya, hits, ib, tune=0.):
    """[start, end, key, how sure of the key, how sure of the name]"""
    mono = np.allclose(yc[0], yc[1], atol=1e-4); N = {}
    for k, y in (('yc', yc), ('yn', yn), ('ya', ya)):
        r = [librosa.resample(c, orig_sr=44100, target_sr=22050) for c in (y[:1] if mono else y)]; g = .5 / (np.percentile(abs(np.concatenate(r)), 99.5) + 1e-9); o = [net(c * g) for c in (r if mono else [r[0], r[1], (r[0] + r[1]) / 2])]
        for i, n in enumerate(('note', 'ons', 'con')): N[f'{k}_{n}'] = np.max([v[i] for v in o], 0)
    t, p, X, _ = weigh(N, yn, hits, ib, tune=tune); Q = look(*models(), t, p, X, ib); k = pick(t, p, Q, KEY, NAME, bass=BASS)
    if not len(k): return [], len(t)
    import lightgbm as l
    F, ix, st = measure(Curves(N, yn, tune), t[k], p[k]); held = lengths(l.Booster(model_file=HERE + '/model_held.txt').predict, F, ix, st, len(k))
    return [(float(t[i]), float(t[i] + h), int(p[i]), float(Q[i, 2]), float(Q[i, 1] + Q[i, 2])) for i, h in zip(k, held)], len(t)
