"""How long a note is held, read step by step: what the network still hears of it and how much of its sound is left."""
import numpy as np, librosa, scipy.ndimage as nd
SR = 44100; FPS = 22050 / 256; STEP_S = .03; STEPS = np.unique(np.round(np.geomspace(1, 200, 44)).astype(int))


class Curves:
    def __init__(s, nets, yn, tune=0.):
        s.N = [nd.uniform_filter1d(np.asarray(nets[k], np.float32), 3, axis=0) for k in ('yn_note', 'yc_note', 'ya_note')]; s.O = np.maximum(nets['yn_ons'], nets['yc_ons']).astype(np.float32); X = sum(abs(librosa.stft(c, n_fft=4096, hop_length=512, window='hann')) ** 2 for c in yn) / 2
        f0 = 440 * 2 ** ((np.arange(88) - 48 + tune) / 12); s.L = [10 * np.log10(np.maximum.reduce([X[np.clip(np.round(f0 * h * 4096 / SR).astype(int) + d, 0, 2048)] for d in (-1, 0, 1)]) + 1e-7) for h in (1, 2, 3)]


def measure(C, t, p):
    """one row per note and step, until the same key starts again"""
    T = len(C.O); i = np.round(t * FPS).astype(int); k = p - 21; at = lambda A, j, q: A[np.clip(j, 0, T - 1), q]; lv = lambda L, u, q: L[q, np.clip(np.round(u * SR / 512).astype(int), 0, L.shape[1] - 1)]
    pk = [np.max([at(A, i + d, k) for d in range(2, 9)], 0) for A in C.N]; lp = [np.max([lv(L, t + d, k) for d in (.02, .04, .07)], 0) for L in C.L]; nxt = np.array([min([v for v in t[p == p[j]] if v > t[j] + .03] or [t[j] + 99]) - t[j] for j in range(len(t))]); anyn = np.array([min([v for v in t if v > t[j] + .03] or [t[j] + 99]) - t[j] for j in range(len(t))])
    F, ix, st = [], [], []; low = [v.copy() for v in pk]
    for s in STEPS:
        d = s * STEP_S; j = i + int(round(d * FPS)); ok = d < nxt + .02; u = t + d; now = [at(A, j, k) for A in C.N]; low = [np.minimum(a, b) for a, b in zip(low, now)]
        f = [np.full(len(t), d), p.astype(float), np.minimum(nxt, 6) - d, np.minimum(anyn, 6) - d] + now + [a / (b + .05) for a, b in zip(now, pk)] + [a / (b + .05) for a, b in zip(low, pk)] + [at(C.N[0], j + q, k) for q in (-6, -3, 4, 9)] + [np.max([at(C.O, j + q, k) for q in (-2, 0, 2)], 0)] + [lv(L, u, k) - m for L, m in zip(C.L, lp)] + [lv(L, u - .06, k) - lv(L, u + .03, k) for L in C.L[:2]] + [lv(L, u + .1, k) - m for L, m in zip(C.L[:2], lp)] + pk[:1]
        F.append(np.stack(f, 1)[ok]); ix.append(np.flatnonzero(ok)); st.append(np.full(ok.sum(), s))
    return np.concatenate(F).astype(np.float32), np.concatenate(ix), np.concatenate(st)


def lengths(m, F, ix, st, n):
    P = m(F); out = np.zeros(n)
    for i in range(n):
        q = np.flatnonzero(ix == i); q = q[np.argsort(st[q])]; s, v = st[q] * STEP_S, P[q]
        if not len(q): out[i] = .06; continue
        c = np.r_[0, s]; mid = np.r_[(c[:-1] + c[1:]) / 2, c[-1]]           # the length at which the fewest steps are on the wrong side
        w = np.diff(c); cost = np.r_[0, np.cumsum(w * (.5 - v))]; e = int(cost.argmin()); out[i] = max(.05, mid[e] if e < len(mid) else c[-1])
    return out
