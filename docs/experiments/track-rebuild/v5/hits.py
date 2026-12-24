"""Finding drum hits with a trained judge: every sudden rise in the sound is measured, and a small model that learned from generated tracks with known drum hits
says how likely it is a drum, and how likely a kick. What kind of drum it is gets decided later, by its own shape."""
import os, numpy as np, librosa, scipy.signal as ss, scipy.ndimage as nd
SR, HOP = 44100, 256; HERE = os.path.dirname(os.path.abspath(__file__)); NB = 26; COLS = (-14, -9, -6, -4, -2, 0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 28)
HIT, KICK = [float(v) for v in os.environ.get('HITS', '.6,.3').split(',')]


def bands(y):
    """level in 26 bands, 2 windows: short for the upper ones, long for the low ones"""
    P1, P2 = [sum(abs(librosa.stft(c, n_fft=n, hop_length=HOP, window='hann')) ** 2 for c in y) / 2 / n for n in (1024, 4096)]; e = np.geomspace(30, 18000, NB + 1); out = []
    for a, b in zip(e[:-1], e[1:]): P, n = (P2, 4096) if b < 500 else (P1, 1024); i = int(a * n / SR); j = max(i + 1, int(b * n / SR)); out.append(P[i:j].sum(0) if j > i else P[i])
    m = P1.shape[1]; S = np.sqrt(P1); H = nd.median_filter(S, (1, 25)); V = nd.median_filter(S, (21, 1)); f = np.arange(513) * SR / 1024; hf = f > 300; W = (P1 * (V ** 2 / (V ** 2 + H ** 2 + 1e-12)))[hf]; noisy = W.sum(0) / (P1[hf].sum(0) + 1e-12)
    hv = np.array([W[(f[hf] >= a) & (f[hf] < b)].sum(0) for a, b in ((300, 1200), (1200, 4000), (4000, 9000), (9000, 18000))]); return 10 * np.log10(np.array(out) + 1e-9), 10 * np.log10(hv + 1e-9), noisy


def measure(y, ib):
    L, V, noisy = bands(y); T = L.shape[1]; ref = np.percentile(L.max(0), 98); L = np.maximum(L - ref, -75); V = np.maximum(V - ref, -75); k = 3
    up = np.maximum(0, L[:, k:] - L[:, :-k]); up = np.pad(up, ((0, 0), (2, 1))); lo, mid, hi = up[:7].mean(0), up[7:18].mean(0), up[18:].mean(0); upV = np.pad(np.maximum(0, V[:, k:] - V[:, :-k]), ((0, 0), (2, 1)))
    f = np.maximum.reduce([lo, mid, hi, upV.mean(0)]); i = ss.find_peaks(nd.gaussian_filter1d(f, .8), height=1.2, distance=6)[0]; i = i[(i > 1) & (i < T - 3)]; g = lambda A, d: A[..., np.clip(i + d, 0, T - 1)]
    F = [g(L, d) for d in COLS] + [np.max([g(up, d) for d in (-2, -1, 0, 1, 2)], 0)]; F += [np.max([g(v, d) for d in (-2, -1, 0, 1, 2)], 0)[None] for v in (lo, mid, hi)]; F += [np.max([g(upV, d) for d in (-2, 0, 2)], 0)] + [g(V, d) for d in (-4, 1, 4, 10)] + [g(noisy, d)[None] for d in (-4, 0, 2, 5)]
    # the same kind of rise in the same place of other bars and beats, and how alike the sound there is
    U = np.stack([nd.maximum_filter1d(v, 5) for v in (lo, mid, hi)]); Z = up / (np.linalg.norm(up, axis=0) + 3)
    Zi = np.max([g(up, d) for d in (-1, 0, 1)], 0); Zi = Zi / (np.linalg.norm(Zi, axis=0) + 3)
    for b in (.25, .5, 1, 2, 4, 8):
        s = [np.round(i + m * b * ib * SR / HOP).astype(int) for m in (-3, -2, -1, 1, 2, 3)]; ok = [(j > 1) & (j < T - 2) for j in s]; c = np.maximum(1, np.sum(ok, 0)); F.append(sum(np.where(o, U[:, np.clip(j, 0, T - 1)], 0) for j, o in zip(s, ok)) / c)
        F.append((sum(np.where(o, np.max([(Zi * Z[:, np.clip(j + d, 0, T - 1)]).sum(0) for d in (-1, 0, 1)], 0), 0) for j, o in zip(s, ok)) / c)[None])
    return i * HOP / SR, np.concatenate(F).T.astype(np.float32)


def around(t, P, ib):
    """what the first look says just before and after, and in the same place of other beats and bars"""
    fr = np.round(t * 100).astype(int); n = fr.max() + 80; A = np.zeros((P.shape[1], n), np.float32); np.maximum.at(A.T, fr, P); W = nd.maximum_filter1d(A, 5, axis=1); F = [P.T]
    F += [A[:, np.clip(fr + d, 0, n - 1)] for d in (-10, -8, -7, -6, -5, -4, 4, 5, 6, 7, 8, 10)]
    for b in (.25, .5, 1, 2, 4, 8, 16):
        s = [np.round(fr + m * b * ib * 100).astype(int) for m in (-3, -2, -1, 1, 2, 3)]; ok = [(j > 1) & (j < n - 60) for j in s]; F.append(sum(np.where(o, W[:, np.clip(j, 0, n - 1)], 0) for j, o in zip(s, ok)) / np.maximum(1, np.sum(ok, 0)))
    return np.concatenate(F).T


def opinion(m, t, X, ib):
    """m: four models, first and second look for hit and kick"""
    P = np.stack([m[0](X), m[1](X)], 1); C = np.c_[X, around(t, P, ib)]; return np.stack([m[2](C), m[3](C)], 1)


def choose(t, s, th, gap=.045):
    keep = []
    for i in np.flatnonzero(s > th)[np.argsort(-s[s > th])]:
        if all(abs(t[i] - t[j]) > gap for j in keep): keep.append(i)
    return np.array(sorted(keep), int)


def attack(y, t, before=.012, after=.045, lag=.008):
    """the exact start of a hit: the steepest rise around the place where it was heard"""
    i = max(0, int((t - before) * SR)); x = y[:, i:int((t + after + lag) * SR)]; w = 66; l = int(lag * SR); box = np.ones(w) / w
    if x.shape[1] < 2 * l: return t
    e = np.convolve(np.abs(np.diff(x, prepend=x[:, :1])).sum(0), box, 'same') + .15 * np.convolve(np.abs(x).sum(0), box, 'same'); g = np.log(e + e.max() * .03 + 1e-9); return (i + l // 2 + int(np.argmax(g[l:] - g[:-l]))) / SR


def drum_times(y, ib, shapes=()):
    """(time of every hit, [(time, None or dB) of every kick]). A kick that is also found by its shape gets its level from there"""
    import lightgbm as l
    m = [l.Booster(model_file=f'{HERE}/model_hits_{k}.txt').predict for k in (1, 2, 3, 4)]; t, X = measure(y, ib); P = opinion(m, t, X, ib)
    def exact(k, s):
        out = []
        for i in k[np.argsort(-s[k])]:
            u = attack(y, t[i])
            if all(abs(u - v) > .03 for v in out): out.append(u)
        return np.array(sorted(out))
    hit, kick = exact(choose(t, P[:, 0], HIT), P[:, 0]), exact(choose(t, P[:, 1], KICK), P[:, 1]); K = [(u, None) for u in kick]
    if len(shapes):
        sh = np.array([s[0] for s in shapes]); near = lambda q: np.array([max([P[j, q] for j in np.flatnonzero(abs(t - u) < .04)] or [0]) for u in sh])
        K = [(u, shapes[j][1] if abs(sh[j] - u) < .025 else None) for u in kick for j in [int(abs(sh - u).argmin())]]
        if np.median(near(1)) > .1 and np.median(near(0)) > .4: K = [(u, g) for u, g in shapes] + [(u, None) for u in kick if abs(sh - u).min() > .05]      # one shape that keeps coming back and is mostly convincing: all of it is the kick
    return hit, sorted(K, key=lambda v: v[0])
