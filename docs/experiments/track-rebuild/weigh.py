"""Every place where a note could start, measured: what the note network hears there and around it, and what the sound itself does.
No rule decides here. weigh() only collects numbers, a small trained model reads them (see learn.py)."""
import numpy as np, librosa, scipy.signal as ss, scipy.ndimage as nd
SR = 44100; FPS = 22050 / 256
OFFS = (-31, -28, -24, -19, -12, -7, -5, -2, -1, 1, 2, 5, 7, 12, 19, 24, 28, 31)
HS = (.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8)
dB = lambda p: 10 * np.log10(np.maximum(p, 1e-13))


def candidates(ons, note, thr=.12, gap=4):
    """peaks of the network's 'a note starts here', per key"""
    c = []
    for p in range(88):
        pk = ss.find_peaks(np.r_[0, ons[:, p], 0], height=thr, distance=gap)[0] - 1; c += [(i, p) for i in pk]
    return np.array(sorted(c))


def levels(y, n, hop, f, cents=35):
    """dB at every frequency of f over time: the strongest bin within some cents"""
    X = sum(abs(librosa.stft(c, n_fft=n, hop_length=hop, window='hann')) ** 2 for c in y) / 2; X = dB(X / n)
    out = np.empty((len(f), X.shape[1]), np.float32); w = f * (2 ** (cents / 1200) - 1); df = SR / n
    for i, v in enumerate(f):
        a = int(round((v - w[i]) / df)); b = max(a + 1, int(round((v + w[i]) / df)) + 1); out[i] = X[a:b].max(0) if b < len(X) else -130
    return out


def weigh(nets, yn, hits, ib, thr=.12, tune=0.):
    O1, N1, O2, N2, C1 = [nets[k].astype(np.float32) for k in ('yc_ons', 'yc_note', 'yn_ons', 'yn_note', 'yc_con')]
    O = np.maximum(O1, O2); N = np.maximum(N1, N2); T = len(O); c = candidates(O, N, thr); i, p = c.T
    pad = lambda A, u=16, k=36: np.pad(A, ((u, u + 400), (k, k))); g = lambda A, di, dp=0: A[np.clip(i + 16 + di, 0, T + 400), p + 36 + dp]
    F = {}; PO, PN, PO1, PN1, PO2, PN2 = [pad(v) for v in (O, N, O1, N1, O2, N2)]
    Om = pad(nd.maximum_filter1d(O, 7, axis=0)); Nm = pad(nd.uniform_filter1d(N, 5, axis=0))
    F['p'] = p + 21.
    for nm, A in (('o1', PO1), ('o2', PO2)):
        F[nm] = g(A, 0); F[nm + 'side'] = np.maximum(g(A, -3), g(A, 3))
    for nm, A in (('n1', PN1), ('n2', PN2)):
        for d in (-8, -4, 0, 3, 6, 10, 16, 26): F[f'{nm}{d}'] = g(A, d)
    if 'ya_ons' in nets:                                                 # heard in the untouched mix, before any drum was taken out
        O3, N3 = pad(nets['ya_ons'].astype(np.float32)), pad(nets['ya_note'].astype(np.float32)); F['o3'] = g(O3, 0); F['o3side'] = np.maximum(g(O3, -3), g(O3, 3))
        for d in (-4, 0, 3, 6, 10, 16, 26): F[f'n3{d}'] = g(N3, d)
    for d in OFFS: F[f'O{d}'] = g(Om, 0, d); F[f'N{d}'] = g(Nm, 4, d); F[f'Nb{d}'] = g(Nm, -5, d) if abs(d) in (12, 19, 24) else None
    # how long the note stays on
    on = pad(nd.median_filter(N, (3, 1))); alive = np.ones(len(i), bool); L = np.zeros(len(i)); L2 = np.zeros(len(i))
    for d in range(2, 60): v = g(on, d); alive &= v > .2; L += alive; L2 += v
    F['len'] = L; F['mass'] = L2
    alive = np.ones(len(i), bool); L = np.zeros(len(i))
    for d in range(1, 16): alive &= g(on, -d) > .2; L += alive
    F['before'] = L
    # is this key, and this moment, busy
    F['key_busy'] = np.log1p((N[:, :] > .3).mean(0) * 100)[p]; mo = O.max(1); F['now'] = (O > .3).sum(1)[i].astype(float); F['now2'] = (O1 > .3).sum(1)[i].astype(float); F['held_now'] = (N > .3).sum(1)[i].astype(float)
    lower = np.cumsum(O > .35, 1); F['below'] = (lower[i, p] - (O[i, p] > .35)).astype(float); F['rank'] = (O[i] > O[i, p][:, None]).sum(1).astype(float)
    cls = np.stack([N[:, k::12].max(1) for k in range(12)], 1); F['name_max'] = N[np.minimum(T - 1, i + 3), p] - cls[np.minimum(T - 1, i + 3), p % 12]
    Oc = np.stack([nd.maximum_filter1d(O, 5, axis=0)[:, k::12].max(1) for k in range(12)], 1); F['name_on'] = O[i, p] - Oc[i, p % 12]
    # does the same thing start in the same place elsewhere
    Ow = nd.maximum_filter1d(O, 5, axis=0)
    for bts in (1, 2, 4, 8, 16):
        v = []
        for k in (-3, -2, -1, 1, 2, 3):
            j = np.round(i + k * bts * ib * FPS).astype(int); ok = (j >= 0) & (j < T); v.append(np.where(ok, Ow[np.clip(j, 0, T - 1), p], np.nan))
        v = np.array(v); F[f'again{bts}'] = np.nan_to_num(np.nanmean(v, 0), nan=-1); F[f'againmax{bts}'] = np.nan_to_num(np.nanmax(np.where(np.isnan(v).all(0), -1, v), 0), nan=-1)
    # contour: is the pitch centred on the key
    cc = nd.uniform_filter1d(C1, 5, axis=0)[np.minimum(T - 1, i + 4)]; r = np.arange(len(i)); F['centre'] = cc[r, p * 3 + 1]; F['off'] = cc[r, np.minimum(263, p * 3 + 2)] - cc[r, p * 3]
    # drums
    h = np.array(hits); t = i / FPS
    for k, sel in (('kick', h[:, 1] == 0), ('drum', h[:, 1] > 0)) if len(h) else ():
        u = np.sort(h[sel, 0]); j = np.searchsorted(u, t + .05); F[k] = np.where(j > 0, np.minimum(1, t - u[np.maximum(0, j - 1)]), 1.) if len(u) else np.ones(len(i))
    if not len(h): F['kick'] = F['drum'] = np.ones(len(i))
    # the sound itself: its partials before and after the start, short window and long window
    f0 = 440 * 2 ** ((np.arange(88) + 21 - 69 + tune) / 12); y = [v.astype(np.float32) for v in yn]; tot = None
    for nm, n, hop, a0, a1, b0, b1 in (('s', 2048, 256, -.09, -.03, .02, .08), ('l', 8192, 512, -.14, -.08, .08, .16)):
        lv = {h_: levels(y, n, hop, np.minimum(f0 * h_, 20000)) for h_ in HS}; fr = SR / hop; Q = len(lv[1][0]); top = nd.maximum_filter1d(np.max([lv[1].max(0), lv[2].max(0)], 0), 9)
        ix = lambda d: np.clip(np.round((t + d) * fr).astype(int), 0, Q - 1); mean = lambda A, u, v: np.mean([A[p, ix(d)] for d in np.linspace(u, v, 4)], 0)
        ref = top[ix(b0)]
        for h_ in HS:
            v = mean(lv[h_], b0, b1); u = mean(lv[h_], a0, a1); F[f'{nm}{h_}'] = np.clip(v - ref, -70, 10); F[f'{nm}up{h_}'] = np.clip(v - u, -30, 40)
        near = [nd.uniform_filter1d(np.pad(lv[1], ((3, 3), (0, 0)), mode='edge'), 1)[p + 3 + d, ix((b0 + b1) / 2)] for d in (-3, -2, 2, 3)]; F[nm + 'clear'] = np.clip(mean(lv[1], b0, b1) - np.median(near, 0), -40, 60)
        ups = np.array([F[f'{nm}up{h_}'] for h_ in (1, 2, 3, 4, 5, 6)]); F[nm + 'up_mid'] = np.median(ups, 0); F[nm + 'up_n'] = (ups > 4).sum(0).astype(float)
        F[nm + 'tail'] = np.clip(mean(lv[1], .15, .3) - mean(lv[1], b0, b1), -40, 20)
    F = {k: v for k, v in F.items() if v is not None}; return i / FPS, p + 21, np.stack([np.asarray(v, np.float32) for v in F.values()], 1), list(F)
