"""A kick is nearly the same waveform every time, a bass under it is not: the average kick, lined up to the wave, is subtracted from the low end and the bass stays"""
import numpy as np, scipy.signal as ss
SR = 44100; DOWN = 10; FS = SR // DOWN


def kick_low(y, kicks, top=250., most=.4, alike=.5, rounds=5, shrink=2., least=.56):
    """y: 2 x samples, kicks: (time, level dB). returns what to subtract (None when the kicks are not alike enough), how alike each kick is to the average, and the times of those kicks"""
    sos = ss.butter(4, top, fs=SR, output='sos'); x = ss.sosfiltfilt(sos, y, axis=1)[:, ::DOWN]; pre, n, reach = int(.012 * FS), int(most * FS), int(.012 * FS); T = x.shape[1]
    K = sorted(k for k in kicks if k[0] * FS > pre + reach + 1 and k[0] * FS + n + reach + 1 < T); out = np.zeros_like(x)
    if len(K) < 6: return None, np.zeros(len(K)), np.array([k[0] for k in K])
    i = np.array([int(round(t * FS)) - pre for t, _ in K]); g = np.array([10 ** (v / 20) for _, v in K]); g = np.clip(g / np.median(g), .1, 4); room = np.minimum(n, np.r_[np.diff(i), n]).clip(int(.06 * FS)); s = np.zeros(len(K), int); q = np.ones(len(K)); w = int(.13 * FS)
    cut = lambda j, k: x[:, i[j] + k:i[j] + k + n]
    for r in range(rounds):
        S = np.stack([np.where(np.arange(n) < room[j], cut(j, s[j]), np.nan) / g[j] for j in range(len(K))]); good = q >= np.sort(q)[::-1][min(len(q) - 1, max(5, int(.7 * len(q))))]
        with np.errstate(all='ignore'):
            import warnings; warnings.simplefilter('ignore'); m = np.nan_to_num(np.nanmean(np.where(abs(S[good]) <= 3 * np.nanmedian(abs(S[good]), 0) + 1e-9, S[good], np.nan), 0))
        e = np.sqrt(np.convolve((m ** 2).sum(0), np.ones(90) / 90, 'same')); top_ = int(e[:w].argmax()); c = np.minimum.accumulate(np.where(np.arange(n) < top_, np.inf, e)); m = m * np.where(np.arange(n) > top_, np.minimum(1, c / (e + 1e-12)), 1) * np.minimum(1, np.arange(n)[::-1] / (.1 * FS)) * np.minimum(1, np.arange(n) / (.004 * FS))
        a = m[:, :w]; en = (a ** 2).sum() + 1e-12
        for j in range(len(K)):
            z = x[:, i[j] - reach:i[j] + reach + w]; cc = sum(np.correlate(z[c_], a[c_], 'valid') for c_ in (0, 1)); s[j] = int(cc.argmax()) - reach; z = cut(j, s[j])[:, :w]; q[j] = (z * a).sum() / np.sqrt(en * (z ** 2).sum() + 1e-12); g[j] = np.clip((z * a).sum() / en, 0, 3)
    if np.median(q) < least: return None, q, np.array([k[0] for k in K])
    o = np.median(g); g = o + (g - o) * (1 - shrink * (1 - np.median(q)))      # the bass makes the measured strength wobble: the less alike, the less it is trusted
    for j in range(len(K)):
        if q[j] < alike: continue
        L = min(n, room[j] + int(.004 * FS)); f = np.ones(L); d = int(.004 * FS); f[-d:] *= np.linspace(1, 0, d); out[:, i[j] + s[j]:i[j] + s[j] + L] += g[j] * m[:, :L] * f
    h = int(.02 * FS); W = np.hanning(2 * h + 1)[:-1]; b = np.zeros(T)     # never louder than it was: where taking it out would raise the level, only as much as fits
    for u in range(0, T - 2 * h, h):
        c, d = x[:, u:u + 2 * h], out[:, u:u + 2 * h]; e = (d * d * W).sum(); b[u:u + 2 * h] += W * (np.clip((c * d * W).sum() / e, 0, 1) if e > 0 and ((c - d) ** 2 * W).sum() > (c * c * W).sum() else 1)
    out *= b
    up = np.stack([ss.resample_poly(v, DOWN, 1)[:y.shape[1]] for v in out]); return np.pad(up, ((0, 0), (0, y.shape[1] - up.shape[1]))).astype(np.float32), q, np.array([k[0] for k in K])


def same_kick(y, kicks, part=.55, least=.56):
    """kicks that do not look like the track's own kick are bass notes or other drums. Left alone when there is no single kick to compare with"""
    _, q, t = kick_low(y, kicks, least=2.); m = np.median(q) if len(q) else 0
    return kicks if m < least else [k for k in kicks if k[0] not in set(t[q < part * m])]
