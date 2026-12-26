"""Finding drum hits: our own drum listener hears the untouched mix and says, 86 times a second, whether a kick, a snare or clap, a closed hat, an open hat or cymbal,
a tom or other percussion is struck. Each kind can hold several different sounds (three toms, two claps); those are told apart by their shape."""
import os
import numpy as np
import librosa
import onnxruntime as ort
import scipy.ndimage as nd
import scipy.optimize as so
import scipy.signal as ss
from scipy.cluster.hierarchy import fcluster, linkage
from listener import picture, RATE, HOP

HERE = os.path.dirname(os.path.abspath(__file__)); SR = 44100
CLASSES = ('kick', 'snare or clap', 'closed hat', 'open hat', 'tom', 'percussion')
BARS = [float(v) for v in os.environ.get('DRUMS', '.5,.5,.5,.5,.7,.7').split(',')]      # how clear a hit must be, per kind
BOTH = .8                                                                 # a kick and a snare at the same moment are easily one heard as two: the less clear one must be this clear,
                                                                          # or be a snare that some kicks have and others clearly do not
dB = lambda x: 10 * np.log10(np.maximum(x, 1e-12))


def heard(y):
    """how clearly each kind starts, kinds x frames. y: stereo at 44100 Hz"""
    s = ort.InferenceSession(f'{HERE}/models/drum_listener.onnx', providers=['CPUExecutionProvider']); X = picture(librosa.resample(y.mean(0), orig_sr=SR, target_sr=RATE)); T = X.shape[2]; O = np.zeros((6, T), np.float32); step, side = 3000, 100
    for a in range(0, T, step):
        i, j = max(0, a - side), min(T, a + step + side); o = s.run(None, {'x': ((X[:, :, i:j].astype(np.float32) - 110) / 45)[None]})[0][0]; O[:, a:min(T, a + step)] = 1 / (1 + np.exp(-o[:, a - i:min(T, a + step) - i]))
    return O


def aligned(y, times, down=10, reach=.02, rounds=4):
    """times of one kind of low drum, moved so that their waves lie on top of each other: a kick is the same wave every time, whatever plays along"""
    fs = SR // down; x = ss.sosfiltfilt(ss.butter(4, (35, 700), 'band', fs=SR, output='sos'), y.mean(0))[::down]; n, r = int(.09 * fs), int(reach * fs); times = np.asarray(times, float); i = np.round(times * fs).astype(int); ok = (i > 2 * r + 20) & (i + n + 2 * r < len(x))
    if ok.sum() < 6: return times
    j = i[ok]; pre = 20; s = np.zeros(len(j), int); q = np.ones(len(j)); unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
    Z = np.stack([x[k - r - pre:k + r + n] for k in j]); cut = lambda: unit(np.stack([z[r + a:r + a + n + pre] for z, a in zip(Z, s)]))
    C = cut(); m = C[(C @ C.T > .7).sum(1).argmax()]                     # start from the hit that has the most like it
    for _ in range(rounds):
        for k, z in enumerate(Z):
            W = np.lib.stride_tricks.sliding_window_view(z, n + pre); c = (W @ m) / (np.linalg.norm(W, axis=1) + 1e-9); s[k] = int(c.argmax()) - r; q[k] = c.max()
        good = q >= max(.6, np.median(q)); m = unit(np.median(cut()[good if good.sum() > 3 else q >= np.median(q)], 0))
    sure = q > .7
    if sure.sum() < max(6, .3 * len(q)): return times                    # no wave that keeps coming back
    out = times.copy(); w = np.flatnonzero(ok)[sure]; out[w] += s[sure] / fs; box = np.ones(66) / 66; l = int(.006 * SR); G = []
    for t in out[w]:                                                     # where they start: the steepest rise that all of them share, so not a hat that comes just before one of them
        a = int((t - .025) * SR); z = y[:, a:a + int(.06 * SR)]; e = np.convolve(np.abs(np.diff(z, prepend=z[:, :1])).sum(0), box, 'same') + .15 * np.convolve(np.abs(z).sum(0), box, 'same'); g = np.log(e + e.max() * .03 + 1e-9); G.append(g[l:] - g[:-l])
    g = np.median(G, 0); g[:66] = -9; g[-66:] = -9; out[w] += (l // 2 + int(g.argmax())) / SR - .025; return out


def attack(y, t, before=.012, after=.045, lag=.008):
    """the exact start of a hit: the steepest rise around the place where it was heard"""
    i = max(0, int((t - before) * SR)); x = y[:, i:int((t + after + lag) * SR)]; w = 66; l = int(lag * SR); box = np.ones(w) / w
    if x.shape[1] < 2 * l: return t
    e = np.convolve(np.abs(np.diff(x, prepend=x[:, :1])).sum(0), box, 'same') + .15 * np.convolve(np.abs(x).sum(0), box, 'same'); g = np.log(e + e.max() * .03 + 1e-9); return (i + l // 2 + int(np.argmax(g[l:] - g[:-l]))) / SR


def drum_hits(y):
    """[time, kind] of every hit, hits that belong together share one exact time"""
    O = heard(y); H = []
    for k in range(6):
        i = np.flatnonzero((O[k] == nd.maximum_filter1d(O[k], 7)) & (O[k] > BARS[k]))
        if k in (2, 3): i = i[O[k][i] >= O[5 - k][np.maximum(0, i[:, None] + np.arange(-2, 3)).clip(0, O.shape[1] - 1)].max(1)]      # closed or open, not both
        H += [(int(a) * HOP / RATE, k, float(O[k][a])) for a in i]
    at = [max(O[1, max(0, i - 3):i + 4]) for i in (int(round(h[0] * RATE / HOP)) for h in H if h[1] == 0)]; differ = np.mean(np.array(at or [1.]) < .2) > .4
    H.sort(); out = []; group = []
    for h in H + [(1e9, 0, 0)]:
        if group and h[0] - group[0][0] > .03:
            p = {k: max(g[2] for g in group if g[1] == k) for k in {g[1] for g in group}}; weak = min((0, 1), key=lambda k: p.get(k, 0))
            if 0 in p and 1 in p and p[weak] < BOTH and not (weak == 1 and differ): group = [g for g in group if g[1] != weak]
            best = max(group, key=lambda g: g[2]); t = attack(y, best[0]); out += [(t, k) for k in sorted({g[1] for g in group})]; group = []
        group.append(h)
    kicks = [t for t, k in out if k == 0]; moved = dict(zip(kicks, map(float, aligned(y, kicks)))); return sorted((moved.get(t, t), k) for t, k in out)


def split(F, least):
    """hits of one kind, by shape: groups that are clearly different sounds"""
    if len(F) < 2 * least: return np.zeros(len(F), int)
    lab = fcluster(linkage(F, 'average', metric='cosine'), .3, 'distance'); big = [c for c in np.unique(lab) if (lab == c).sum() >= least]
    if len(big) < 2: return np.zeros(len(F), int)
    big = sorted(big, key=lambda c: -(lab == c).sum())[:3]; M = np.stack([F[lab == c].mean(0) for c in big]); M /= np.linalg.norm(M, axis=1, keepdims=True); return (F @ M.T).argmax(1)


def levels(D, hits, y):
    """how loud every hit is, against the usual level of its own sound. Drums that fall together share the sound between them: the shape of each kind is
    learned from all its hits, with what the others explain taken off, a few times over. D: band levels of the recording (analyse.Drums).
    -> [(time, sound, dB, frame)], the kind of each sound, and per hit how much of what is heard there is its own"""
    J = 10; frame = lambda t: int(round(t * SR / D.HOP)); hits = [h for h in hits if 1 < frame(h[0]) < D.B.shape[1] - 16]; times = sorted({h[0] for h in hits})
    if not hits: return [], [0], {}
    low = np.cumsum(np.pad((ss.sosfilt(ss.butter(4, (30, 160), 'band', fs=SR, output='sos'), y) ** 2).mean(0), (1, 0))); lev = lambda t: float(dB((low[min(len(low) - 1, int(t * SR) + 4400)] - low[int(t * SR)]) / 4400))
    kicks = [t for t, k in hits if k == 0]; usual = np.median([lev(t) for t in kicks]) if kicks else 0.; kick = {t: float(np.clip(lev(t) - usual, -12, 6)) for t in kicks}
    bands = D.fc > 250; X = np.stack([D.patch(frame(t))[bands, :J].ravel() for t in times]); at = {t: i for i, t in enumerate(times)}
    comp = lambda q: (q / (q.sum(-1, keepdims=True) + 1e-20)) ** .3; kind = [0]; member = [np.array([at[t] for t in kicks], int)]
    together = np.bincount([at[t] for t, _ in hits], minlength=len(times))
    for k in range(1, 6):
        i = np.array([at[t] for t, c in hits if c == k], int)
        if not len(i): continue
        F = comp(X[i]); F[~F.any(1)] = 1.; F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-9; lab = split(F, max(4, .08 * len(i))) if k in (4, 5) or (together[i] == 1).mean() > .8 else np.zeros(len(i), int)
        for c in np.unique(lab): kind.append(k); member.append(i[lab == c])
    K = len(kind); on = np.zeros((len(times), K), bool)
    for c, i in enumerate(member): on[i, c] = True
    usual_ = lambda i, Y: np.median(Y[i], 0) if len(i) else np.zeros(X.shape[1])
    T = []
    for c, i in enumerate(member):                                       # first guess: from the hits with the least beside them
        few = i[together[i] == together[i].min()] if len(i) else i; T.append(usual_(few if len(few) >= 4 else i, X))
    T = np.array(T); G = np.zeros((len(times), K))
    for _ in range(6):
        for n in range(len(times)):
            c = np.flatnonzero(on[n]); x = X[n]; w = (x + .002 * x.max() + 1e-20) ** -.6; A = T[c].T; g, _r = so.nnls(A * w[:, None], x * w); G[n, c] = g
        for c in range(K):
            i = member[c]
            if not len(i): continue
            mid = np.median(G[i, c]) or 1.; G[i, c] = np.clip(G[i, c] / mid, .06, 6); rest = np.maximum(0, X[i] - (G[i] @ T - G[i, c][:, None] * T[c])) / G[i, c][:, None]; T[c] = np.percentile(rest, 40, 0)      # other sounds only add
    out = []; own = {}
    for n, t in enumerate(times):
        c = np.flatnonzero(on[n]); part = G[n, c][:, None] * T[c]; tot = part.sum(0) + 1e-20
        for j, i in enumerate(c): v = kick[t] if i == 0 else float(dB(G[n, i])); out.append((t, int(i), v, frame(t))); own[t, int(i)] = float(np.minimum(part[j], X[n]).sum() / (X[n].sum() + 1e-20))
    return sorted(out), kind, own


def envelopes(y, hits, n, bandsig, edges, hop=44, pre=.03, reach=.7, rounds=5):
    """how every band of every sound rises and falls, power over time for a hit at its usual level. Drums that fall together are pulled apart here as well:
    what the others explain is taken off each hit, and of what is left the lower side counts, since other music only adds. -> sounds x bands x time"""
    times = sorted({h[0] for h in hits}); times = [t for t in times if t > pre + .01]; at = {t: i for i, t in enumerate(times)}; W = int(reach * SR / hop); i = np.array([int(t * SR) for t in times]); free = np.diff(np.append(times, times[-1] + 1.))
    g = np.zeros((len(times), n)); E = np.zeros((n, len(edges) - 1, W)); clock = np.arange(W) * hop / SR
    for t, c, v, _ in hits:
        if t in at: g[at[t], c] = 10 ** (v / 10)
    busy = clock[None] > free[:, None] - .004; use = []
    for c in range(n):
        q = np.flatnonzero(g[:, c] > .25); others = (g[q] > 0).sum(1); use.append(q[np.argsort(others - np.minimum(free[q], .4), kind='stable')][:80])
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        side = 20 if hi <= 1000 else 35 if hi <= 4000 else 50                # low down much else plays along with a drum, high up hardly anything does
        w = 400 if hi <= 250 else 220 if hi < 1000 else 110; p = np.cumsum(np.pad((bandsig(y, lo, hi) ** 2).mean(0), (1, w + int(reach * SR) + hop)))
        back = np.maximum(0, p[i - 40] - p[np.maximum(0, i - 40 - 1200)]) / 1200; a = i[:, None] + np.arange(W)[None] * hop; P = (p[a + w] - p[a]) / w - back[:, None]; P[busy] = np.nan
        for _ in range(rounds):
            for c in range(n):
                q = use[c]
                if not len(q): continue
                rest = (P[q] - g[q] @ E[:, b] + g[q, c][:, None] * E[c, b]) / g[q, c][:, None]; few = np.isfinite(rest).sum(0) < min(4, len(q)); rest[:, few] = 0
                E[c, b] = np.maximum(0, np.nanpercentile(rest, side, 0))
    return E
