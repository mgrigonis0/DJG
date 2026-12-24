"""Audio + grid -> representation (JSON). Dissects a track clearest-first: drums, notes, sounds. No stem splitting.

    python grid_out.py track.mp3 grid.json                       the grid module, on its own
    python analyse.py track.mp3 grid.json representation.json    the representation module; the grid is copied, never changed

Only what was heard goes in: no key, sections, roles, stereo, per-bar or whole-track values.

Rule: never invent. A note must be heard by a small note network (Basic Pitch, 230 KB) AND still have energy of its own after
louder notes have claimed their overtones. What passes only half of that is kept with sure=false or left out."""
import sys, json, warnings, tempfile
import numpy as np, librosa, scipy.signal as ss, scipy.ndimage as nd, scipy.optimize as so
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist
import onnxruntime as ort, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kickwave import kick_low, same_kick
from tuning import tuning, in_tune
from cancel import drums_out, notes_out, spec
from lines import find_lines, lines_out, notes_of, overtones_out
from settle import passing, DT
from notes import heard, SURE
from hits import drum_times
warnings.filterwarnings('ignore')
SR = 44100
EDGES = [20, 60, 120, 250, 500, 1000, 2000, 4000, 8000, 12000, 20000]
BP = '/home/user/w/bp/x/basic_pitch/saved_models/icassp_2022/nmp.onnx'
NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

BASS = 48                                                                 # below C3 is searched first
STEP = int(os.environ.get('STEP', 3))      # which of the later improvements are on, to measure what each one gives and costs
LO, ON = [float(v) for v in os.environ.get('FAINT', '.27,.45').split(',')]
DUMP = None; REJECTED = ('parent', 'claimed', 'octave ghost')
dB = lambda p: 10 * np.log10(np.maximum(p, 1e-12))
r1 = lambda v, n=1: round(float(v), n)
log = lambda *a: print(*a, file=sys.stderr, flush=True)


def stft(y, n, hop):
    """left, right spectra scaled so that a band's summed |X|^2 is its mean power"""
    k = np.sqrt(2) / np.sqrt((np.hanning(n) ** 2).sum() * n)
    return [librosa.stft(c, n_fft=n, hop_length=hop, window=np.hanning(n)) * np.float32(k) for c in y]


def bandsig(y, lo, hi):
    sos = ss.butter(4, [lo, min(hi, SR * .49)], 'band', fs=SR, output='sos')
    return ss.sosfilt(sos, y, axis=-1)


# ---- drums ---------------------------------------------------------------------------------------------------------
class Drums:
    HOP, N, K = 256, 1024, 28

    def __init__(self, y):
        self.y = y
        L, R = stft(y, self.N, self.HOP)
        P = (abs(L) ** 2 + abs(R) ** 2) / 2
        A = np.sqrt(P)
        H = nd.median_filter(A, (1, 31)); V = nd.median_filter(A, (23, 1))
        M = V ** 2 / (V ** 2 + H ** 2 + 1e-12)
        f = np.arange(self.N // 2 + 1) * SR / self.N
        M[f < 200] = 1
        e = np.unique(np.round(np.geomspace(1, self.N * 18000 / SR, 44)).astype(int))
        self.fc = (e[:-1] + e[1:]) / 2 * SR / self.N
        fold = lambda Q: np.stack([Q[a:b].sum(0) for a, b in zip(e[:-1], e[1:])])
        self.B = fold(P * M); self.raw = fold(P)

    def onsets(self):
        B = self.B; ref = np.percentile(B.sum(0), 95)
        X = np.log1p(B / ref * 3000)
        d = np.maximum(0, X[:, 2:] - X[:, :-2]); d = np.pad(d, ((0, 0), (1, 1))).mean(0)
        # rise in several parts of the spectrum, so a hat and a kick both count
        th = nd.median_filter(d, 61) + .12 * np.percentile(d, 98.5)
        pk = ss.find_peaks(d, height=np.maximum(th, 1e-3), distance=int(.045 * SR / self.HOP))[0]
        return pk, d

    def patch(self, i, B=None):
        B = self.B if B is None else B
        a = max(0, i - 6); pre = np.minimum(B[:, a:max(a + 1, i - 2)].mean(1), B[:, max(0, i - 3)])
        x = B[:, i - 1:i - 1 + self.K]
        x = np.pad(x, ((0, 0), (0, self.K - x.shape[1])))
        return np.maximum(0, x - pre[:, None])

    def refine(self, i):
        """attack time to about a millisecond: the steepest rise of the level around the frame"""
        c = i * self.HOP; w = int(.02 * SR); a = max(0, c - w)
        x = self.y[:, a:c + w]
        x = np.abs(np.diff(x, prepend=0)).sum(0); e = np.convolve(x, np.ones(66) / 66, 'full')[:len(x)]
        g = np.log(e + e.max() * .02 + 1e-9); d = g[44:] - g[:-44]
        return (a + 22 + int(np.argmax(d))) / SR


def zc_hz(x):
    """frequency of a low tone from its zero crossings, 0 if there are too few"""
    z = np.where(np.diff(np.sign(x)) != 0)[0]
    return SR / 2 / np.median(np.diff(z)) if len(z) > 2 else 0.


def find_kicks(y):
    """low hits whose pitch drops: kicks. Low sounds that hold their pitch are left for the bass"""
    m = bandsig(y, 30, 160); m = m[0] if abs(np.corrcoef(m)[0, 1]) < .5 else m.mean(0)
    wide = ss.sosfiltfilt(ss.butter(4, [30, 700], 'band', fs=SR, output='sos'), y.mean(0))
    hop = 44; e = nd.uniform_filter1d(m ** 2, 500)[::hop]; L = dB(e); ref = np.percentile(L, 97)
    d = np.maximum(L, ref - 35); d = np.pad(d[12:] - d[:-12], (6, 6))
    pk = ss.find_peaks(d, height=5, distance=60)[0]; H = []
    for i in pk:
        c = i * hop; w = wide[max(0, c - 700):c + 6500]
        if len(w) < 7000: continue
        j = max(0, c - 700); n = np.abs(np.diff(w)); q = np.convolve(n, np.ones(66) / 66)[:len(n)]; g = np.log(q + q[:1500].max() * .02 + 1e-9); on = 22 + int(np.argmax(g[44:1500] - g[:1456])); x = w[on:]
        early, late = zc_hz(x[60:900]), zc_hz(x[2400:5300]); pw = [(x[u:v] ** 2).mean() for u, v in ((0, 2200), (4000, 5300))]
        H.append(((j + on) / SR, early, late, dB(pw[0]), dB(pw[1]) - dB(pw[0])))
    H = np.array(H) if H else np.zeros((0, 5))
    if len(H) < 4: return []
    top = np.percentile(H[:, 3], 90); H = H[H[:, 3] > top - 18]; gl = H[:, 1] / np.maximum(H[:, 2], 30)
    sure = (gl > 1.3) & (H[:, 1] > 45)
    if sure.sum() < 4: return []
    # the kick's own shape: the largest family of alike low hits. Then look for that shape everywhere, loudest first, taking each one out
    wl, pre = 5300, 132; cut = lambda t: wide[int(t * SR) - pre:int(t * SR) - pre + wl]; ts = [t for t in H[sure, 0] if t * SR > pre and t * SR + wl < len(wide)]
    ts = ts[::1 + len(ts) // 150]; S = np.stack([cut(t) for t in ts]); n = np.linalg.norm(S, axis=1) + 1e-12; Sn = S / n[:, None]
    fz = np.fft.rfft(Sn, 16384); near = np.array([[np.fft.irfft(fz[i] * fz[j].conj())[np.r_[0:90, -90:0]].max() for j in range(len(S))] for i in range(len(S))])
    c = int((near > .8).sum(1).argmax()); fam = np.flatnonzero(near[c] > .8)
    if len(fam) < 4: return [(t, v) for t, v in zip(H[sure, 0], H[sure, 3] - np.median(H[sure, 3]))]
    al = []
    for i in fam:
        q = np.fft.irfft(fz[i] * fz[c].conj()); q[90:-90] = -1; k = int(np.argmax(q)); k = k - 16384 if k > 8192 else k; al.append(np.roll(S[i], -k))
    tpl = np.median(al, 0); tpl[:pre // 2] = 0; tpl *= np.minimum(1, (wl - np.arange(wl)) / 800); en = (tpl ** 2).sum(); x = wide.astype(np.float64).copy(); out = []
    ev = np.convolve(np.abs(np.diff(tpl, prepend=0)), np.ones(44) / 44)[:wl]; at0 = max(0, int(np.argmax(ev > .3 * ev[:2000].max())) - 22)      # where in the shape the attack is
    log('kick family', len(fam), 'of', len(S), 'attack at', at0)
    short = 2600; ts_ = tpl[:short]; es = (ts_ ** 2).sum()                 # judged on its first 60 ms: another kick may follow at once
    for rnd in range(4):
        cc = ss.fftconvolve(x, ts_[::-1])[short - 1:]; loc = np.maximum(ss.fftconvolve(x ** 2, np.ones(short))[short - 1:], es * 1e-4); ncc = cc / np.sqrt(loc * es); gain = cc / es
        sc = np.where((ncc > (.8 if rnd < 2 else .7)) & (gain > .2), gain, 0); found = ss.find_peaks(sc, distance=2600)[0]
        for i in found:
            g = gain[i]; e = min(len(x), i + wl); x[i:e] -= g * tpl[:e - i]
            if all(abs((i + at0) / SR - o[0]) > .03 for o in out): out.append(((i + at0) / SR, float(dB(g ** 2))))
    return sorted(out)


def find_drums(y, ib):
    """kicks first, then the wide-band hits: their shapes are grouped, and every hit is explained as a mix of the group shapes"""
    D = Drums(y); up = D.fc > 300; hit_t, K = drum_times(y, ib, find_kicks(y))
    low = np.cumsum(np.pad((bandsig(y, 30, 160) ** 2).mean(0), (1, 0))); lev = lambda t: float(dB((low[min(len(low) - 1, int(t * SR) + 4400)] - low[int(t * SR)]) / 4400 + 1e-12))
    shaped = [(g, lev(t)) for t, g in K if g is not None]; mid = np.median([v[1] - v[0] for v in shaped]) if len(shaped) > 3 else np.median([lev(t) for t, _ in K]) if K else 0.
    kicks = []
    for t, g in K:
        kicks.append((t, g if g is not None else lev(t) - mid))
    log('kicks', len(K), 'of them found by shape', len(shaped))
    n_ = len(kicks); kicks = same_kick(y, kicks); log('not like the track\'s own kick', n_ - len(kicks))
    r = D.raw.copy(); D.B = D.B[up]; D.raw = D.raw[up]; D.fcu = D.fc[up]
    for Bx in (D.B, D.raw):                                              # take the kick's own click out of the upper bands
        at = [(int(round(t * SR / D.HOP)), 10 ** (g / 10)) for t, g in kicks]; at = [(i, g) for i, g in at if 4 < i < Bx.shape[1] - 14]
        if len(at) > 4:
            E = np.stack([np.maximum(0, Bx[:, i - 2:i + 12] - Bx[:, i - 5:i - 2].mean(1, keepdims=True)) / g for i, g in at]); t_ = np.percentile(E, 50, 0)
            for i, g in at: Bx[:, i - 2:i + 12] = np.maximum(Bx[:, i - 2:i + 12] - 1.5 * g * t_, np.minimum(Bx[:, i - 2:i + 12], Bx[:, i - 5:i - 2].mean(1, keepdims=True)))
    pk = np.round(hit_t * SR / D.HOP).astype(int); ok = (pk > 1) & (pk < D.B.shape[1] - 4); pk, hit_t = pk[ok], hit_t[ok]
    P = [D.patch(i) for i in pk]; ok = np.array([q[:, :8].sum() > 1e-12 for q in P], bool); P = [q for q, o in zip(P, ok) if o]; pk, hit_t = pk[ok], hit_t[ok]      # a kick with nothing above it
    if len(pk) < 4: return D, [dict(k=0)], [(t, 0, g, 0) for t, g in kicks]
    P = np.stack(P); Q = np.stack([D.patch(i, D.raw) for i in pk]); share = P[:, :, :8].sum((1, 2)) / (Q[:, :, :8].sum((1, 2)) + 1e-20)
    room = np.minimum(np.diff(np.append(pk, 10 ** 9)), D.K)
    for a in range(len(pk)): P[a, :, room[a]:] = 0
    comp = lambda q: (q / (q.sum((-1, -2), keepdims=True) + 1e-20)) ** .3
    F = comp(P)[:, :, :8].reshape(len(P), -1); F /= np.linalg.norm(F, axis=1, keepdims=True) + 1e-9
    lab = fcluster(linkage(F, 'average', metric='cosine'), .2, 'distance'); groups = [np.flatnonzero(lab == c) for c in np.unique(lab)]
    groups = sorted([g for g in groups if len(g) >= max(4, .015 * len(F))], key=lambda g: -len(g))
    def template(g):
        q = g[room[g] >= np.percentile(room[g], 60)]; return np.median(P[q] / P[q].sum((1, 2), keepdims=True), 0) * np.median(P[q].sum((1, 2)))
    T = [template(g) for g in groups]; J = 10; base = []
    def fit(x, tb):
        A = np.stack([t[:, :J].ravel() for t in tb], 1); x = x[:, :J].ravel(); s = (x + .002 * x.max()) ** -.6; g, _ = so.nnls(A * s[:, None], x * s); f = A @ g
        return g, np.linalg.norm(x ** .3 - f ** .3) / np.linalg.norm(x ** .3)
    if len(groups) == 0: return D, [dict(k=0)], [(t, 0, g, 0) for t, g in kicks]
    loud = max(t.sum(0).max() for t in T)
    for c in range(len(groups)):                                         # commonest first; every hit here is trusted to be a drum, so a group only has to be unlike the ones before it
        e = fit(T[c], [T[k] for k in base])[1] if base else 1.; rare = len(groups[c]) < .1 * len(groups[0]); log('  group', len(groups[c]), 'unlike the others', round(float(e), 2), 'dB', round(float(dB(T[c].sum(0).max() / loud)), 1))
        if len(base) < 6 and e > (.6 if rare else .42) and T[c].sum(0).max() > loud * .003: base.append(c)
    tb = [T[c] for c in base]; hits = []; kt = np.array([k[0] for k in kicks]) if kicks else np.array([-9.])
    for a in range(len(pk)):
        g, _ = fit(P[a], tb); X = np.stack([t[:, :J].ravel() for t in tb]) * g[:, None]; tot = X.sum(0) + 1e-20; got = 0
        for k in range(len(tb)):
            mine = X[k] / tot > .5
            if g[k] > .05 and mine.mean() > .15 and X[k][mine].sum() > .15 * X[k].sum(): hits.append((float(hit_t[a]), k + 1, dB(g[k]), int(pk[a]))); got += 1
        if not got and abs(kt - hit_t[a]).min() > .03 and g.max() > .003: k = int(X.sum(1).argmax()); hits.append((float(hit_t[a]), k + 1, dB(g[k]), int(pk[a])))
    # a click that nearly always comes with a kick is part of the kick
    gone = set()
    for k in range(len(tb)):
        t = np.array([h[0] for h in hits if h[1] == k + 1])
        if len(t) and np.mean([abs(kt - u).min() < .025 for u in t]) > .75 and np.mean([abs(t - u).min() < .025 for u in kt]) > .6: gone.add(k + 1)
    hits = [h for h in hits if h[1] not in gone] + [(t, 0, g, 0) for t, g in kicks]; log('kicks', len(kicks), 'upper groups', [len(g) for g in groups], 'kept', len(tb), 'part of the kick', len(gone))
    return D, [dict(k=k) for k in range(len(tb) + 1)], sorted(hits)


def fall_times(e, dt, kick=False):
    """level of the peak and the ms to fall 10 and 30 dB from it. e: power over time"""
    e = np.maximum(e, 1e-12); i = int(np.argmax(e[:max(4, int(.08 / dt))])); d = dB(e[i:] / e[i])
    if kick: k = int(.025 / dt); d = nd.maximum_filter1d(np.r_[d, np.full(k, d[-1])], k, origin=-(k // 2))[:len(d)]      # it has only fallen once it stays down for 25 ms: a low tone dips at every half wave
    hit = lambda v: (np.argmax(d < v) if (d < v).any() else len(d) * 1.) * dt * 1000
    a, b = hit(-10), hit(-30)
    if not (d < -30).any():
        c = hit(-20); b = max(b, c + (c - a)) if (d < -20).any() else a * 3
    return dB(e[i]), max(1., a), max(3., b)


def describe_drum(y, times, gains, solo, free, low_hit=False):
    """a drum sound as numbers: level and fall of ten bands, a gliding body tone, ringing tones, place in the stereo field"""
    # clearest hits: anything else that plays can only add energy, so take the hits that are lowest in every band at once
    i = np.clip((times * SR).astype(int), 10, y.shape[1] - 5000); V = []
    for a_, b_ in zip(EDGES[:-1], EDGES[1:]):
        c = np.cumsum(np.pad((bandsig(y, a_, b_) ** 2).mean(0), (1, 0))); V.append(dB((c[i + 4400] - c[i]) / 4400 + 1e-9) - gains)
    V = np.array(V).T; low_ = np.percentile(V, 8, 0); extra = np.clip(V - low_, 0, 25).mean(1) + 12 * np.clip(np.percentile(free, 70) - free, 0, .25) / .25 + 40 * (abs(gains - np.median(gains)) > 6)
    c = np.cumsum(np.pad((y ** 2).mean(0), (1, 0))); j = np.maximum(i, 1500); before = dB((c[j - 90] - c[j - 1410]) / 1320 + 1e-9) - dB((c[i + 2205] - c[i]) / 2205 + 1e-9)
    extra = extra + low_hit * 5 * np.clip((before + 25) / 10, 0, 2) + 99 * (i < 1500)
    o = np.argsort(extra)[:9]; ts, gs = times[o], 10 ** (gains[o] / 10)
    n = int(.7 * SR); pre = int(.03 * SR); lead = int(.002 * SR); seg = []
    ok_ = []
    for t in ts:
        a = int(t * SR) - pre - lead; ok_.append(a >= 0 and a + n + pre < y.shape[1])
        if ok_[-1]: seg.append(y[:, a:a + n + pre])
    room = np.median(free[o])                    # how long the clearest hits stand free of the next hit
    S = np.stack(seg); gs = gs[np.array(ok_)]
    use = int(min(.68, max(.05, room)) * SR); hop = 44; dt = hop / SR
    def env(sig, w=110):                                            # power over time, background before the hit taken off
        p = (sig ** 2).mean(1); p = nd.uniform_filter1d(p, w, axis=-1, origin=-(w // 2 - 1) + 0)
        bg = p[:, w:pre - w].mean(1); q = np.percentile((p[:, pre:pre + use] - bg[:, None]) / gs[:, None], 25, 0)     # other sounds only add: the lower side is the drum
        return np.maximum(q[::hop], 0)
    E = [env(bandsig(S, a, b), w=(400 if b <= 250 else 220 if b < 1000 else 110)) for a, b in zip(EDGES[:-1], EDGES[1:])]
    prof = [fall_times(e, dt, low_hit) for e in E]
    tot = env(S); L, _, t30 = fall_times(tot, dt, low_hit)
    top = max(p[0] for p in prof)
    # body: the strongest gliding tone below 900 Hz
    nw = 2048; mono = S.mean(1); W = np.hanning(nw); fr = np.arange(0, min(use, int(.4 * SR)) , 128)
    side = S[:, int((S[:, 1] ** 2).sum() > (S[:, 0] ** 2).sum())]; mono = side if np.corrcoef(S[:, 0].ravel(), S[:, 1].ravel())[0, 1] < .5 else mono; x = np.pad(mono[:, pre - 200:], ((0, 0), (0, nw))); Q = np.stack([np.percentile(abs(np.fft.rfft(x[:, i:i + nw] * W, 8 * nw)) ** 2 / gs[:, None], 25, 0) for i in fr])
    f = np.arange(Q.shape[1]) * SR / 8 / nw; m = (f > 35) & (f < 900); q = Q[:, m]; fm = f[m]
    pk = fm[q.argmax(1)]; pw = q.max(1); strong = pw > pw.max() * 10 ** -2
    tonal = np.array([q[i][(abs(np.log2(fm / pk[i])) < .2) | (abs(fm - pk[i]) < 32)].sum() / q[i].sum() for i in range(len(pk))])
    low = 10 ** (np.array([p[0] for p in prof[:5]]) / 10).sum() / (10 ** (np.array([p[0] for p in prof]) / 10).sum())
    body = None
    if (tonal[strong] * pw[strong]).sum() / pw[strong].sum() > .6 and low > .25:
        h_ = np.flatnonzero(strong); h_ = h_[len(h_) // 3:]; end = float(fm[q[h_].sum(0).argmax()])
        # the glide is too quick for a spectrum: read it from the zero crossings of the averaged hit
        al = mono / np.sqrt(gs)[:, None]; al = al[abs(al).max(1) > 0]; ref = al[0]
        sg = np.array([np.sign(np.dot(z, ref)) for z in al]); av = np.median(al * sg[:, None], 0)
        av = ss.sosfilt(ss.butter(2, 900, fs=SR, output='sos'), av)[pre:]
        zc = np.where(np.diff(np.sign(av[:int(.12 * SR)])) != 0)[0]; amp = abs(av).max()
        start, glide = end, 1.
        if len(zc) > 3:
            hf = SR / 2 / np.diff(zc); mid = (zc[1:] + zc[:-1]) / 2 / SR * 1000
            big = np.array([abs(av[a:b + 1]).max() for a, b in zip(zc[:-1], zc[1:])]) > .1 * amp
            hf, mid = hf[big], mid[big]; ok = (hf < 900) & (hf > end * .8)
            if ok.sum() >= 3:
                try:
                    (st, gl), _ = so.curve_fit(lambda t, s, g: end + (s - end) * np.exp(-t / g), mid[ok], hf[ok], p0=(max(end * 1.05, min(300, hf[ok].max())), 15), bounds=([end, 2], [max(500, end * 1.6), 120]), loss='soft_l1', f_scale=end * .1)
                    start, glide = st, gl
                except Exception: pass
        lo = max(25, end * .7); hi = min(1000, max(start * 1.3, end * 1.5))
        lv, t10, t3 = fall_times(env(bandsig(S, lo, hi), 400), dt, low_hit)
        body = None if lv < dB(tot.max()) - 14 else dict(start_hz=r1(start), end_hz=r1(end), glide_ms=r1(glide), db=r1(lv), t10_ms=r1(t10), t30_ms=r1(t3))
    # rings: narrow peaks above 1 kHz
    m = 4096; x = S[:, :, pre + 200:pre + 200 + min(m, use)]; x = np.pad(x * np.hanning(x.shape[-1]), ((0, 0), (0, 0), (0, m - x.shape[-1])))
    Z = np.percentile((abs(np.fft.rfft(x)) ** 2).mean(1) / gs[:, None], 25, 0); f = np.arange(len(Z)) * SR / m
    fl = nd.median_filter(Z, 81); rel = Z / (fl + 1e-20); pks = ss.find_peaks(dB(rel), height=11, distance=6)[0]; pks = pks[(f[pks] > 1000) & (f[pks] < 18000)]
    rings, eaten = [], np.zeros(10)
    for i in sorted(pks, key=lambda i: -Z[i])[:8]:
        b = int(np.searchsorted(EDGES, f[i])) - 1; lo, hi = [np.searchsorted(f, v) for v in EDGES[b:b + 2]]
        sh = Z[i - 2:i + 3].sum() / Z[lo:hi].sum()
        if sh > .04 and prof[b][0] > top - 45:
            eaten[b] += sh; rings.append([r1(f[i], 0), r1(prof[b][0] + dB(sh)), r1(prof[b][2])])
    noise = []
    for b, (lv, a, c) in enumerate(prof):
        if body and EDGES[b + 1] > body['end_hz'] * .6 and EDGES[b] < max(body['start_hz'], body['end_hz'] * 1.3):
            lv = lv - 14                                              # this band is the body's
        elif eaten[b]: lv += dB(max(.02, 1 - min(eaten[b], .98)))
        noise.append([r1(max(lv, -99)), r1(a), r1(c)] if lv > top - 48 else [-99, 10, 30])
    seg = S[:3, :, pre:pre + min(use, int(max(t30, 30) / 1000 * SR))]; hp = bandsig(seg, 200, 18000)
    l, rr, c = (hp[:, 0] ** 2).sum(), (hp[:, 1] ** 2).sum(), (hp[:, 0] * hp[:, 1]).sum()
    return dict(level_db=r1(L), length_ms=r1(t30, 0), body=body, noise=noise, rings=rings, pan_db=r1(np.clip(dB(rr) - dB(l), -12, 12)), corr=r1(c / np.sqrt(l * rr + 1e-20), 2)), low


def name_drum(s, low):
    n = np.array([10 ** (v[0] / 10) for v in s['noise']]); hi = n[7:].sum() / n.sum(); b = s['body']
    if b and b['end_hz'] < 110 and low > .5: return 'kick', True
    mid = n[3:7].sum() / n.sum()
    if hi > .5 or (hi > .3 and not b and mid < .5): return ('closed hat', True) if s['length_ms'] < 130 else ('open hat', True) if s['length_ms'] < 500 else ('cymbal', True)
    if 10 * np.log10(n[5:].sum() + 1e-12) > s['level_db'] - 20 and s['length_ms'] > 60: return 'snare or clap', True
    if hi > .06 and n[5:].sum() / n.sum() > .25: return 'snare or clap', s['length_ms'] > 70
    if b and s['length_ms'] > 60: return 'tom', False
    return 'percussion', False


# ---- notes ---------------------------------------------------------------------------------------------------------
def note_net(y22):
    s = ort.InferenceSession(BP, providers=['CPUExecutionProvider']); N, ov = 43844, 30; hop = N - ov * 256
    x = np.concatenate([np.zeros(ov * 128, np.float32), y22.astype(np.float32), np.zeros(N, np.float32)])
    W = np.stack([x[i:i + N] for i in range(0, len(y22) + ov * 128, hop) if i + N <= len(x)])[..., None]
    o = [[], [], []]; nm = [q.name for q in s.get_outputs()]
    for i in range(0, len(W), 16):
        for j, v in enumerate(s.run(None, {s.get_inputs()[0].name: W[i:i + 16]})): o[j].append(v)
    o = [np.concatenate(v) for v in o]; k = np.arange(len(y22) // 256 + 1) * 256 + ov * 128          # each frame from the window that holds it, at its true time
    w_ = np.clip((k - ov * 128) // hop, 0, len(W) - 1); j_ = np.clip(np.round((k - w_ * hop) / 256).astype(int), 0, o[0].shape[1] - 1); un = lambda v: v[w_, j_]
    by = dict(zip(nm, map(un, o))); ons, note, con = [by[f'StatefulPartitionedCall:{k}'] for k in (2, 1, 0)]      # by name, as in Basic Pitch's own code
    return note, ons, con


def unmask(XX, m, n, hop, length):
    """spectra times a gain per bin, original phase, back to audio"""
    return np.stack([librosa.istft(X * m, hop_length=hop, window=np.hanning(n), length=length) for X in XX]) / (np.sqrt(2) / np.sqrt((np.hanning(n) ** 2).sum() * n))


def decode(note, ons, lo=.27, on=.45, minlen=6):
    out = []
    for p in range(88):
        a = nd.median_filter(note[:, p], 3); o = ons[:, p]; act = a > lo
        pk = ss.find_peaks(o, height=on, distance=5)[0]; e = np.flatnonzero(np.diff(np.concatenate([[0], act, [0]])))
        for s, t in zip(e[::2], e[1::2]):
            cut = [s] + [i for i in pk if s + 4 < i < t - 3] + [t]
            for u, v in zip(cut[:-1], cut[1:]):
                if v - u >= minlen: out.append([u, v, p + 21, float(a[u:v].mean()), float(o[max(0, u - 3):u + 5].max())])
    return out


def on_disk(f, *a, block=64):
    """f(*a), worked out in blocks of rows and kept in a file, so that long tracks fit in memory"""
    q = f(*[v[:1] for v in a]); o = np.memmap(tempfile.TemporaryFile(), q.dtype, 'w+', shape=a[0].shape)
    for i in range(0, len(o), block): o[i:i + block] = f(*[v[i:i + block] for v in a])
    return o


class Evidence:
    """what speaks for a note apart from everything already found: only its partials that no other found note could have made, here and in the same place of other bars"""
    def __init__(self, P2, P4, others, bar):
        self.P2, self.P4, self.bar = P2, P4, bar; self.o = sorted(others, key=lambda k: k['t']); self.t = np.array([k['t'] for k in self.o]); self.e = np.array([k['e'] for k in self.o]); self.f = np.array([k['f0'] for k in self.o]); self.end = P2.shape[1] * 128 / SR

    def free(self, f0, t, e, struck=False, H=8):
        """struck: only notes that start together with it count against it, since an overtone that was already sounding does not come up by itself"""
        on = ((abs(self.t - t) < .1) if struck else (self.t < e - .02) & (self.e > t - .05)) if len(self.t) else np.zeros(0, bool); f = self.f[on]; f = f[abs(12 * np.log2(f / f0)) > .5] if len(f) else f; out = []
        for h in range(1, H + 1):
            if h * f0 > 9000: break
            r = h * f0 / f if len(f) else np.zeros(0); k = np.round(r); near = abs(r - k) * f < np.maximum(14, .02 * h * f0)
            if not (near & (k >= 1) & (k <= 14)).any(): out.append(h)
        return out

    def see(self, f0, t, hs, held=.25):
        """per free partial: dB it comes up at t, and dB it stands above what lies beside it"""
        j = int(t * SR / 128); a, b = int(t * SR / 512) + 2, int((t + min(held, .3)) * SR / 512) + 1
        if j < 60 or b + 2 >= self.P4.shape[1] or j + 80 > self.P2.shape[1]: return None
        up, ab = [], []
        for h in hs:
            c = h * f0 * 2048 / SR; x = self.P2[int(c - 1):int(c + 3), j - 45:j + 60].sum(0); up.append(dB(np.median(x[55:95])) - dB(np.median(x[2:34])))
            c = h * f0 * 4096 / SR; i = int(round(c)); w = 1 if h * f0 < 1200 else 2; q = self.P4[max(0, i - 9):i + 10, a:max(b, a + 2)].mean(1); m = min(i, 9); ab.append(dB(q[max(0, m - w):m + w + 1].max()) - dB(np.median(np.r_[q[:max(1, m - 3)], q[m + 4:]])))
        return np.array(up), np.array(ab)

    def starts(self, q, most=3):
        """where inside a candidate do its low partials come up together: the network often puts the start of a quiet note at the chord before or behind it"""
        a = max(60, int((q['t'] - .06) * SR / 128)); b = min(self.P2.shape[1] - 80, int((max(q['t'] + .1, q['e'] - .12)) * SR / 128)); 
        if b - a < 4: return [q['t']]
        L = []
        for h in range(1, 6):
            c = h * q['f0'] * 2048 / SR; x = dB(nd.uniform_filter1d(self.P2[int(c - 1):int(c + 3), a - 45:b + 70].sum(0), 24)); n = b - a; L.append(x[45 + 28:45 + 28 + n] - x[45 - 28:45 - 28 + n])
        m = np.sort(np.array(L), 0)[2]; pk = ss.find_peaks(np.r_[-99, m, -99], height=2.5, distance=20)[0] - 1; pk = sorted(pk, key=lambda i: -m[i])[:most]
        return [q['t']] + [float((a + i) * 128 / SR) for i in pk if abs((a + i) * 128 / SR - q['t']) > .03]

    def again(self, q, hs, struck=False):
        """best repeat period: in how many of the other bars at that distance does the same thing start in the same place"""
        best = (0, 0)
        for d in (1, 2, 4, 8):
            n = m = 0
            for k in [k for k in range(-6, 7) if k]:
                t = q['t'] + k * d * self.bar
                if t < .3 or t > self.end - .5: continue
                h2 = [h for h in hs if h in self.free(q['f0'], t, t + .2, struck)] or hs; s = self.see(q['f0'], t, h2)
                if s is None: continue
                m += 1; n += np.median(s[0]) > 2.5 and np.median(s[1]) > 6 and (s[1] > 5).mean() > .6
            if m >= 3 and n / m > best[0] / max(1, best[1]) - 1e-9 and n >= best[0] * (n / m > best[0] / max(1, best[1]) + .15): best = (n, m)
        return best

    def proof(self, q, repeats):
        """accepted only if two or more of its lowest partials start with it, stand clear, and belong to nothing else that starts there"""
        if any(k['p'] == q['p'] and min(k['e'], q['e']) - max(k['t'], q['t']) > .3 * min(q['e'] - q['t'], k['e'] - k['t']) for k in self.o): return None
        hs = self.free(q['f0'], q['t'], q['e'], True, 5); s = self.see(q['f0'], q['t'], hs) if hs and min(hs) <= 3 else None
        if s is None or np.median(s[1]) <= 5 or ((s[0] > 3) & (s[1] > 5)).sum() < 2: return None
        u = float(np.median(s[0]))
        if u <= (2 if repeats else 4): return None
        if repeats:                                                      # the same thing starting in the same place of other bars
            n, m = self.again(q, self.free(q['f0'], q['t'], q['e'], True), True); r = n / max(1, m)
            if not (r >= .3 and n >= 2 or u > 10 and m < 3): return None
        else: r = 0.
        return dict(up=u, again=r, partials=dict(zip(hs, s[0])))


def find_notes(y, yc, yn, hits, ib, late=0):
    """notes with their own share of the sound. Louder ones claim their partials first"""
    M_ = abs(np.stack([v[:, ::4] for v in stft(yc, 8192, 512)])) ** 2; tune = tuning(M_.mean((0, 2)), SR / 8192); listen = in_tune(note_net, tune)      # tuning first: the network only hears well on the keys
    r1_, n_c = heard(listen, yc, yn, y, hits, ib, tune); log('candidates', n_c, 'written', len(r1_))
    n, hop = 8192, 512; L, R = stft(yc, n, hop); X = on_disk(lambda l, r: l * r.conj(), L, R); PL, PR = on_disk(lambda l: abs(l) ** 2, L), on_disk(lambda r: abs(r) ** 2, R); del L, R
    turn = np.exp(-2j * np.pi * np.arange(n // 2 + 1) / n * late); P = on_disk(lambda l, r: (l + r) / 2, PL, PR); nb = P.shape[0]; res = on_disk(np.copy, P); df = SR / n
    n2, hop2 = 2048, 128; power = lambda l, r: (abs(l) ** 2 + abs(r) ** 2) / 2; PC = on_disk(power, *stft(yc, n2, hop2)); df2 = SR / n2
    A4 = 440 * 2 ** (tune / 12); N = []; end = y.shape[1] / SR - .1
    for t, e, p, key, name in r1_:
        if t > end or int(t * SR / hop) + 6 >= P.shape[1]: continue
        f0 = A4 * 2 ** ((p - 69) / 12); bins = []
        for h in range(1, 17):
            f = f0 * h
            if f > 16000: break
            w = max(1.6, f * (2 ** (.35 / 12) - 1) / df); c = f / df; bins.append((max(0, int(round(c - w))), min(nb, int(round(c + w)) + 1)))
        N.append(dict(t=max(0., t), e=min(max(e, t + .05), y.shape[1] / SR), p=p, conf=key, name=name, f0=f0, bins=bins, sure=key > SURE, oc=key, rise=1., jump=0.))
    span = lambda q: (min(P.shape[1] - 3, int(q['t'] * SR / hop) + 3), min(P.shape[1], max(int(q['t'] * SR / hop) + 5, int(q['e'] * SR / hop) - 3)))
    def partials(q, S):
        i, j = span(q); return np.array([np.median(S[a:b, i:j].sum(0)) for a, b in q['bins']])
    for q in N: q['raw'] = partials(q, P); q['s0'] = q['raw'][:4].sum()
    reg = lambda p: min(4, max(0, (p - 36) // 12)); usual = {}           # how strong each overtone usually is, by register: the lower side of what is seen, since other notes can only add
    for r in range(5):
        V = np.array([dB(np.r_[q['raw'], np.full(16 - len(q['raw']), 1e-14)]) - dB(q['raw'][0]) for q in N if reg(q['p']) == r and q['sure'] and q['raw'][0] > .05 * q['s0']])
        usual[r] = 10 ** ((np.percentile(V, 30, 0) + 3) / 10) if len(V) > 8 else np.full(16, 1.)
    N = sorted(N, key=lambda q: -(q['s0'] * (1 + .5 * (q['p'] < 48)))); kept = []
    for q in N:
        x = partials(q, res); c = x.copy()                               # a partial takes no more than its neighbours make plausible, the rest stays for other notes
        for h in range(1, len(x)):
            nb_ = [x[k] for k in (h - 1, h + 1, h + 2) if k < len(x)]; c[h] = min(x[h], 4 * np.exp(np.mean(np.log(np.array(nb_) + 1e-14))), usual[reg(q['p'])][h] * x[0])
        i, j = span(q)
        for (a, b), y_, c_ in zip(q['bins'], x, c): res[a:b, i - 3:j + 3] *= max(0, 1 - c_ / (y_ + 1e-20))
        q['x'] = c; q['lv'] = c.sum(); l = r_ = xx = x0 = 0
        for (a, b), w in list(zip(q['bins'], c / (x + 1e-20)))[:8]:
            l += PL[a:b, i:j].sum() * w; r_ += PR[a:b, i:j].sum() * w; xx += X[a:b, i:j].sum().real * w; x0 += (X[a:b, i:j] * turn[a:b, None].conj()).sum().real * w
        q['pan'] = float(np.clip(dB(r_ / (l + 1e-20)), -15, 15)); n_ = np.sqrt(l * r_ + 1e-20); q['corr_late'], q['corr0'] = float(xx / n_), float(x0 / n_); q['corr'] = q['corr_late']
        k = np.argsort(-c[:6])[:3]; a, b = int(q['t'] * SR / hop2), int(q['e'] * SR / hop2); ext = int(.5 * SR / hop2)      # movement over time, from its strongest partials
        e = sum(PC[int((h + 1) * q['f0'] / df2 - 1):int((h + 1) * q['f0'] / df2 + 3), max(0, a - 12):b + ext].sum(0) for h in k); q['env'] = np.minimum(e, 1e9); q['pre'] = min(12, a); kept.append(q)
    # a pitch that only passes by is not a note: it is cancelled along its path and not written down
    P4, P8 = [on_disk(power, *stft(yn, n_, 512)) for n_ in (4096, 8192)]; out, glides = [], []; trimmed = 0
    for q in kept:
        what, t, e, o = passing(q, P4, P8); i0_ = max(0, int(q['t'] / DT) + 1)
        path = lambda a, b: glides.append(dict(i=np.arange(a, b), p=69 + 12 * np.log2(q['f0'] / 440) + o[a - i0_:b - i0_], s=10.)) if b - a > 2 else None
        if what != 'still' and os.environ.get('GL'): print('GL', what, round(q['t'], 2), q['p'], round(q['conf'], 2), file=open(os.environ['GL'], 'a'))
        if what == 'glide' and q['conf'] < float(os.environ.get('GLIM', .85)): path(i0_, i0_ + len(o)); continue
        if what == 'trim':
            path(i0_, int(t / DT)) if t > q['t'] else None; path(int(e / DT), i0_ + len(o)) if e < q['e'] else None; trimmed += 1; q['t'], q['e'] = t, e
        out.append(q)
    log('only passing by', len(kept) - len(out), 'shortened to where they settle', trimmed); return sorted(out, key=lambda q: q['t']), A4, res, glides


def shape(q, dt=128 / SR):
    """attack ms, fall in dB per second while held, release ms"""
    e = dB(q['env'] + 1e-14); a = q['pre']; n = int((q['e'] - q['t']) / dt); on = e[a:a + n]
    if n < 20 or len(e) < a + n + 8: return np.nan, 0., np.nan
    pk = np.percentile(on, 90); up = np.argmax(e[max(0, a - 8):a + n] > pk - 3) - min(8, a); att = np.clip(up * dt * 1000 - 5, 2, 500) if a >= 10 and np.median(e[a - 10:a - 4]) < pk - 9 else np.nan
    i = max(up + 4, 4); j = n - 6; fall = -np.polyfit(np.arange(i, j) * dt, on[i:j], 1)[0] if j - i > 12 else 0.
    tail = nd.uniform_filter1d(e[a + n - 12:], 5); d = tail < np.median(tail[:6]) - 7; rel = np.argmax(d) * dt * 1000 * 20 / 7 if d.any() else np.nan
    return float(att), float(np.clip(fall, -5, 80)), float(np.clip(rel, 10, 1500))


def group_sounds(N, ib):
    """notes that sound alike are one sound"""
    F = []
    for q in N:
        c = np.concatenate([q['x'], np.full(16 - len(q['x']), 1e-14)]); q['rec'] = np.clip(dB(c / c.sum()), -60, 0); q['att'], q['fall'], q['rel'] = shape(q)
        cen = (np.arange(1, 17) * 10 ** (q['rec'] / 10)).sum(); wr = 10 ** (q['rec'] / 20)
        F.append(np.concatenate([np.clip(q['rec'][:6], -36, 0) / 14, [np.log2(cen) * .8, np.log2(max(.1, (q['e'] - q['t']) / ib)) * 1., 0., np.clip(q['fall'], 0, 60) / 40, q['corr'] * 1.1, q['pan'] / 8, (q['p'] - 60) / 14]]))
    F = np.nan_to_num(np.array(F), nan=0., posinf=0., neginf=0.); slot = {}
    for i, q in enumerate(N): slot.setdefault((q['p'], round(q['beat'] * 4), round(2 * np.log2(max(.1, (q['e'] - q['t']) / ib)))), []).append(i)
    for ix in slot.values(): F[ix] = np.median(F[ix], 0)                 # the same note in the same place of other bars: one common look
    if len(F) < 6: return np.zeros(len(F), int)
    sub = np.arange(len(F)) if len(F) < 2500 else np.random.default_rng(0).choice(len(F), 2500, False)
    Z = linkage(F[sub], 'ward'); D = Z[:, 2]; tries = []
    from scipy.spatial.distance import squareform
    DM = squareform(pdist(F[sub]))
    for k in range(2, 8):
        l = fcluster(Z, k, 'maxclust'); u = np.unique(l); M = np.stack([DM[:, l == c].sum(1) for c in u], 1); cnt = np.array([(l == c).sum() for c in u]); ix = np.searchsorted(u, l)
        a = M[np.arange(len(l)), ix] / np.maximum(1, cnt[ix] - 1); M2 = M / cnt; M2[np.arange(len(l)), ix] = 1e9; b = M2.min(1); s = np.mean((b - a) / np.maximum(a, b)); log('  sounds', k, round(s, 3), cnt)
        tries.append((s, l))
    bs = max(v[0] for v in tries); best = next(l for s, l in tries if s >= .88 * bs) if bs > .12 else np.ones(len(sub), int)   # the fewest sounds that explain the notes nearly as well
    C = np.stack([np.median(F[sub][best == c], 0) for c in np.unique(best)])
    return ((F[:, None] - C[None]) ** 2).sum(2).argmin(1)


def key_of(N):
    h = np.zeros(12)
    for q in N: h[q['p'] % 12] += (q['e'] - q['t']) * np.sqrt(q['lv'])
    mj = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]; mn = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
    s = sorted([(np.corrcoef(np.roll(m, k), h)[0, 1], f'{NAMES[k]} {w}') for k in range(12) for m, w in ((mj, 'major'), (mn, 'minor'))])[::-1]
    return dict(name=s[0][1], runner_up=s[1][1], sure=bool(s[0][0] - s[1][0] > .05), pitch_class_share=dict(zip(NAMES, (h / (h.sum() + 1e-9)).round(3).tolist())))


def side_delay(y, reach=.03):
    """is one side a late copy of the other? returns (samples the right side is late, how alike they are then)"""
    n = 1 << 19; q = int(reach * SR); tot = np.zeros(2 * q + 1); e = 0
    for i in range(0, y.shape[1], n // 2):
        x = y[:, i:i + n // 2]; c = np.fft.irfft(np.fft.rfft(x[1], n) * np.fft.rfft(x[0], n).conj()); tot += np.r_[c[-q:], c[:q + 1]]; e += np.sqrt((x[0] ** 2).sum() * (x[1] ** 2).sum())
    k = int(np.argmax(tot)); return (k - q, float(tot[k] / (e + 1e-12))) if tot[k] / (e + 1e-12) > .3 and tot[k] > 1.5 * tot[q] else (0, float(tot[q] / (e + 1e-12)))


def aligned(y, d):
    z = y.copy()
    if d > 0: z[1] = np.concatenate([y[1, d:], np.zeros(d)])
    if d < 0: z[0] = np.concatenate([y[0, -d:], np.zeros(-d)])
    return z


def split_levels(hits, n):
    """a group whose hits come at two clearly separate levels is two sounds, say a snare and light percussion that share a spectrum"""
    apart = set()
    for k in range(1, n):
        v = np.array([h[2] for h in hits if h[1] == k])
        if len(v) < 40: continue
        cuts = np.arange(np.percentile(v, 5), np.percentile(v, 95), .5); score = [0 if min((v > c).mean(), (v <= c).mean()) < .15 else (v > c).mean() * (v <= c).mean() * (v[v > c].mean() - v[v <= c].mean()) ** 2 for c in cuts]
        if not len(cuts) or max(score) == 0: continue
        c = cuts[int(np.argmax(score))]; a, b = v[v > c], v[v <= c]; low_ = min(((abs(v - q) < .75).sum(), q) for q in np.arange(c - 2.5, c + 2.51, .5))
        if np.median(a) - np.median(b) > 7 and low_[0] < .2 * min((abs(v - np.median(a)) < .75).sum(), (abs(v - np.median(b)) < .75).sum() * 2):
            hits = [(t, n, g, i) if q == k and g <= low_[1] else (t, q, g, i) for t, q, g, i in hits]; log('two levels in group', k, ':', (v > low_[1]).sum(), 'and', (v <= low_[1]).sum()); apart.add((k, n)); n += 1
    return hits, apart


def drop_wide(y):
    """for listening to notes only: keeps what holds its pitch"""
    n, hop = 4096, 512; X = stft(y, n, hop); A = np.sqrt((abs(X[0]) ** 2 + abs(X[1]) ** 2) / 2); H = nd.median_filter(A, (1, 17)); V = nd.median_filter(A, (27, 1)); M = H ** 2 / (H ** 2 + V ** 2 + 1e-12); M[:12] = 1
    return unmask(X, M, n, hop, y.shape[1])


def look(ya, g, first, ib, pos, late, known):
    """one search: drums, then notes, in the recording or in what is left of it"""
    # 1 drums
    D, kinds, hits = find_drums(ya, ib); hits, apart = split_levels(hits, len(kinds)); kinds = range(max([h[1] for h in hits] + [0]) + 1); snd = []
    alltimes = np.array(sorted({h[0] for h in hits})); log('hits', len(hits), 'kinds', len(kinds))
    for k in range(len(kinds)):
        h = [q for q in hits if q[1] == k]; t = np.array([q[0] for q in h]); gn = np.array([q[2] for q in h])
        if len(h) < 3: snd.append(None); continue
        nxt = np.array([min([a - q for a in alltimes if a > q + .003] or [1.]) for q in t]); alone = np.array([sum(abs(q[0] - b) < .003 for q in hits) == 1 for b in t])
        ok = abs(gn - np.median(gn)) < 6; s, low = describe_drum(ya, t, gn, np.minimum(nxt, .7) * (.1 + .9 * alone) * np.where(ok, 1, .05), nxt, k == 0); nm, sure = name_drum(s, low); nm, sure = ('kick', True) if k == 0 else (nm, sure); s = dict(id='', name=nm, sure=sure, hits=len(h), **s); snd.append(s)
    # leaks and doubles: a second 'kick' among the upper groups is the kick leaking through; two groups with the same treble are one sound
    kt = np.array([q[0] for q in hits if q[1] == 0] or [-9.]); up = lambda s: np.array([v[0] for v in s['noise'][7:]])
    for k in range(1, len(snd)):
        s = snd[k]
        if s is None: continue
        with_kick = np.mean([abs(kt - q[0]).min() < .025 for q in hits if q[1] == k])
        if with_kick > .7 and snd[0]:
            for b in range(3): s['noise'][b] = [-99, 10, 30]
            if s['body'] and snd[0]['body'] and abs(12 * np.log2(s['body']['end_hz'] / snd[0]['body']['end_hz'])) < 5: s['body'] = None
            tot = lambda s: dB(sum(10 ** (v[0] / 10) for v in s['noise'][3:])); s['level_db'] = r1(tot(s)); s['name'], s['sure'] = name_drum(s, 0.)
        elif s['name'] == 'kick' and with_kick < .5 and s['hits'] > .1 * max(q['hits'] for q in snd if q):                                        # its own hits, away from the kick: what looks like a kick in it is the bass or a kick's tail
            for b in range(2): s['noise'][b] = [-99, 10, 30]
            s['body'] = None; s['level_db'] = r1(dB(sum(10 ** (v[0] / 10) for v in s['noise']))); n_ = name_drum(s, 0.); s['name'], s['sure'] = n_ if n_[0] != 'percussion' else ('kick', False); log('not a kick after all', k, round(float(with_kick), 2), s['name'])
        if s['name'] == 'kick' and with_kick <= .7: s['name'], s['sure'] = 'tom', False      # dull, but not where the kicks are
        if with_kick > .7 and (s['name'] == 'kick' or s['hits'] < .3 * len(kt)): log('dropped, kick leak', k); snd[k] = None
    for k in sorted([k for k in range(1, len(snd)) if snd[k]], key=lambda k: snd[k]['hits']):
        for j in range(1, len(snd)):
            if j != k and (min(j, k), max(j, k)) not in apart and snd[j] and snd[j]['hits'] >= snd[k]['hits']:
                d = up(snd[k]) - up(snd[j]); 
                mid = [dB(sum(10 ** (v[0] / 10) for v in s_['noise'][3:7]) + 1e-9) - dB(sum(10 ** (v[0] / 10) for v in s_['noise'][7:]) + 1e-9) for s_ in (snd[k], snd[j])]
                if np.std(d) < 2.5 and abs(d.mean()) < 14 and (abs(mid[0] - mid[1]) < 6 or snd[k]['hits'] < .3 * snd[j]['hits']):
                    log('same sound', k, '->', j); hits = [(t, j, g + d.mean(), i) if q == k else (t, q, g, i) for t, q, g, i in hits]; snd[j]['hits'] += snd[k]['hits']; snd[k] = None; break
    if known['hits'] or known['N']:                                      # searching what is left: a kind that mostly comes with known hits is their crumbs
        kn_ = np.array(sorted(q['t'] for q in known['N']) or [-9.]); kh = np.array(sorted(h[0] for h in known['hits']) or [-9.])
        for k in range(len(snd)):
            t = np.array([h[0] for h in hits if h[1] == k])
            if snd[k] is None: continue
            on = np.mean([abs(kh - u).min() < .03 for u in t]); at = [(int(np.floor((u - first) / ib / 4)), round((u - first) / ib * 4) % 16) for u in t]; cnt = {}
            for b, s_ in at: cnt.setdefault(s_, set()).add(b)
            bars_ = len({b for b, _ in at}); again = np.mean([len(cnt[s_]) > max(2, .3 * bars_) for _, s_ in at])
            on_note = np.mean([min(abs(kn_ - u).min(), abs(kh - u).min()) < .03 for u in t])
            if on > .5 or on_note > .7 or len(t) < 12 or again < .6 or k == 0 and on > .2: log('crumbs or noise, not a new drum', k, len(t), round(float(on), 2), round(float(on_note), 2), round(float(again), 2)); snd[k] = None
        for k in range(1, len(snd)):                                     # the missed hits of a drum that is known
            if snd[k]:
                for j, o in enumerate(known['snd']):
                    if o and o['name'] != 'kick':
                        d = up(snd[k]) - up(o)
                        if np.std(d) < 3 and abs(d.mean()) < 14: log('more hits of', o['name'], snd[k]['hits']); snd[k]['same'] = j; snd[k]['shift'] = float(d.mean()); break
    # 2 notes
    hh = [h for h in hits if snd[h[1]]]
    if STEP >= 1:                                                        # below 130 Hz a drum other than a kick or tom has nothing of its own: what is there is the bass that plays along
        for k, s in enumerate(snd):
            if s and k and s['name'] not in ('kick', 'tom'):
                for b in range(2 + (s['name'] in ('closed hat', 'open hat', 'cymbal'))): s['noise'][b] = [-99, 10, 30]
                if s['body'] and s['body']['end_hz'] < 160 or 'hat' in s['name']: s['body'] = None
    kw, q_, _ = kick_low(ya, [(h[0], h[2]) for h in hh if h[1] == 0]); log('kicks alike', round(float(np.median(q_)), 2) if len(q_) else '-', 'low end subtracted as a wave' if kw is not None else 'low end taken out by level'); yk = ya if kw is None else ya - kw
    yn = drums_out(yk, [h[:3] for h in hh], {k: s['length_ms'] for k, s in enumerate(snd) if s}, floor_hz={k: 150 if k == 0 and kw is not None else 130 if k and s['name'] not in ('kick', 'tom') and STEP >= 1 else 0 for k, s in enumerate(snd) if s}, tight=STEP >= 1); yc = drop_wide(yn) if os.environ.get('WIDE', '1') == '1' else yn
    if os.environ.get('CACHE'): np.savez(os.environ['CACHE'], yn=yn.astype(np.float16), yc=yc.astype(np.float16), ya=ya.astype(np.float16), hits=np.array([h[:3] for h in hh]), names=np.array([s_['name'] if s_ else '' for s_ in snd]), first=first, ib=ib); sys.exit()
    N, A4, res, glides = find_notes(ya, yc, yn, [h[:3] for h in hh], ib, late); log('notes', len(N), 'A4', round(A4, 2))
    # repeats: a doubtful note must come back in the same place of other bars, or it goes
    P = {}
    for q in N: b, t = pos(q['t']); q['bar'], q['beat'] = b, t; P.setdefault((q['p'], round(t * 4)), set()).add(b)
    for q in N:
        near = set().union(*[P.get((q['p'], round(q['beat'] * 4) + d), set()) for d in (-1, 0, 1)]); q['rep'] = len([b for b in near if b != q['bar'] and (b - q['bar']) % 2 == 0]) + .5 * len([b for b in near if (b - q['bar']) % 2])
    if known['N']:                                                       # what is left of a known note is not a new one, nor are its overtones
        new = []
        for q in N:
            ov = [k for k in known['N'] if min(k['e'] + .15, q['e']) - max(k['t'] - .05, q['t']) > .3 * (q['e'] - q['t'])]; ratio = [q['f0'] / k['f0'] for k in ov]
            same = any(abs(12 * np.log2(v)) < .6 for v in ratio); over = [abs(k['t'] - q['t']) < .07 for k, v in zip(ov, ratio) if v > 1.5 and abs(12 * np.log2(v / round(v))) < .4]; under = any(1 / v > 1.5 and abs(12 * np.log2(1 / v / round(1 / v))) < .4 for v in ratio)
            if same or any(over) or (over and q['conf'] < .5) or (under and not q['sure']) or q['lv'] < known['top'] * 1e-4 or not (q['sure'] and q['conf'] > .45 and q['oc'] > .35 and q['rise'] > .5): continue
            new.append(q)
        log('new notes', len(new), 'of', len(N)); N = new
    return hh, snd, N, yn, A4, res, D, glides, []


def stage(name, z, known, ya, late, t0):
    """a point on the cost curve; with --background also the sound that is left at this point"""
    log('STAGE', name, 'seconds', round(time.time() - t0, 1), 'hits', len(known['hits']), 'notes', len(known['N']), 'left dB', round(float(dB((z ** 2).mean()) - dB((ya ** 2).mean())), 2))
    if '--background' in sys.argv:
        import soundfile as sf, pickle
        o = sys.argv[sys.argv.index('--background') + 1]; sf.write(f'{o}_{name}.wav', aligned(z, -late).T, SR, subtype='FLOAT')
        pickle.dump(dict(hits=[(h[0], h[1], h[2]) for h in known['hits']], names=[s['name'] for s in known['snd']], N=[{k: q[k] for k in ('t', 'e', 'p', 'sure', 'stage')} for q in known['N']]), open(f'{o}_{name}.pk', 'wb'))


def line_notes(z, L_, known, A4, pos):
    """pitch lines as notes, only those that are not the rest of a note already known, or its octave or overtone"""
    P = sum(abs(x) ** 2 for x in spec(z, 4096, 512)) / 2; out = []; df = SR / 4096
    for q in [q for l in L_ for q in [dict(v, line=l) for v in notes_of([l])]]:
        q['p'] = int(round(np.median(q['path']) - 12 * np.log2(A4 / 440))); q['f0'] = f0 = 440 * 2 ** ((np.median(q['path']) - 69) / 12); ov = [k for k in known['N'] if min(k['e'] + .15, q['e']) - max(k['t'] - .05, q['t']) > .3 * (q['e'] - q['t'])]
        if any(abs(12 * np.log2(v / max(1, round(v)))) < .5 for k in ov for v in (max(f0 / k['f0'], k['f0'] / f0),)): q['line']['ours'] = True; continue
        a, b = int(q['t'] * SR / 512), max(int(q['t'] * SR / 512) + 3, int(q['e'] * SR / 512)); c = [h * f0 / df for h in range(1, 17) if h * f0 < 16000]
        band = lambda i, j: np.stack([P[int(v - 2):int(v + 3), i:j].sum(0) for v in c]); x = np.median(band(a, b), 1)
        beside = np.median(np.stack([P[max(0, int(v - 7)):max(1, int(v - 3)), a:b].sum(0) + P[int(v + 4):int(v + 8), a:b].sum(0) for v in c]), 1) * 5 / 8; there = x > 6 * beside
        if len(there) < 6 or not there[0] or there[[2, 4]].sum() < 2 or there[:6].sum() < 4 or x[0] < .02 * x.sum(): continue     # it must be heard at its own pitch and in its odd overtones, or it is an octave out
        k = np.argsort(-x[:6])[:3]; pre = min(3, a)
        q.update(x=x, lv=float(x.sum()), env=np.repeat(band(a - pre, min(P.shape[1], b + 40))[k].sum(0), 4), pre=pre * 4, sure=bool(q['s'] > 8 and q['e'] - q['t'] > .15), conf=min(.9, q['s'] / 15), oc=0., rise=1., jump=0., rep=0, pan=0., corr=1., corr0=1., corr_late=1., f0=f0)
        if q['lv'] < known['top'] * 1e-4: continue
        q.pop('line')['ours'] = True
        if q['whole']: continue
        q['bar'], q['beat'] = pos(q['t']); out.append(q)
    return out


def analyse(path, grid):
    y, _ = librosa.load(path, sr=SR, mono=False); y = np.atleast_2d(y); y = np.vstack([y, y]) if len(y) == 1 else y
    g = grid[0]; ib = 60 / g['bpm']; first = g['time']; log('grid', first, g['bpm'], g['sure'])
    def pos(t):
        b = (t - first) / ib; return int(np.floor((b + .02) / 4)) + 1, r1((b + .02) % 4 - .02 + 1, 3)
    late, alike = side_delay(y); ya = aligned(y, late); log('right side late by', late, 'samples; alike', round(alike, 2))
    z = ya; known = dict(hits=[], snd=[], N=[], top=0.); rounds = int(os.environ.get('ROUNDS', 1)); t0 = time.time()
    for r in range(rounds):
        hh, snd, N, yn, A4_, res, D_, gl_, gh_ = look(z, g, first, ib, pos, late, known); D = D if r else D_; A4 = A4 if r else A4_
        z = notes_out(yn, N + gh_)    # a low 'note' with nothing of its own is other notes' sound: cancelled, not written down
        new = {}
        for k, s in enumerate(snd):
            if s:
                if 'same' in s: new[k] = (s['same'], s['shift'])
                else: new[k] = (len(known['snd']), 0.); known['snd'].append(s)
        known['hits'] += [(t, new[k][0], gn + new[k][1], i) for t, k, gn, i in hh]; known['N'] += N; known['top'] = known['top'] or np.percentile([q['lv'] for q in N] or [1], 95)
        for q in N: q['stage'] = f'{r + 1}a'
        stage(f'{r + 1}a', z, known, ya, late, t0)
        if os.environ.get('LINES', '1') == '1':
            L_ = find_lines(z); S_ = line_notes(z, L_, known, A4, pos); L_ = [l for l in L_ if l.get('ours')] + gl_; z = lines_out(z, L_); known['N'] += S_; log('pitch lines', len(L_), 'new notes', len(S_))
            for q in S_: q['stage'] = f'{r + 1}b'
            stage(f'{r + 1}b', z, known, ya, late, t0)
            z, took, tones = overtones_out(z, known['N']); log('overtones of known sounds', took, 'of', tones, 'tones left'); stage(f'{r + 1}c', z, known, ya, late, t0)
        if r and len(hh) + len(N) < 8: break
    hh, snd, N = sorted(known['hits']), known['snd'], sorted(known['N'], key=lambda q: q['t'])
    for s in snd: s.pop('same', None)
    cnt = {}; letters = iter('ABCDEFGHIJK')
    order = {'kick': 0, 'snare or clap': 1, 'closed hat': 2, 'open hat': 3, 'cymbal': 4, 'tom': 5, 'percussion': 6}
    for s in snd:
        if s:
            cnt[s['name']] = cnt.get(s['name'], 0) + 1; s['id'] = s['name'].replace(' ', '_') + ('' if cnt[s['name']] == 1 and s['name'] != 'percussion' else f"_{cnt[s['name']]}")
    ok = [k for k, s in enumerate(snd) if s]
    for k in ok: log(snd[k]['id'], json.dumps(snd[k]))
    lab = group_sounds(N, ib); sounds = []; notes = []
    keep = []
    for c in sorted(set(lab), key=lambda c: np.median([q['p'] for q, l in zip(N, lab) if l == c])):
        Q = [q for q, l in zip(N, lab) if l == c]; w = [q for q in Q if q['sure']] or Q
        rec = np.array([q['rec'] for q in w]); rec = rec - dB((10 ** (rec[:, :4] / 10)).sum(1))[:, None]; rec = np.percentile(rec, 45, 0); rec -= rec.max(); rec = np.where(rec < -58, -60, rec)
        strong = int((rec > -30).sum()); med = lambda k: float(np.median([q[k] for q in w])); mp = med('p')
        def some(k, other, pc):                                          # only from notes where it can be seen
            v = [q[k] for q in w if np.isfinite(q[k])]; return float(np.percentile(v, pc)) if len(v) > 5 else other
        sounds.append(dict(id='sound_' + 'ABCDEFGHIJ'[len(sounds)], harmonics='few' if strong <= 3 else 'some' if strong <= 7 else 'many', recipe_db=[r1(v) for v in rec], fall_db_s=r1(med('fall')), release_ms=r1(some('rel', 80, 40), 0)))
        for q in Q: notes.append(dict(sound=sounds[-1]['id'], time=r1(q['t'], 4), held=r1(q['e'] - q['t'], 3), attack_ms=r1(q['att']) if np.isfinite(q['att']) and q['att'] < 500 * (q['e'] - q['t']) else None, pitch=q['p'], hz=r1(q['f0'], 2), note=f"{NAMES[q['p'] % 12]}{q['p'] // 12 - 1}", db=r1(dB(q['lv']) + max(0, med('fall')) * min(q['e'] - q['t'], 1.) / 2), sure=q['sure']))
    notes.sort(key=lambda q: (q['time'], q['pitch']))
    # 3 what is still unaccounted for: clear hits without a drum, steady notes without a name
    left_ = stft(z, 8192, 512); res = (abs(left_[0]) ** 2 + abs(left_[1]) ** 2) / 2
    ht = np.array(sorted([h[0] for h in hh] + [q['time'] for q in notes]) or [-9.]); pk, d_ = D.onsets(); tk = pk * D.HOP / SR; lv_ = np.array([D.patch(i).sum(0).max() for i in pk]); big = lv_ > np.percentile(lv_, 90) * .1
    log('left over: clear hits', int(sum(abs(ht - t).min() > .035 for t in tk[big])), 'of', int(big.sum()))
    tot_ = (y ** 2).mean(1).mean(); log('left over: pitched share', round(float(res[8:].mean(1).sum() / tot_), 3))
    st_ = res[20:1500:].astype(np.float32); st_ = np.stack([st_[:, i:i + 40].min(1) for i in range(0, st_.shape[1] - 40, 20)], 1); base_ = nd.median_filter(st_, (61, 1)); hot = (st_ > 30 * base_) & (st_ > np.percentile(P_all(y), 99) * 1e-3); log('left over: half-seconds with a steady tone', round(float(hot.any(0).mean()), 3))
    for s_ in snd:
        if s_: [s_.pop(k_, None) for k_ in ('pan_db', 'corr', 'hits', 'length_ms')]
    return dict(format='track-representation 0.3', duration=r1(y.shape[1] / SR, 3), grid=grid,
                drums=dict(band_edges_hz=EDGES, sounds=[snd[k] for k in ok], hits=[[r1(t, 4), snd[k]['id'], r1(gn)] for t, k, gn, _ in sorted(hh)]), sounds=sounds, notes=notes)


def P_all(y):
    L, R = stft(y, 8192, 4096); return (abs(L) ** 2 + abs(R) ** 2) / 2


if __name__ == '__main__':
    R = analyse(sys.argv[1], json.load(open(sys.argv[2]))); json.dump(R, open(sys.argv[3], 'w'), separators=(',', ':'))
