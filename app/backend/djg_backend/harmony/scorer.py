"""Section-by-section harmonic scores, the same numbers as app/ui/vendor/score2.js (Normal `s`, Strict `st`), computed in
bulk. Checked against score2.js on 606,586 section pairs from 30 tracks: every value identical (see tests).

How it stays fast (optimisation log: docs in the project's optimisation/README.md):
- roughness a.K_k.b is bilinear, and rel() only needs the sum over the 12 transpositions and transposition 0, so each
  window or section is multiplied by two 36x36 kernels once per track; a pair of windows is then two dot products;
- the 2-bar windows are shared by all four grids;
- everything that depends on one track only is made once (Track);
- for the Harmony filter, Strict is never above Normal, so section pairs whose Normal can't beat the best Strict found
  so far are skipped, and window pairs are only scored when visited (about 12% of them)."""
import math
import numpy as np
from numba import njit

P = dict(ks=3, km=.5, kt=8, prop=3, mid=50, span=45, win=8, pct=.1, safe=90, e0=.12)
GRIDS = (4, 8, 16, 32)


def _hz(m):
    return 440 * 2 ** ((m - 69) / 12)


def _g(f1, f2):
    fm = (f1 + f2) / 2
    cb = 1.72 * fm ** .65
    y = abs(f1 - f2) / cb
    if y > 1.2:
        return 0.0
    z = y / .25
    return (z * math.exp(1 - z)) ** 2


_K = None


def kernels():
    """score2.js kernels(0): K[k][X][Y], roughness of note X of A against note Y of B transposed up k. Returns the sum
    over k and k=0, which is all rel() needs. Made once per process (about a second)."""
    global _K
    if _K is not None:
        return _K
    OCT = [60, 60, 60]
    NH = 6
    Ks = np.zeros((12, 36, 36))
    for k in range(12):
        for X in range(36):
            mx = OCT[X // 12] + X % 12
            fx = _hz(mx)
            for Y in range(36):
                if X < 12 and Y < 12:
                    continue                                    # P.bb = 0
                q = Y // 12
                my = OCT[q] + (Y % 12 + k) % 12
                p0 = X // 12
                up = q > p0
                dn = q < p0
                y0 = my + 12 if my < mx - .5 else my
                places = [y0] if up else [y0 - 12] if dn else ([my, my - 12 if my > mx else my + 12] if abs(my - mx) > .5 else [my])
                d = 0.0
                for m in places:
                    fy = _hz(m)
                    for i in range(1, NH + 1):
                        for j in range(1, NH + 1):
                            d += _g(i * fx, j * fy) / (i * j)
                Ks[k, X, Y] = d / len(places)
    _K = np.ascontiguousarray(np.stack([Ks.sum(0), Ks[0]]))       # 2 x 36 x 36
    return _K


def vecs(R):
    """score.js prep(): each beat's 3 x 12 note levels -> 36 salience values times the beat's weight."""
    R = np.asarray(R, float).reshape(-1, 3, 12)
    if not len(R):
        return np.zeros((0, 36))
    s = np.sort(R, axis=2)
    md = (s[:, :, 5] + s[:, :, 6]) / 2
    u = np.maximum(0, R - md[:, :, None] - 3)
    nb = np.maximum(np.roll(u, -1, axis=2), np.roll(u, 1, axis=2))
    with np.errstate(divide='ignore', invalid='ignore'):
        f = np.clip((u / nb - .6) / .4, 0, 1)
    v = np.where(u >= nb, u, u * np.nan_to_num(f))
    tot = v.reshape(len(v), -1).sum(1)
    v = np.where(tot[:, None, None] > 0, v / np.where(tot > 0, tot, 1)[:, None, None], v)
    ts = np.sort(tot)
    p80 = ts[int(len(ts) * .8)] or 1
    w = np.minimum(1, tot / p80)
    return v.reshape(len(v), 36) * w[:, None]


_SC_ALL = [('major', [0, 2, 4, 5, 7, 9, 11]), ('natural minor', [0, 2, 3, 5, 7, 8, 10]), ('harmonic minor', [0, 2, 3, 5, 7, 8, 11]),
           ('melodic minor', [0, 2, 3, 5, 7, 9, 11]), ('dorian', [0, 2, 3, 5, 7, 9, 10]), ('mixolydian', [0, 2, 4, 5, 7, 9, 10]),
           ('lydian', [0, 2, 4, 6, 7, 9, 11]), ('phrygian', [0, 1, 3, 5, 7, 8, 10])]
# agreed 19 Dec 2026: only the purist scales count as a common scale (the 4 modes are dropped); score2.js used all 8
SCALES = ('major', 'natural minor', 'harmonic minor', 'melodic minor')
_PRI = {'major': .004, 'natural minor': .004, 'dorian': .002, 'mixolydian': .002}


def use_scales(names):
    """(re)build the scale tables: one row per root and scale, in score2.js's order (root-major)"""
    global MASK, PRV, ROOT, OUT
    sc = [(n, iv) for (n, iv) in _SC_ALL if n in names]
    MASK = np.zeros((12 * len(sc), 12))
    PRV = np.zeros(12 * len(sc))
    ROOT = np.zeros(12 * len(sc), int)
    for r in range(12):
        for si, (n, iv) in enumerate(sc):
            i = r * len(sc) + si
            for x in iv:
                MASK[i, (r + x) % 12] = 1
            PRV[i] = _PRI.get(n, 0)
            ROOT[i] = r
    OUT = 1 - MASK


use_scales(SCALES)


def _scale_out(c):
    """bestScale(c).out for each row of c: energy outside the chosen scale"""
    o = c @ OUT.T - PRV[None, :] - .001 * c[:, ROOT]
    b = np.argmin(o, axis=1)
    return (c * OUT[b]).sum(1)


def _fold(v):
    c = v[..., :12] + v[..., 12:24] + v[..., 24:]
    t = c.sum(-1, keepdims=True)
    return c / np.where(t == 0, 1, t)


_KK_MA = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KK_MI = np.array([6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_ROTS = np.array([np.array([pr[(k - r + 12) % 12] for k in range(12)]) for r in range(12) for pr in (_KK_MA, _KK_MI)])


def _corr(a, b):
    ma = a.sum() / 12
    mb = b.sum() / 12
    n = ((a - ma) * (b - mb)).sum()
    da = ((a - ma) ** 2).sum()
    db = ((b - mb) ** 2).sum()
    return n / math.sqrt(da * db) if da and db else 0


def _keyfit(c):
    c = np.asarray(c, float)
    qs = np.array([_corr(c, rot) for rot in _ROTS])
    p = np.exp(P['kt'] * (qs - qs.max()))
    lo = _ROTS.min(1, keepdims=True)
    hi = _ROTS.max(1, keepdims=True)
    return (p[:, None] * (_ROTS - lo) / (hi - lo)).sum(0) / p.sum()


def _th(x):
    """score2.js rough() skips note values below 1e-4 on either side; zeroing them is the same"""
    return np.where(x < 1e-4, 0, x)


def without_bass(det, notes=True):
    """The track as heard with its low end cut (agreed 19 Dec 2026: the playing track is scored without its bass, against
    the whole incoming track, as in a bass swap). Bass register zeroed, each section's notes (chroma) recomputed the way
    postprocess.merge() does, from mids and highs only (notes=False skips that). The scores use Track(det, nobass=True)."""
    R = np.asarray(det['R'], float).reshape(-1, 3, 12).copy()
    R[:, 0, :] = 0
    if not notes:
        return dict(det, R=R.tolist())
    ph = {}
    for L, ps in (det.get('phrases') or {}).items():
        out = []
        for p in ps:
            q = dict(p)
            seg = R[p['b0'] * 4:p['b1'] * 4]
            if len(seg):
                c = np.clip(seg - np.median(seg, 2, keepdims=True), 0, None).sum((0, 1))
                q['chroma'] = [round(x, 3) for x in c / (c.max() + 1e-9)]
            out.append(q)
        ph[L] = out
    return dict(det, R=R.tolist(), phrases=ph)


class Track:
    """Everything about one track that the scores need, made once from its analysis detail (R and phrases)."""

    def __init__(self, det, grids=GRIDS, loader=None, nobass=False):
        """loader: if given, the per-beat vectors are dropped after setup (memory) and loader() gives the detail again
        in the rare case a section shorter than 2 bars needs them.
        nobass: the playing track with its bass cut, as in a bass swap (agreed 19 Dec 2026): bass register zeroed and
        section notes recomputed (without_bass); the whole track is still read for the chord fit's baseline (Bm)."""
        K = kernels()
        W = P['win']
        self.nobass = nobass
        Vk = vecs(det['R'])                                # the whole track, for the bars' own roughness (Bm)
        if nobass:
            det = without_bass(det)
        self.V = vecs(det['R']) if nobass else Vk
        self.n = len(self.V)
        self.vmean = _th(self.V.mean(0)) if self.n else np.zeros(36)    # the whole track, for bassclash.py
        self.phrases = det.get('phrases') or {}
        cs = np.vstack([np.zeros((1, 36)), np.cumsum(self.V, 0)]) if self.n else np.zeros((1, 36))
        self.cs = cs
        ja = np.arange(0, max(0, self.n - W) + 1, 4) if self.n >= W else np.zeros(0, int)
        WA = (cs[ja + W] - cs[ja]) / W if len(ja) else np.zeros((0, 36))
        # as the playing track: each 2-bar window times the two kernels
        self.M2 = np.ascontiguousarray(np.stack([_th(WA) @ K[0], _th(WA) @ K[1]])) if len(WA) else np.zeros((2, 0, 36))
        self.eA = WA.sum(1)
        # as the incoming track: windows at every bar, plus each section's wrapped last windows; column lists per grid
        WBl = [WA]
        off = len(WA)
        self.cols = {}
        self.sec = {}
        for g in grids:
            S = self.secs(g)
            if S is None:
                continue
            cols, cofs = [], [0]
            for (i, n) in S:
                if n >= W:
                    for u in range(0, n, 4):
                        if u + W > n:
                            idx = [i + ((x - i) % n) for x in range(i + u, i + u + W)]
                            WBl.append(self.V[idx].mean(0, keepdims=True))
                            cols.append(off)
                            off += 1
                        else:
                            cols.append((i + u) // 4)
                cofs.append(len(cols))
            self.cols[g] = (np.array(cols, np.int64), np.array(cofs, np.int64))
            self.sec[g] = self._sec(g, S, K, W)
        # per bar (4 beats), for the bar-by-bar scores (barscore.py)
        nbars = self.n // 4
        Bv = _th(self.V[:nbars * 4].reshape(nbars, 4, 36).mean(1)) if nbars else np.zeros((0, 36))
        self.Bv = np.ascontiguousarray(Bv)
        self.Be = Bv.sum(1)
        with np.errstate(divide='ignore', invalid='ignore'):        # each bar against itself, per unit energy
            self.Bs = np.nan_to_num(np.einsum('iz,iz->i', Bv @ K[1], Bv) / self.Be ** 2) if nbars else np.zeros(0)
        # each bar's mids and highs against the whole bar (its own bass included), per unit energy: the chord fit's
        # baseline in a bass swap, the same shape as what it is compared with (the cut playing track's mids and highs
        # against the whole incoming track), so a track over itself still scores as perfect (fixed 20 Dec 2026)
        if nbars:
            Vf = Vk[:nbars * 4].reshape(nbars, 4, 36).mean(1)
            Vc = (self.V if nobass else vecs(without_bass(det, notes=False)['R']))[:nbars * 4].reshape(nbars, 4, 36).mean(1)
            Vf, Vc = _th(Vf), _th(Vc)
            with np.errstate(divide='ignore', invalid='ignore'):
                self.Bm = np.nan_to_num(np.einsum('iz,iz->i', Vc @ K[1], Vf) / (Vc.sum(1) * Vf.sum(1)))
        else:
            self.Bm = np.zeros(0)
        if nobass:
            self.Bs = self.Bm
        # drums only (agreed 20 Dec 2026): sections where no bar of the whole track has notes (every bar below e0, the
        # level at which a bar is scored at all). Marked in the strips and left out of the harmony scores.
        Bef = _th(Vk[:nbars * 4].reshape(nbars, 4, 36).mean(1)).sum(1) if nbars else np.zeros(0)
        self.drums = {}
        self.BK = np.ascontiguousarray(np.stack([Bv @ K[0], Bv @ K[1]])) if nbars else np.zeros((2, 0, 36))
        self.secs_bars = {}
        for g in grids:
            ps = self.phrases.get(str(g))
            if ps is not None:
                self.secs_bars[g] = [(min(p['b0'], nbars), max(0, min(p['b1'], nbars) - min(p['b0'], nbars))) for p in ps]
                self.drums[g] = [bool(n == 0 or (Bef[a:a + n] < P['e0']).all()) for (a, n) in self.secs_bars[g]]
        WB = np.vstack(WBl)
        self.eB = WB.sum(1)
        self.WB = np.ascontiguousarray(_th(WB))
        # only what the scores need stays (memory: the background job keeps every track)
        del self.cs, self.phrases
        self._loader = loader
        if loader is not None:
            del self.V                                     # only the rare short-section case reads the beats again

    def beats(self):
        if 'V' in self.__dict__:
            return self.V
        d = self._loader()
        return vecs(without_bass(d)['R'] if self.nobass else d['R'])

    def secs(self, g):
        """(first beat, beats) of each section at grid g; None if the grid is missing"""
        ps = self.phrases.get(str(g))
        if ps is None:
            return None
        out = []
        for p in ps:
            i = min(p['b0'] * 4, self.n)
            out.append((i, max(0, min((p['b1'] - p['b0']) * 4, self.n - i))))
        return out

    def _sec(self, g, S, K, W):
        cs = self.cs
        ps = self.phrases[str(g)]
        a = np.array([(cs[i + n] - cs[i]) / max(1, n) for (i, n) in S]).reshape(len(S), 36)
        ca = _fold(a)
        ch = np.array([p['chroma'] for p in ps], float).reshape(len(S), 12)
        sm = ch.sum(1)
        sm = np.where(sm == 0, 1, sm)
        f = np.array([_keyfit(p['chroma']) for p in ps]).reshape(len(S), 12)
        PO = ca @ OUT.T                                    # energy outside each scale
        Q2 = np.ascontiguousarray(PO - .001 * ca[:, ROOT] - PRV)
        n = np.array([n for (_, n) in S], np.int64)
        return dict(
            k=len(S), n=n, i0=np.array([i for (i, _) in S], np.int64),
            short=bool(((n > 0) & (n < W)).any()), empty=(n <= 0),
            M2=np.ascontiguousarray(np.stack([_th(a) @ K[0], _th(a) @ K[1]])), aT=np.ascontiguousarray(_th(a).T),
            e=a.sum(1), PO=np.ascontiguousarray(PO), Q2=Q2, Qo=np.ascontiguousarray(np.argsort(Q2, axis=1, kind='stable')),
            Qmin=Q2.min(1) if len(S) else np.zeros(0), o=_scale_out(ca) if len(S) else np.zeros(0),
            f1=np.ascontiguousarray(1 - f), chn=np.ascontiguousarray(ch / sm[:, None]), sf=(ch * (1 - f)).sum(1) / sm,
            ra0=np.array([i // 4 for (i, _) in S], np.int64), ran=np.array([((m - W) // 4 + 1) if m >= W else 0 for m in n], np.int64))


@njit(cache=True)
def _relc(M, x, y, prop):
    m = M[0, x, y] / 12
    r0 = M[1, x, y]
    c = prop * (m - r0) / (m if m != 0 else 1.0)
    return min(1.0, max(-1.0, c))


@njit(cache=True)
def _wcell(MA, WB, r, c, prop):
    m = 0.0
    r0 = 0.0
    for z in range(36):
        w = WB[c, z]
        m += MA[0, r, z] * w
        r0 += MA[1, r, z] * w
    m /= 12
    cc = prop * (m - r0) / (m if m != 0 else 1.0)
    return min(1.0, max(-1.0, cc))


@njit(cache=True)
def _kth(buf, n, k):
    lo = 0
    hi = n - 1
    while True:
        if lo == hi:
            return buf[lo]
        p = buf[(lo + hi) // 2]
        i = lo
        j = hi
        while i <= j:
            while buf[i] < p:
                i += 1
            while buf[j] > p:
                j -= 1
            if i <= j:
                t = buf[i]
                buf[i] = buf[j]
                buf[j] = t
                i += 1
                j -= 1
        if k <= j:
            hi = j
        elif k >= i:
            lo = i
        else:
            return buf[k]


@njit(cache=True)
def _normal(Msec, aeA, aeB, QA, QB, QAo, QBmin, POA, POB, oA, oB, fA, fB, chA, chB, sfA, sfB, emA, emB,
            e0, mid, span, safe, prop, km, ks):
    """Normal score of every section pair, and the key factor kf that Strict reuses"""
    nx = aeA.shape[0]
    ny = aeB.shape[0]
    s = np.empty((nx, ny))
    kf = np.empty((nx, ny))
    for x in range(nx):
        for y in range(ny):
            if emA[x] or emB[y]:
                s[x, y] = safe
                kf[x, y] = 1.0
                continue
            C = _relc(Msec, x, y, prop)
            te = min(1.0, min(aeA[x], aeB[y]) / e0)
            # best common scale: the first of the scales with the least energy outside (scales tried in order of A's part)
            bi = 0
            bv = 1e18
            mB = QBmin[y]
            for t in range(QAo.shape[1]):
                q = QAo[x, t]
                qa = QA[x, q]
                if qa + mB > bv:
                    break
                v = qa + QB[y, q]
                if v < bv or (v == bv and q < bi):
                    bv = v
                    bi = q
            extra = max(0.0, .5 * (POA[x, bi] + POB[y, bi]) - .5 * (oA[x] + oB[y]))
            mb = 0.0
            ma = 0.0
            for z in range(12):
                mb += fA[x, z] * chB[y, z]
                ma += chA[x, z] * fB[y, z]
            mis = max(0.0, ((mb - sfB[y]) + .5 * (ma - sfA[x])) / 1.5)
            k = max(0.0, 1 - km * mis) * max(0.0, 1 - ks * extra)
            kf[x, y] = k
            s[x, y] = te * (mid + span * C) * k + (1 - te) * safe
    return s, kf


@njit(cache=True)
def _strict1(MA, WB, eA, eB, Wc, kfv, sv, r0, rn, cols, c0, c1, e0, mid, span, safe, pct, prop, buf):
    n = 0
    for r in range(r0, r0 + rn):
        if eA[r] < e0 * .5:
            continue
        for qq in range(c0, c1):
            c = cols[qq]
            if eB[c] < e0 * .5:
                continue
            w = Wc[r, c]
            if np.isnan(w):
                w = _wcell(MA, WB, r, c, prop)
                Wc[r, c] = w
            tw = min(1.0, min(eA[r], eB[c]) / e0)
            buf[n] = tw * (mid + span * w) * kfv + (1 - tw) * safe
            n += 1
    lo = _kth(buf, n, int(n * pct)) if n else sv
    return min(sv, (sv + lo) / 2)


@njit(cache=True)
def _strict_all(s, kf, MA, WB, eA, eB, Wc, ra0, ran, cols, cofs, e0, mid, span, safe, pct, prop):
    nx, ny = s.shape
    st = np.empty((nx, ny))
    buf = np.empty(Wc.shape[0] * Wc.shape[1] + 1)
    for x in range(nx):
        for y in range(ny):
            if ran[x] == 0 or cofs[y + 1] == cofs[y]:
                st[x, y] = s[x, y]
            else:
                st[x, y] = _strict1(MA, WB, eA, eB, Wc, kf[x, y], s[x, y], ra0[x], ran[x], cols, cofs[y], cofs[y + 1],
                                    e0, mid, span, safe, pct, prop, buf)
    return st


@njit(cache=True)
def _harm(s, kf, MA, WB, eA, eB, Wc, ra0, ran, cols, cofs, e0, mid, span, safe, pct, prop):
    """Harmony filter values: for each section of B its best rounded score over all sections of A, averaged"""
    nx, ny = s.shape
    buf = np.empty(Wc.shape[0] * Wc.shape[1] + 1)
    done = np.zeros(nx, np.bool_)
    sumN = 0.0
    sumS = 0.0
    for y in range(ny):
        mxN = 0.0
        for x in range(nx):
            v = np.floor(s[x, y] + .5)
            if v > mxN:
                mxN = v
        sumN += mxN
        b = 0.0
        for x in range(nx):
            done[x] = False
        for it in range(nx):
            x = -1
            bs = -1e18
            for xx in range(nx):
                if not done[xx] and s[xx, y] > bs:
                    bs = s[xx, y]
                    x = xx
            done[x] = True
            if np.floor(s[x, y] + .5) <= b:
                break                                   # rounded Strict <= rounded Normal: nothing left can beat b
            if ran[x] == 0 or cofs[y + 1] == cofs[y]:
                v = s[x, y]
            else:
                v = _strict1(MA, WB, eA, eB, Wc, kf[x, y], s[x, y], ra0[x], ran[x], cols, cofs[y], cofs[y + 1],
                             e0, mid, span, safe, pct, prop, buf)
            v = np.floor(v + .5)
            if v > b:
                b = v
        sumS += b
    return sumN / ny, sumS / ny


def _short_strict(A, B, DA, DB, x, y, sv, kfv):
    """score2.js strict for a section pair where either side is shorter than 2 bars (its window shrinks to fit)"""
    K = kernels()
    e0, mid, span, safe, pct, prop = P['e0'], P['mid'], P['span'], P['safe'], P['pct'], P['prop']
    ia, nA, ib, nB = int(DA['i0'][x]), int(DA['n'][x]), int(DB['i0'][y]), int(DB['n'][y])
    W = min(P['win'], nA, nB)
    cs = []
    VA, VB = A.beats(), B.beats()
    for t in range(0, nA - W + 1, 4):
        wa = VA[ia + t:ia + t + W].mean(0)
        if wa.sum() < e0 * .5:
            continue
        ka = np.stack([_th(wa) @ K[0], _th(wa) @ K[1]])
        for u in range(0, nB, 4):
            wb = VB[[ib + ((i - ib) % nB) for i in range(ib + u, ib + u + W)]].mean(0)
            if wb.sum() < e0 * .5:
                continue
            m = (ka[0] @ _th(wb)) / 12
            r0 = ka[1] @ _th(wb)
            c = min(1.0, max(-1.0, prop * (m - r0) / (m if m != 0 else 1.0)))
            tw = min(1.0, min(wa.sum(), wb.sum()) / e0)
            cs.append(tw * (mid + span * c) * kfv + (1 - tw) * safe)
    cs.sort()
    lo = cs[int(len(cs) * pct)] if cs else sv
    return min(sv, (sv + lo) / 2)


def _grid(A, B, g):
    DA, DB = A.sec.get(g), B.sec.get(g)
    if DA is None or DB is None:
        return None
    s, kf = _normal(DA['M2'] @ DB['aT'], DA['e'], DB['e'], DA['Q2'], DB['Q2'], DA['Qo'], DB['Qmin'], DA['PO'], DB['PO'],
                    DA['o'], DB['o'], DA['f1'], DB['f1'], DA['chn'], DB['chn'], DA['sf'], DB['sf'], DA['empty'], DB['empty'],
                    P['e0'], P['mid'], P['span'], P['safe'], P['prop'], P['km'], P['ks'])
    return DA, DB, s, kf


def _args():
    return P['e0'], P['mid'], P['span'], P['safe'], P['pct'], P['prop']


def _fix_short(A, B, DA, DB, s, kf, st):
    if DA['short'] or DB['short']:
        W = P['win']
        for x in range(DA['k']):
            for y in range(DB['k']):
                if DA['empty'][x] or DB['empty'][y]:
                    continue
                if DA['n'][x] < W or DB['n'][y] < W:
                    st[x, y] = _short_strict(A, B, DA, DB, x, y, s[x, y], kf[x, y])
    return st


def pair_scores(A, B, grids=GRIDS):
    """{grid: (Normal, Strict)}: unrounded score matrices, every section of A (rows) against every section of B (cols)"""
    res = {}
    Wc = np.full((A.M2.shape[1], B.WB.shape[0]), np.nan)
    for g in grids:
        r = _grid(A, B, g)
        if r is None:
            res[g] = None
            continue
        DA, DB, s, kf = r
        cols, cofs = B.cols[g]
        st = _strict_all(s, kf, A.M2, B.WB, A.eA, B.eB, Wc, DA['ra0'], DA['ran'], cols, cofs, *_args())
        res[g] = (s, _fix_short(A, B, DA, DB, s, kf, st))
    return res


def pair_harmony(A, B, grids=GRIDS):
    """{grid: (Normal, Strict) or None}: the Harmony filter's value of B while A plays (score2.js's harmAvg)."""
    res = {}
    Wc = np.full((A.M2.shape[1], B.WB.shape[0]), np.nan)
    for g in grids:
        r = _grid(A, B, g)
        if r is None or B.sec[g]['k'] == 0:
            res[g] = None
            continue
        DA, DB, s, kf = r
        if DA['k'] == 0:
            res[g] = (0.0, 0.0)
            continue
        cols, cofs = B.cols[g]
        if DA['short'] or DB['short']:
            st = _fix_short(A, B, DA, DB, s, kf, _strict_all(s, kf, A.M2, B.WB, A.eA, B.eB, Wc, DA['ra0'], DA['ran'], cols, cofs, *_args()))
            rs, rt = np.floor(s + .5), np.floor(st + .5)
            res[g] = (float(np.maximum(rs.max(0), 0).mean()), float(np.maximum(rt.max(0), 0).mean()))
        else:
            res[g] = _harm(s, kf, A.M2, B.WB, A.eA, B.eB, Wc, DA['ra0'], DA['ran'], cols, cofs, *_args())
    return res


# ----- green bars: how much workable harmonic material two tracks share (the Harmony filter's value)
GREEN, BREAK, FULL = 70, 55, 75


@njit(cache=True)
def _green_bars(v, ra, rb, la, lb):
    """Longest stretch, in bars, of the two tracks playing together (section x of A over section x+d of B, both moving
    forward) that stays workable: each overlap adds its bars, fully from 75 up and partly from 55 to 75; 55 or below
    ends the stretch; it needs at least one green (70+). Overlaps where either section has (almost) no notes add
    nothing and don't end it."""
    nx, ny = v.shape
    best = 0.0
    for d in range(-nx + 1, ny):
        cur = 0.0
        has = False
        for x in range(nx):
            y = x + d
            if y < 0 or y >= ny:
                continue
            if not (ra[x] and rb[y]):
                continue
            s = v[x, y]
            if s <= BREAK:
                cur = 0.0
                has = False
                continue
            cur += min(la[x], lb[y]) * min(1.0, (s - BREAK) / (FULL - BREAK))
            if s >= GREEN:
                has = True
            if has and cur > best:
                best = cur
    return best


def pair_bars(A, B, grids=GRIDS):
    """{grid: (Normal, Strict) green bars, or None}: the Harmony filter's value of B while A plays."""
    res = {}
    e0 = P['e0']
    for g, r in pair_scores(A, B, grids).items():
        if r is None:
            res[g] = None
            continue
        DA, DB = A.sec[g], B.sec[g]
        ra, rb = DA['e'] >= e0, DB['e'] >= e0
        la, lb = DA['n'] / 4.0, DB['n'] / 4.0
        res[g] = tuple(float(_green_bars(np.floor(m + .5), ra, rb, la, lb)) for m in r)
    return res
