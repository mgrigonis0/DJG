"""Bulk port of harmonic-meshing/score2.js (s = Normal, st = Strict) for every section pair of two tracks at once.
Same maths, arranged as matrix products: roughness R_k = a^T K_k b is bilinear, so all windows of A against all
windows of B, for all 12 transpositions, is two matrix multiplications. The 2-bar windows are shared by every
grid size, so one window matrix per track pair serves 4, 8, 16 and 32 bars."""
import numpy as np, math
from numba import njit

P = dict(ks=3, km=.5, kt=8, prop=3, mid=50, span=45, win=8, pct=.1, safe=90, e0=.12)
SYM = None

def hz(m): return 440 * 2 ** ((m - 69) / 12)

def g(f1, f2):
    fm = (f1 + f2) / 2; cb = 1.72 * fm ** .65; y = abs(f1 - f2) / cb
    if y > 1.2: return 0.0
    z = y / .25; return (z * math.exp(1 - z)) ** 2

def kernels():
    OCT = [60, 60, 60]; NH = 6; Ks = np.zeros((12, 36, 36))
    for k in range(12):
        for X in range(36):
            mx = OCT[X // 12] + X % 12; fx = hz(mx)
            for Y in range(36):
                q = Y // 12; my = OCT[q] + (Y % 12 + k) % 12 + 0 / 100
                p0 = X // 12; up = q > p0; dn = q < p0; y0 = my + 12 if my < mx - .5 else my
                places = [y0] if up else [y0 - 12] if dn else ([my, my - 12 if my > mx else my + 12] if abs(my - mx) > .5 else [my])
                d = 0.0
                for m in places:
                    fy = hz(m)
                    for i in range(1, NH + 1):
                        for j in range(1, NH + 1): d += g(i * fx, j * fy) / (i * j)
                K = d / len(places) * (0 if (X < 12 and Y < 12) else 1)   # P.bb = 0
                Ks[k, X, Y] = K
    return Ks

KS = kernels()
KSR = KS.transpose(1, 0, 2).reshape(36, 12 * 36)   # x -> (k, y)

def vecs(R):
    """score.js prep(): beat -> 36 salience values times the beat's weight"""
    R = np.asarray(R, float)                       # beats x 3 x 12
    s = np.sort(R, axis=2); md = (s[:, :, 5] + s[:, :, 6]) / 2
    u = np.maximum(0, R - md[:, :, None] - 3)
    nb = np.maximum(np.roll(u, -1, axis=2), np.roll(u, 1, axis=2))
    with np.errstate(divide='ignore', invalid='ignore'):
        f = np.clip((u / nb - .6) / .4, 0, 1)
    v = np.where(u >= nb, u, u * np.nan_to_num(f))
    tot = v.reshape(len(v), -1).sum(1)
    v = np.where(tot[:, None, None] > 0, v / np.where(tot > 0, tot, 1)[:, None, None], v)
    ts = np.sort(tot); p80 = ts[int(len(ts) * .8)] if len(ts) else 1
    p80 = p80 or 1
    w = np.minimum(1, tot / p80)
    return v.reshape(len(v), 36) * w[:, None]

SC = [('major', [0, 2, 4, 5, 7, 9, 11]), ('natural minor', [0, 2, 3, 5, 7, 8, 10]), ('harmonic minor', [0, 2, 3, 5, 7, 8, 11]),
      ('melodic minor', [0, 2, 3, 5, 7, 9, 11]), ('dorian', [0, 2, 3, 5, 7, 9, 10]), ('mixolydian', [0, 2, 4, 5, 7, 9, 10]),
      ('lydian', [0, 2, 4, 6, 7, 9, 11]), ('phrygian', [0, 1, 3, 5, 7, 8, 10])]
PRI = {'major': .004, 'natural minor': .004, 'dorian': .002, 'mixolydian': .002}
MASK = np.zeros((96, 12)); PRV = np.zeros(96); ROOT = np.zeros(96, int)
for r in range(12):
    for si, (n, iv) in enumerate(SC):
        i = r * 8 + si
        for x in iv: MASK[i, (r + x) % 12] = 1
        PRV[i] = PRI.get(n, 0); ROOT[i] = r
OUT = 1 - MASK

def scale_out(c):
    """bestScale(c).out for rows of c (n x 12): energy outside the chosen scale"""
    o = c @ OUT.T - PRV[None, :] - .001 * c[:, ROOT]
    b = np.argmin(o, axis=1)
    return (c * OUT[b]).sum(1)

def fold(v):
    c = v[..., :12] + v[..., 12:24] + v[..., 24:]
    t = c.sum(-1, keepdims=True); t = np.where(t == 0, 1, t)
    return c / t

KK_MA = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MI = np.array([6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
ROTS = []
for r in range(12):
    for pr in (KK_MA, KK_MI): ROTS.append(np.array([pr[(k - r + 12) % 12] for k in range(12)]))
ROTS = np.array(ROTS)

def corr(a, b):
    ma = a.sum() / 12; mb = b.sum() / 12
    n = ((a - ma) * (b - mb)).sum(); da = ((a - ma) ** 2).sum(); db = ((b - mb) ** 2).sum()
    return n / math.sqrt(da * db) if da and db else 0

def keyfit(c):
    c = np.asarray(c, float); qs = np.array([corr(c, rot) for rot in ROTS]); mx = qs.max()
    p = np.exp(P['kt'] * (qs - mx)); lo = ROTS.min(1, keepdims=True); hi = ROTS.max(1, keepdims=True)
    return (p[:, None] * (ROTS - lo) / (hi - lo)).sum(0) / p.sum()

def rel_c(R):
    """R: 12 x ... roughness for each transposition -> c (proportional, clipped)"""
    m = R.sum(0) / 12; R0 = R[0]
    with np.errstate(divide='ignore', invalid='ignore'):
        c = P['prop'] * (m - R0) / np.where(m == 0, 1, m)
    return np.clip(c, -1, 1)

def th(x):
    """score2.js rough() skips notes below 1e-4 on either side; zeroing them is the same thing"""
    return np.where(x < 1e-4, 0, x)

def jround(x): return np.floor(np.asarray(x) + .5).astype(int)


class Track:
    """Everything that depends on one track only, computed once."""
    def __init__(self, det, grids=(4, 8, 16, 32)):
        W = P['win']
        self.V = vecs(det['R']); self.n = len(self.V); self.ph = det['phrases']
        cs = np.vstack([np.zeros((1, 36)), np.cumsum(self.V, 0)]); self.cs = cs
        ja = np.arange(0, max(0, self.n - W) + 1, 4)
        WA = (cs[ja + W] - cs[ja]) / W
        # as the playing track: window products with the 12 kernels
        self.MA = np.ascontiguousarray((th(WA) @ KSR).reshape(len(WA), 12, 36).transpose(1, 0, 2))
        self.eA = WA.sum(1)
        # as the incoming track: windows at every bar plus each section's wrapped last window, and the column lists
        WBl = [WA]; off = len(WA); self.cols = {}
        for g in grids:
            cols = []; cofs = [0]
            for (i, n, p) in self.secs(g):
                if n >= W:
                    for u in range(0, n, 4):
                        if u + W > n:
                            idx = [i + ((x - i) % n) for x in range(i + u, i + u + W)]
                            WBl.append(self.V[idx].mean(0, keepdims=True)); cols.append(off); off += 1
                        else: cols.append((i + u) // 4)
                cofs.append(len(cols))
            self.cols[g] = (np.array(cols, np.int64), np.array(cofs, np.int64))
        WB = np.vstack(WBl); self.eB = WB.sum(1); self.WBT = np.ascontiguousarray(th(WB).T)
        self.sec = {g: self._sec(g, W) for g in grids}

    def secs(self, g):
        out = []
        for p in self.ph[str(g)]:
            i = p['b0'] * 4; n = min((p['b1'] - p['b0']) * 4, self.n - i)
            out.append((i, n, p))
        return out

    def _sec(self, g, W):
        S = self.secs(g); cs = self.cs
        a = np.array([(cs[i + n] - cs[i]) / max(1, n) for (i, n, p) in S]); ca = fold(a)
        ch = np.array([p['chroma'] for (_, _, p) in S], float); sm = ch.sum(1); sm = np.where(sm == 0, 1, sm)
        f = np.array([keyfit(p['chroma']) for (_, _, p) in S])
        PO = ca @ OUT.T                                   # energy outside each of the 96 scales
        return dict(n=len(S), aT=np.ascontiguousarray(th(a).T), Ma=np.ascontiguousarray((th(a) @ KSR).reshape(len(a), 12, 36).transpose(1, 0, 2)),
                    e=a.sum(1), PO=PO, QO=PO - .001 * ca[:, ROOT], o=scale_out(ca), ch=ch, sm=sm, f=f, self_fit=(ch * (1 - f)).sum(1) / sm,
                    ra0=np.array([i // 4 for (i, n, p) in S], np.int64), ran=np.array([((n - W) // 4 + 1) if n >= W else 0 for (i, n, p) in S], np.int64))

def _common(A, B, g, e0, mid, span, safe):
    DA = A.sec[g]; DB = B.sec[g]
    C = rel_c(DA['Ma'] @ DB['aT'])
    te = np.minimum(1, np.minimum(DA['e'][:, None], DB['e'][None, :]) / e0)
    # best common scale of the two sections' notes: the 96 scale sums are linear, so they come from per-section parts
    o = .5 * (DA['QO'][:, None, :] + DB['QO'][None, :, :]) - PRV
    b = np.argmin(o, axis=2)
    os_ = .5 * (np.take_along_axis(DA['PO'][:, None, :].repeat(DB['n'], 1), b[..., None], 2)[..., 0] + np.take_along_axis(DB['PO'][None, :, :].repeat(DA['n'], 0), b[..., None], 2)[..., 0])
    extra = np.maximum(0, os_ - .5 * (DA['o'][:, None] + DB['o'][None, :]))
    m_b_fA = (1 - DA['f']) @ (DB['ch'] / DB['sm'][:, None]).T
    m_a_fB = (DA['ch'] / DA['sm'][:, None]) @ (1 - DB['f']).T
    mis = np.maximum(0, ((m_b_fA - DB['self_fit'][None, :]) + .5 * (m_a_fB - DA['self_fit'][:, None])) / 1.5)
    kf = np.maximum(0, 1 - P['km'] * mis) * np.maximum(0, 1 - P['ks'] * extra)
    s = te * (mid + span * C) * kf + (1 - te) * safe
    return DA, DB, kf, s

def _windows(A, B, e0, mid, span):
    Cw = rel_c(A.MA @ B.WBT)
    TW = np.minimum(1, np.minimum(A.eA[:, None], B.eB[None, :]) / e0)
    OK = (A.eA[:, None] >= e0 * .5) & (B.eB[None, :] >= e0 * .5)
    return TW * (mid + span * Cw), OK, TW

def pair_scores(A, B, grids=(4, 8, 16, 32)):
    """{grid: (s, st)} matrices, every section of A (rows) against every section of B (cols)"""
    e0 = P['e0']; mid, span, safe = P['mid'], P['span'], P['safe']
    base, OK, TW = _windows(A, B, e0, mid, span); res = {}
    for g in grids:
        DA, DB, kf, s = _common(A, B, g, e0, mid, span, safe); cols, cofs = B.cols[g]
        st = strict(base, OK, TW, kf, s, DA['ra0'], DA['ran'], cols, cofs, safe, P['pct'])
        res[g] = (jround(s), st)
    return res

def pair_harmony(A, B, grids=(4, 8, 16, 32)):
    """What the Harmony filter needs, per grid: for each section of B its best fit over any section of A, averaged;
    Normal and Strict. Strict is never above Normal, so a pair whose Normal can't beat the best Strict so far is skipped."""
    e0 = P['e0']; mid, span, safe = P['mid'], P['span'], P['safe']
    base, OK, TW = _windows(A, B, e0, mid, span); res = {}
    for g in grids:
        DA, DB, kf, s = _common(A, B, g, e0, mid, span, safe); cols, cofs = B.cols[g]
        sr = jround(s)
        bst = strict_best(base, OK, TW, kf, s, sr, DA['ra0'], DA['ran'], cols, cofs, safe, P['pct'])
        res[g] = (float(sr.max(0).mean()), float(bst.mean()))
    return res

@njit(cache=True)
def _kth(buf, n, k):
    lo = 0; hi = n - 1
    while True:
        if lo == hi: return buf[lo]
        p = buf[(lo + hi) // 2]; i = lo; j = hi
        while i <= j:
            while buf[i] < p: i += 1
            while buf[j] > p: j -= 1
            if i <= j:
                t = buf[i]; buf[i] = buf[j]; buf[j] = t; i += 1; j -= 1
        if k <= j: hi = j
        elif k >= i: lo = i
        else: return buf[k]

@njit(cache=True)
def _st1(base, OK, TW, kfv, sv, r0, rn, cols, c0, c1, safe, pct, buf):
    n = 0
    for r in range(r0, r0 + rn):
        for q in range(c0, c1):
            c = cols[q]
            if OK[r, c]:
                buf[n] = base[r, c] * kfv + (1 - TW[r, c]) * safe; n += 1
    lo = _kth(buf, n, int(n * pct)) if n else sv
    return min(sv, (sv + lo) / 2)

@njit(cache=True)
def strict(base, OK, TW, kf, s, ra0, ran, cols, cofs, safe, pct):
    nx, ny = s.shape; st = np.empty((nx, ny)); buf = np.empty(base.shape[0] * base.shape[1] + 1)
    for x in range(nx):
        for y in range(ny):
            if ran[x] == 0 or cofs[y + 1] == cofs[y]: st[x, y] = np.nan
            else: st[x, y] = _st1(base, OK, TW, kf[x, y], s[x, y], ra0[x], ran[x], cols, cofs[y], cofs[y + 1], safe, pct, buf)
    return st

@njit(cache=True)
def strict_best(base, OK, TW, kf, s, sr, ra0, ran, cols, cofs, safe, pct):
    nx, ny = s.shape; best = np.zeros(ny); buf = np.empty(base.shape[0] * base.shape[1] + 1)
    for y in range(ny):
        order = np.argsort(-s[:, y]); b = -1.0
        for x in order:
            if sr[x, y] <= b: break                      # rounded Strict <= rounded Normal: nothing left can beat b
            if ran[x] == 0 or cofs[y + 1] == cofs[y]: v = s[x, y]
            else: v = _st1(base, OK, TW, kf[x, y], s[x, y], ra0[x], ran[x], cols, cofs[y], cofs[y + 1], safe, pct, buf)
            v = np.floor(v + .5)
            if v > b: b = v
        best[y] = b
    return best
