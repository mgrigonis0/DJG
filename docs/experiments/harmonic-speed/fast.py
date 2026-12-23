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

def jround(x): return np.floor(np.asarray(x) + .5).astype(int)

class Track:
    def __init__(self, det):
        self.V = vecs(det['R']); self.n = len(self.V); self.ph = det['phrases']
        cs = np.vstack([np.zeros((1, 36)), np.cumsum(self.V, 0)]); self.cs = cs
        self.kf = {}; self._sec = {}
        W = P['win']; ja = np.arange(0, max(0, self.n - W) + 1, 4)
        self.WA = (cs[ja + W] - cs[ja]) / W
        self.MA = (self.WA @ KSR).reshape(len(self.WA), 12, 36).transpose(1, 0, 2).copy()   # 12 x nW x 36
        self.eW = self.WA.sum(1)

    def sec(self, g):
        if g in self._sec: return self._sec[g]
        S = self.secs(g); a = np.array([self.mean(i, i + n) for (i, n, p) in S]); ca = fold(a)
        ch = np.array([p['chroma'] for (_, _, p) in S], float); sm = ch.sum(1); sm = np.where(sm == 0, 1, sm)
        f = np.array([self.keyfit(g, j) for j in range(len(S))])
        d = dict(S=S, a=a, Ma=(a @ KSR).reshape(len(a), 12, 36).transpose(1, 0, 2).copy(), e=a.sum(1), c=ca, o=scale_out(ca), ch=ch, sm=sm, f=f,
                 self_fit=(ch * (1 - f)).sum(1) / sm)
        self._sec[g] = d; return d

    def mean(self, i0, i1):
        return (self.cs[i1] - self.cs[i0]) / max(1, i1 - i0)

    def secs(self, g):
        out = []
        for p in self.ph[str(g)]:
            i = p['b0'] * 4; n = min((p['b1'] - p['b0']) * 4, self.n - i)
            out.append((i, n, p))
        return out

    def keyfit(self, g, j):
        k = (g, j)
        if k not in self.kf: self.kf[k] = keyfit(self.ph[str(g)][j]['chroma'])
        return self.kf[k]

def pair_scores(A, B, grids=(4, 8, 16, 32)):
    """{grid: (s matrix, st matrix)} for every section of A (rows) against every section of B (cols)"""
    e0 = P['e0']; mid, span, safe = P['mid'], P['span'], P['safe']; W = P['win']
    # 2-bar windows of A at every bar (no wrap), and of B at every bar (no wrap) plus per-section wrapped ones
    jb = np.arange(0, max(0, B.n - W) + 1, 4)
    WBl = [(B.cs[jb + W] - B.cs[jb]) / W]; wrapidx = {}
    off = len(jb)
    for g in grids:
        for (i, n, p) in B.secs(g):
            for u in range(0, n, 4):
                if u + W > n:      # wraps around inside its section
                    idx = [i + ((x - i) % n) for x in range(i + u, i + u + W)]
                    wrapidx[(g, i, n, u)] = off; WBl.append(B.V[idx].mean(0, keepdims=True)); off += 1
    WB = np.vstack(WBl)
    # roughness of every A window against every B window, for all 12 transpositions: 2 matrix products
    Rw = A.MA @ WB.T                                      # 12 x nA x nB
    Cw = rel_c(Rw)
    eA = A.eW; eB = WB.sum(1)
    TW = np.minimum(1, np.minimum(eA[:, None], eB[None, :]) / e0)
    OK = (eA[:, None] >= e0 * .5) & (eB[None, :] >= e0 * .5)
    base = TW * (mid + span * Cw)                         # times kf later, plus (1-tw)*safe
    res = {}
    for g in grids:
        DA = A.sec(g); DB = B.sec(g); SA = DA['S']; SB = DB['S']
        Rs = DA['Ma'] @ DB['a'].T; C = rel_c(Rs)
        te = np.minimum(1, np.minimum(DA['e'][:, None], DB['e'][None, :]) / e0)
        cs = .5 * (DA['c'][:, None, :] + DB['c'][None, :, :])
        os_ = scale_out(cs.reshape(-1, 12)).reshape(len(SA), len(SB))
        extra = np.maximum(0, os_ - .5 * (DA['o'][:, None] + DB['o'][None, :]))
        m_b_fA = (DB['ch'][None, :, :] * (1 - DA['f'][:, None, :])).sum(2) / DB['sm'][None, :]
        m_a_fB = (DA['ch'][:, None, :] * (1 - DB['f'][None, :, :])).sum(2) / DA['sm'][:, None]
        mis = np.maximum(0, ((m_b_fA - DB['self_fit'][None, :]) + .5 * (m_a_fB - DA['self_fit'][:, None])) / 1.5)
        kf = np.maximum(0, 1 - P['km'] * mis) * np.maximum(0, 1 - P['ks'] * extra)
        s = te * (mid + span * C) * kf + (1 - te) * safe
        # strict: every section pair's block of window scores, 10th percentile; one compiled loop per grid
        ra0 = np.array([ia // 4 for (ia, nA, _) in SA]); ran = np.array([((nA - W) // 4 + 1) if nA >= W else 0 for (ia, nA, _) in SA])
        cols = []; cofs = [0]
        for (ib, nB, _) in SB:
            c = [] if nB < W else [(wrapidx[(g, ib, nB, u)] if u + W > nB else (ib + u) // 4) for u in range(0, nB, 4)]
            cols += c; cofs.append(len(cols))
        st = strict(base, OK, TW, kf, s, ra0, ran, np.array(cols, np.int64), np.array(cofs, np.int64), safe, P['pct'])
        res[g] = (jround(s), st)
    return res


@njit(cache=True)
def strict(base, OK, TW, kf, s, ra0, ran, cols, cofs, safe, pct):
    nx, ny = s.shape; st = np.empty((nx, ny))
    buf = np.empty(base.shape[0] * 64)
    for x in range(nx):
        for y in range(ny):
            if ran[x] == 0 or cofs[y + 1] == cofs[y]:
                st[x, y] = np.nan; continue
            n = 0
            for r in range(ra0[x], ra0[x] + ran[x]):
                for q in range(cofs[y], cofs[y + 1]):
                    c = cols[q]
                    if OK[r, c]:
                        if n >= buf.shape[0]:
                            nb = np.empty(buf.shape[0] * 2); nb[:n] = buf[:n]; buf = nb
                        buf[n] = base[r, c] * kf[x, y] + (1 - TW[r, c]) * safe; n += 1
            if n:
                v = np.sort(buf[:n]); lo = v[int(n * pct)]
            else:
                lo = s[x, y]
            st[x, y] = min(s[x, y], (s[x, y] + lo) / 2)
    return st
