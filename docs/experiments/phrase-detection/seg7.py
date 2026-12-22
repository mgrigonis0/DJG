import numpy as np, sys
sys.path.insert(0, '/home/user/djg/app/backend')
from djg_backend.analysis.postprocess import _ph_novelty, _ph_body

LEN = {8: 0., 16: 0., 32: 0., 64: 0., 24: 0., 4: .6, 2: 2.5, 1: 4., 3: 4., 40: .8, 48: .8, 56: .8}

def contrast(Y, K):
    n = len(Y); j = np.zeros(n)
    for i in range(2, n - 1):
        k = min(K, i, n - i)
        if k >= 2: j[i] = np.abs(Y[i:i + k].mean(0) - Y[i - k:i].mean(0)).max()
    return j

def rep_novelty(X, smooth=4):
    """structure features: each bar's row of the time-lag similarity matrix, smoothed; novelty = change between bars"""
    n = len(X); Z = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9); S = Z @ Z.T
    L = np.zeros((n, n))
    for i in range(n):
        L[i, :i + 1] = S[i, i::-1][:i + 1]           # L[i, l] = sim(bar i, bar i-l)
    # smooth over time (box of `smooth` bars)
    k = np.ones(smooth) / smooth
    Ls = np.apply_along_axis(lambda c: np.convolve(c, k, mode='same'), 0, L)
    r = np.zeros(n)
    for i in range(1, n): r[i] = np.linalg.norm(Ls[i] - Ls[i - 1])
    return r / (np.percentile(r[r > 0], 90) + 1e-9) if (r > 0).any() else r

def ps7(bc, be, bf, bd=None, lam=1.1, wj=.4, cap=3, wE=1.2, sub=.9, first=.5, last=.3, c4=.6, c2=2.5,
        wd=0., wr=0., brk=0., phase=0., brk_db=3.):
    LENS = dict(LEN); LENS.update({4: c4, 2: c2})
    s, e = _ph_body(bf); bc, be, bf = bc[s:e], be[s:e], bf[s:e]; n = len(bc)
    if bd is not None: bd = bd[s:e]
    if n < 2: return [0], []
    C = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9)
    F = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    E = np.log(be + 1e-4)[:, None]; E = (E - E.mean()) / (E.std() + 1e-9)
    X = np.hstack([C * 2.5, F * 0.6, E * wE])
    nov = _ph_novelty(X)
    ev = nov + wj * np.clip(contrast(bf[:, -4:], 4) * 4.343 / 6, 0, cap)
    if wd and bd is not None:
        D = np.array(bd, float); D = (D - D.mean(0)) / (D.std(0) + 1e-9)
        ev = ev + wd * np.clip(contrast(D, 4), 0, 3)
    if wr:
        ev = ev + wr * rep_novelty(np.hstack([C * 2.5, F * 0.6]))
    if brk:
        lvl = np.log(np.exp(bf[:, -4:]).sum(1)) * 4.343
        ev2 = ev.copy()
        for x in range(4, n - 1):
            for k in (1, 2):
                dip = lvl[x - k:x].mean()
                if dip < lvl[max(0, x - k - 4):x - k].mean() - brk_db and dip < lvl[x:x + 4].mean() - brk_db:
                    ev2[x] += brk * ev[x - k]; ev2[x - k] *= (1 - brk)
        ev = ev2
    if phase:
        sc = [np.sort(ev[o::8])[-4:].sum() for o in range(8)]; o = int(np.argmax(sc))
        ev = ev - phase * (np.arange(n) % 8 != o)
    def cost(L, f, l):
        if L in LENS: return LENS[L]
        if l:
            if L < 8: return 0.
            if L - max(q for q in LENS if q <= L) < 8: return last
        if f: return first
        return None
    best = np.full(n + 1, -1e9); prev = np.full(n + 1, -1); best[0] = 0
    for x in range(1, n + 1):
        for s0 in range(max(0, x - 64), x):
            if best[s0] < -1e8: continue
            c = cost(x - s0, s0 == 0, x == n)
            if c is None: continue
            v = best[s0] - c + (ev[x] - lam if x < n else 0)
            if v > best[x]: best[x] = v; prev[x] = s0
    cl = []; x = n
    while x > 0 and prev[x] >= 0: x = int(prev[x]); cl.append(x)
    cl = sorted(c for c in cl if c > 0); marks = [0] + cl; sb = []
    for k, a in enumerate(marks):
        z = marks[k + 1] if k + 1 < len(marks) else n
        for i in range(a + 4, z - 3, 4):
            if ev[i] >= sub and ev[i] >= ev[max(0, i - 2):i + 3].max() - 1e-9: sb.append(i)
    return [0] + [x + s for x in cl], [x + s for x in sb]
