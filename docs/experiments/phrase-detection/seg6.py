import numpy as np, sys
sys.path.insert(0, '/home/user/djg/app/backend')
from djg_backend.analysis.postprocess import _ph_novelty, _ph_body

def cost_fn(L, P, first=False):
    if L in (8, 16, 32, 64): return 0.
    if L == 24: return P['c24']
    if L == 4: return P['c4']
    if L == 2: return P['c2']
    if L in (1, 3): return P['c13']
    if L in (48, 40, 56): return P['c48']
    return None                                   # not allowed

def evidence(bc, be, bf, wj=.4, cap=2, vote=.7, wE=.6):
    n = len(bc)
    C = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9)
    F = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    E = np.log(be + 1e-4)[:, None]; E = (E - E.mean()) / (E.std() + 1e-9)
    nov = _ph_novelty(np.hstack([C * 2.5, F * .6, E * wE]))
    band = bf[:, -4:]; jd = np.zeros(n)
    for i in range(2, n - 1):
        k = min(4, i, n - i)
        if k >= 2: jd[i] = np.abs(band[i:i + k].mean(0) - band[i - k:i].mean(0)).max()
    g = nov + wj * np.clip(jd * 4.343 / 6, 0, cap)
    ev = g.copy(); ev[1:] = np.maximum(ev[1:], vote * g[:-1]); ev[:-1] = np.maximum(ev[:-1], vote * g[1:])
    return ev, nov

def split(ev, a, z, lam, P, first_free, maxL=64):
    """best split of bars [a, z) into phrases of allowed lengths; z is the track end or a fixed mark."""
    n = z - a; best = np.full(n + 1, -1e9); prev = np.full(n + 1, -1); best[0] = 0
    for x in range(1, n + 1):
        for s0 in range(max(0, x - maxL), x):
            if best[s0] < -1e8: continue
            L = x - s0
            if x == n and z_is_end[0]:                              # last phrase runs to the track's end
                c = cost_fn(L, P)
                if c is None:
                    r = L - max(q for q in (2, 4, 8, 16, 24, 32, 64) if q <= L) if L >= 2 else L
                    c = 0. if L < 8 else (P['ctail'] if r < 8 else None)  # a phrase plus a short tail
                    if c is None: continue
            else:
                c = cost_fn(L, P)
                if c is None:
                    if s0 == 0 and first_free: c = P['cfirst']        # an intro of another length (pickup bars)
                    else: continue
            v = best[s0] - c + ((ev[a + x] - lam) if x < n else 0)
            if v > best[x]: best[x] = v; prev[x] = s0
    if best[n] < -1e8: return None
    b = []; x = n
    while x > 0: x = prev[x]; b.append(x)
    return sorted(a + x for x in b if x > 0)
z_is_end = [True]

def ps6(bc, be, bf, lam=1.4, c24=.4, c4=1.0, c2=1.8, c13=4.0, c48=.8, cfirst=1.5, ctail=.3, lam_sub=.9, sub_step=8,
        wj=.4, cap=2, vote=.7, wE=.6):
    P = dict(c24=c24, c4=c4, c2=c2, c13=c13, c48=c48, cfirst=cfirst, ctail=ctail)
    s, e = _ph_body(bf); bc, be, bf = bc[s:e], be[s:e], bf[s:e]; n = len(bc)
    if n < 2: return [0], []
    ev, nov = evidence(bc, be, bf, wj, cap, vote, wE)
    z_is_end[0] = True
    clear = split(ev, 0, n, lam, P, True) or []
    # subtle: inside each clear phrase, grid lines a whole number of sub_step bars from its start with a local peak
    marks = [0] + clear; sub = []
    for k, a in enumerate(marks):
        z = marks[k + 1] if k + 1 < len(marks) else n
        for i in range(a + sub_step, z - 3, sub_step):
            if ev[i] >= lam_sub and ev[i] >= ev[max(0, i - 2):i + 3].max() - 1e-9: sub.append(i)
    return [0] + [x + s for x in clear], [x + s for x in sub]
