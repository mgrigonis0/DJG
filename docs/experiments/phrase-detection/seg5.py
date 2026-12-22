import numpy as np, sys
sys.path.insert(0, '/home/user/djg/app/backend')
from djg_backend.analysis.postprocess import _ph_novelty, _ph_body

def lenpen(L, P):
    if L in (8, 16, 32, 64): return 0.
    if L % 8 == 0: return P['p8x']             # 24, 40, 48, 56 ...: two standard phrases with no change between
    if L % 4 == 0: return P['p4'] if L == 4 else P['p4x']   # 4-bar fill / 12, 20, 28
    if L % 2 == 0: return P['p2'] if L == 2 else P['p2x']
    return P['podd']

def ps5(bc, be, bf, lam=.8, wj=.4, cap=2, vote=.8, p8x=.15, p4=.6, p4x=.5, p2=1.2, p2x=1.2, podd=2.0,
        pfirst=.3, maxL=64, minL=2, clear=1.6, wE=.6, nsz=((2,.5),(4,1.),(8,1.),(16,.5)), retmeta=False):
    P = dict(p8x=p8x, p4=p4, p4x=p4x, p2=p2, p2x=p2x, podd=podd)
    s, e = _ph_body(bf)
    bc, be, bf = bc[s:e], be[s:e], bf[s:e]; n = len(bc)
    if n < 2: return [0], []
    C = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9)
    F = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    E = np.log(be + 1e-4)[:, None]; E = (E - E.mean()) / (E.std() + 1e-9)
    X = np.hstack([C * 2.5, F * .6, E * wE]); nv = np.zeros(n)
    for K, wt in nsz:
        for i in range(1, n):
            a = X[max(0, i - K):i]; b = X[i:i + K]
            if len(a) < 2 or len(b) < 2: continue
            nv[i] += wt * np.linalg.norm(a.mean(0) - b.mean(0)) / (0.5 * (a.std(0).mean() + b.std(0).mean()) + 0.5)
    pos = nv[nv > 0]; nov = nv / (np.percentile(pos, 90) + 1e-9) if len(pos) else nv
    band = bf[:, -4:]; jd = np.zeros(n)
    for i in range(2, n - 1):
        k = min(4, i, n - i)
        if k >= 2: jd[i] = np.abs(band[i:i + k].mean(0) - band[i - k:i].mean(0)).max()
    g = nov + wj * np.clip(jd * 4.343 / 6, 0, cap)
    # a change heard a bar early or late still votes for this bar line
    ev = g.copy()
    ev[1:] = np.maximum(ev[1:], vote * g[:-1]); ev[:-1] = np.maximum(ev[:-1], vote * g[1:])
    best = np.full(n + 1, -1e9); prev = np.zeros(n + 1, int); best[0] = 0
    for x in range(1, n + 1):
        for s0 in range(max(0, x - maxL), x):
            L = x - s0
            if L < minL and not (s0 == 0 or x == n): continue
            v = best[s0]
            if x < n: v += ev[x] - lam
            if x == n: pass                                   # the track's end is not a phrase start
            elif s0 == 0: v -= pfirst * lenpen(L, P)          # intros are freer
            else: v -= lenpen(L, P)
            if v > best[x]: best[x] = v; prev[x] = s0
        if x == n and best[x] < -1e8:
            pass
    b = []; x = n
    while x > 0: x = prev[x]; b.append(x)
    b = sorted(set(b))
    clear_ = [0] + [x for x in b if x > 0 and ev[x] >= clear]
    subtle = [x for x in b if x > 0 and ev[x] < clear]
    out = ([0] + [x + s for x in clear_ if x > 0], [x + s for x in subtle])
    return (out, dict(ev=ev, s=s)) if retmeta else out
