import numpy as np, sys
sys.path.insert(0, '/home/user/djg/app/backend')
from djg_backend.analysis.postprocess import _ph_novelty

def body(bf, floor=20):
    tot = np.log(np.exp(bf[:, -4:]).sum(1)) * 4.343; med = np.median(tot)
    ok = np.where(tot > med - floor)[0]
    return (int(ok[0]), int(ok[-1]) + 1) if len(ok) else (0, len(bf))

def strong_soft(bc, be, bf, lam=1.2, minL=8, minE=4, p4=.1, p1=.3, wj=.4, snap=1, margin=.2, clear=99,
                soft=None, softgrid=8, trim=True):
    n0 = len(bc)
    s, e = body(bf) if trim else (0, n0)
    bc, be, bf = bc[s:e], be[s:e], bf[s:e]; n = len(bc)
    if n < 2: return [0], []
    C = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9)
    F = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    E = np.log(be + 1e-4)[:, None]; E = (E - E.mean()) / (E.std() + 1e-9)
    nov = _ph_novelty(np.hstack([C * 2.5, F * 0.6, E * 1.2]))
    band = bf[:, -4:]
    def jump(K):
        j = np.zeros(n)
        for i in range(2, n - 1):
            k = min(K, i, n - i)
            if k >= 2: j[i] = np.abs(band[i:i + k].mean(0) - band[i - k:i].mean(0)).max()
        return j
    g = nov + wj * np.clip(jump(4) * 4.343 / 6, 0, 3)
    best = np.full(n + 1, -1e9); prev = np.zeros(n + 1, int); best[0] = 0
    for en in range(1, n + 1):
        for s0 in range(en):
            L = en - s0
            if L < (minE if s0 == 0 or en == n else minL) and not (s0 == 0 and en == n): continue
            v = best[s0]
            if en < n:
                v += g[en] - lam
                if s0 > 0 and g[en] < lam + clear: v -= 0 if L % 8 == 0 else p4 if L % 4 == 0 else p1
            if v > best[en]: best[en] = v; prev[en] = s0
    b = []; x = n
    while x > 0: x = prev[x]; b.append(x)
    d1 = jump(2); out = []
    for x in sorted(b):
        if x > 0:
            lo, hi = max(1, x - snap), min(n - 1, x + snap)
            j = lo + int(np.argmax(d1[lo:hi + 1]))
            if d1[j] > d1[x] + margin: x = j
        if out and x - out[-1] < (minE if out[-1] == 0 else minL): continue
        out.append(int(x))
    sm = []
    if soft is not None:
        allm = list(out)
        for k, a in enumerate(out):
            z = out[k + 1] if k + 1 < len(out) else n
            cand = [i for i in range(a + softgrid, z - minE + 1, softgrid)
                    if nov[i] >= soft and nov[i] >= nov[max(0, i - 3):i + 4].max() - 1e-9]
            for i in sorted(cand, key=lambda i: -nov[i]):
                if all(abs(i - m) >= minL for m in allm): allm.append(i); sm.append(i)
    return [0] + [x + s for x in out if x > 0], sorted(x + s for x in sm)
