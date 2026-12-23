import numpy as np, sys
sys.path.insert(0, '/home/user/djg/app/backend')
from djg_backend.analysis.postprocess import _ph_novelty, _ph_body

def ps(bc, be, bf, lam=1.2, minL=8, minE=4, p4=.1, p1=.15, clear=.3, wj=.4, cap=3, comp='clip', jk=4,
       snap=1, margin=.2, soft=.6, wE=1.2, wC=2.5, wF=.6, nsz=((2,.5),(4,1.),(8,1.)), snapk=2):
    s, e = _ph_body(bf)
    bc, be, bf = bc[s:e], be[s:e], bf[s:e]; n = len(bc)
    if n < 2: return [0], []
    C = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9)
    F = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    E = np.log(be + 1e-4)[:, None]; E = (E - E.mean()) / (E.std() + 1e-9)
    X = np.hstack([C * wC, F * wF, E * wE]); nv = np.zeros(n)
    for K, wt in nsz:
        for i in range(1, n):
            a = X[max(0, i - K):i]; b = X[i:i + K]
            if len(a) < 2 or len(b) < 2: continue
            nv[i] += wt * np.linalg.norm(a.mean(0) - b.mean(0)) / (0.5 * (a.std(0).mean() + b.std(0).mean()) + 0.5)
    pos = nv[nv > 0]; nov = nv / (np.percentile(pos, 90) + 1e-9) if len(pos) else nv
    band = bf[:, -4:]
    def jump(K):
        j = np.zeros(n)
        for i in range(2, n - 1):
            k = min(K, i, n - i)
            if k >= 2: j[i] = np.abs(band[i:i + k].mean(0) - band[i - k:i].mean(0)).max()
        return j
    jd = jump(jk) * 4.343 / 6
    jt = np.clip(jd, 0, cap) if comp == 'clip' else np.log1p(jd) if comp == 'log' else np.sqrt(jd)
    g = nov + wj * jt
    best = np.full(n + 1, -1e9); prev = np.zeros(n + 1, int); best[0] = 0
    for x in range(1, n + 1):
        for s0 in range(x):
            L = x - s0
            if L < (minE if s0 == 0 or x == n else minL) and not (s0 == 0 and x == n): continue
            v = best[s0]
            if x < n:
                v += g[x] - lam
                if s0 > 0 and g[x] < lam + clear: v -= 0 if L % 8 == 0 else p4 if L % 4 == 0 else p1
            if v > best[x]: best[x] = v; prev[x] = s0
    b = []; x = n
    while x > 0: x = prev[x]; b.append(x)
    d1 = jump(snapk) if snapk > 1 else np.r_[0, np.abs(np.diff(band, axis=0)).max(1)]; cl = []
    for x in sorted(b):
        if x > 0 and snap:
            lo, hi = max(1, x - snap), min(n - 1, x + snap)
            j = lo + int(np.argmax(d1[lo:hi + 1]))
            if d1[j] > d1[x] + margin: x = j
        if cl and x - cl[-1] < (minE if cl[-1] == 0 else minL): continue
        cl.append(int(x))
    marks = list(cl); sub = []
    if soft is not None:
        for k, a in enumerate(cl):
            z = cl[k + 1] if k + 1 < len(cl) else n
            cand = [i for i in range(a + 8, z - minE + 1, 8) if nov[i] >= soft and nov[i] >= nov[max(0, i - 3):i + 4].max() - 1e-9]
            for i in sorted(cand, key=lambda i: -nov[i]):
                if all(abs(i - m) >= minL for m in marks): marks.append(i); sub.append(i)
    return [0] + [x + s for x in cl if x > 0], sorted(x + s for x in sub)
