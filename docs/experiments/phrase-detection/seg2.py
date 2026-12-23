import numpy as np

def features(bc, be, bf):
    C = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9)
    F = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    E = np.log(be + 1e-4)[:, None]; E = (E - E.mean()) / (E.std() + 1e-9)
    return np.hstack([C * 2.5, F * 0.6, E * 1.2])

def novelty(X, sizes=((2, .5), (4, 1.0), (8, 1.0))):
    n = len(X); nov = np.zeros(n)
    for K, wt in sizes:
        for i in range(1, n):
            a = X[max(0, i - K):i]; b = X[i:i + K]
            if len(a) < 2 or len(b) < 2: continue
            nov[i] += wt * np.linalg.norm(a.mean(0) - b.mean(0)) / (0.5 * (a.std(0).mean() + b.std(0).mean()) + 0.5)
    return nov / (np.percentile(nov[nov > 0], 90) + 1e-9)

def segment2(bc, be, bf, lam=0.9, minL=8, minEdge=4, p4=.1, p1=.3, snap=2, margin=.35, wj=0.0):
    """Phrase starts as bar indices (0 first). Min 8 bars between marks (4 at the ends), no max length,
    a bonus when a phrase is a whole number of 8 (or 4) bars after the previous mark, and each mark
    moved to the strongest single-bar jump nearby."""
    X = features(bc, be, bf); n = len(X)
    nov = novelty(X)
    Bd = bf[:, -4:] * 4.343                  # band levels in dB (20-150, 150-600, 600-3k, 3k-11k Hz)
    jump = np.zeros(n)
    for i in range(1, n):
        k = min(4, i, n - i); jump[i] = np.abs(Bd[i:i + k].mean(0) - Bd[i - k:i].mean(0)).max()
    nov = nov + wj * np.clip(jump / 6, 0, 3)
    best = np.full(n + 1, -1e9); prev = np.zeros(n + 1, int); best[0] = 0
    for e in range(1, n + 1):
        for s0 in range(0, e):
            L = e - s0
            lo = minEdge if (s0 == 0 or e == n) else minL
            if L < lo and not (s0 == 0 and e == n): continue
            gain = (nov[e] - lam if e < n else 0)
            if e < n and s0 > 0: gain -= 0 if L % 8 == 0 else p4 if L % 4 == 0 else p1
            v = best[s0] + gain
            if v > best[e]: best[e] = v; prev[e] = s0
    b = []; e = n
    while e > 0: s0 = prev[e]; b.append(s0); e = s0
    b = sorted(b)
    if snap:
        Bd = bf[:, -4:]                      # log band energies (20-150, 150-600, 600-3k, 3k-11k Hz)
        d1 = np.zeros(n)
        for i in range(1, n):
            k = min(2, i, n - i); d1[i] = np.abs(Bd[i:i + k].mean(0) - Bd[i - k:i].mean(0)).max()
        out = []
        for x in b:
            if x == 0: out.append(0); continue
            lo, hi = max(1, x - snap), min(n - 1, x + snap)
            j = lo + int(np.argmax(d1[lo:hi + 1]))
            out.append(j if d1[j] > d1[x] + margin else x)
        b = []
        for x in sorted(set(out)):
            if b and x - b[-1] < (minEdge if b[-1] == 0 else minL) and x > 0: continue
            b.append(x)
    return b, nov
