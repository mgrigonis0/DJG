"""Notes too quiet to be recognised once, but that come back in the same place: two or more of a pitch's own partials must come up together, bar after bar."""
import numpy as np, scipy.ndimage as nd
SR = 44100
dB = lambda p: 10 * np.log10(np.maximum(p, 1e-13))


def hidden_notes(P, ev, A4, first, beat, lo=52, hi=89, periods=(4, 8, 2), up_min=4., clear=4., share=.6, H=5):
    """P: power every 128 samples, 2048 window, drums taken out. ev: what is already found. Returns (time, held, pitch, f0, strengths of the partials)"""
    df = SR / 2048; T = P.shape[1]; step = beat / 4; S = int((T * 128 / SR - 1 - first) / step); at = first + np.arange(S) * step; ps = np.arange(lo, hi)
    U = np.full((len(ps), H, S), -9., np.float32); C = U.copy(); L = U.copy(); fr = np.round(at * SR / 128).astype(int)
    for a, p in enumerate(ps):
        f0 = A4 * 2 ** ((p - 69) / 12)
        for h in range(1, H + 1):
            c = h * f0 / df
            if c > P.shape[0] - 12: continue
            i = int(round(c)); x = nd.uniform_filter1d(P[i - 1:i + 2].sum(0), 20); s = nd.uniform_filter1d(np.minimum(P[i - 6:i - 3].sum(0), P[i + 4:i + 7].sum(0)), 20); x, s = dB(x), dB(s)
            for d in (18, 28, 38):                                       # comes up at the slot or up to 60 ms after it
                g = lambda v, k: v[np.clip(fr + k, 0, T - 1)]; r = g(x, d + 14) - g(x, -18); r = r - np.clip(g(s, d + 14) - g(s, -18), 0, None); better = r > U[a, h - 1]; U[a, h - 1][better] = r[better]; C[a, h - 1][better] = (g(x, d + 14) - g(s, d + 14))[better]; L[a, h - 1][better] = g(x, d + 14)[better]
    near = {}; out = []
    for s in range(S):                                                   # partials that a note starting here already explains do not count
        f = ev.f[abs(ev.t - at[s]) < .1]
        if len(f):
            F = A4 * 2 ** ((ps - 69) / 12)[:, None] * np.arange(1, H + 1); r = F[..., None] / f; k = np.round(r); U[:, :, s][((abs(r - k) * f < np.maximum(16, .02 * F[..., None])) & (k >= 1) & (k <= 16)).any(-1)] = -9
    ok = (U > up_min) & (C > clear); taken = np.zeros((len(ps), S), bool)
    for D in periods:
        W = D * 16
        for w in range(min(W, S)):
            g = np.arange(w, S, W)
            if len(g) < 3: continue
            n = ok[:, :, g].sum(2); need = max(3, int(np.ceil(share * len(g)))); hit = n >= need
            if D > 2: act = np.array([hit[:, :, None] & ok[:, :, g]]).any(0)
            else: act = hit[:, :, None] & ok[:, :, g]
            cand = [a for a in range(len(ps)) if hit[a].sum() >= 2 and hit[a, :2].any()]; used = []
            pts = np.where(hit, np.median(U[:, :, g], 2), 0).sum(1)
            for a in sorted(cand, key=lambda a: -pts[a]):
                if pts[a] < pts[max(0, a - 1):a + 2].max(): continue             # a neighbouring key fits better
                f0 = A4 * 2 ** ((ps[a] - 69) / 12); hs = [h for h in range(1, H + 1) if hit[a, h - 1] and not any(abs(h * f0 - u) < max(20, .025 * u) for u in used)]
                if len(hs) < 2 or min(hs) > 2: continue
                used += [h * f0 for h in hs]; m = [h - 1 for h in hs]
                for j, s in enumerate(g):
                    if act[a][m, j].sum() < 2 and not (act[a][m, j].any() and U[a][m, s].min() > 1) or taken[a, max(0, s - 1):s + 2].any(): continue
                    taken[a, s] = True; lv = sum(P[int(round(h * f0 / df)) - 1:int(round(h * f0 / df)) + 2, fr[s]:min(T, fr[s] + int(8 * beat * SR / 128))].sum(0) for h in hs); e = dB(nd.uniform_filter1d(lv, 30)); top = np.median(e[30:60]) if len(e) > 60 else -99
                    low = e[40:] < top - 6; held = (40 + (int(np.argmax(low)) if low.any() else len(low))) * 128 / SR
                    out.append(dict(t=float(at[s]), held=float(held), p=int(ps[a]), f0=float(f0), lev={h: float(10 ** (L[a, h - 1, s] / 10) * (1 - 10 ** (-max(1., U[a, h - 1, s]) / 10))) for h in hs}))
    return out
