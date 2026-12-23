"""Experimental fixes to beatthis.downbeats (monkeypatched; PR 19 and the pipeline files are untouched).
1. Tempo off by a ratio: when the network's beats don't fit a grid near librosa's tempo, try librosa's tempo x 3/2, 2/3,
   5/4, 4/5, 4/3, 3/4 and take the best fit if it is clearly a grid (|Z| >= .5).
2. Tempo slightly off (slices one minute apart can't tell 125 from 126 BPM: one beat more per minute lines up the same):
   bar 1 then drifts, and the network's downbeats move it by one beat, always the same way, every minute or so. When
   the bar-1 path changes 2+ times, all by +1 beat or all by -1, try the tempo +-1 and +-2 BPM and keep the one whose
   path has at most 1 change. No extra listening."""
import sys, numpy as np, inspect
sys.path.insert(0, '/home/user/djg/pipeline')
import beatthis as B

RATIOS = (1.5, 2 / 3, 1.25, .8, 4 / 3, .75)

def fitZ(bl, have, ibi0, span=.006):
    f = B._peaks(bl, have)
    if len(f) < 16: return None, 0.
    t = f / 50.; w = 1 / (1 + np.exp(-bl[np.round(f).astype(int)]))
    cand = ibi0 * (1 + np.linspace(-span, span, 481))
    Z = (w[None, :] * np.exp(2j * np.pi * t[None, :] / cand[:, None])).sum(1) / w.sum()
    i = int(np.argmax(np.abs(Z))); ibi = float(cand[i]); a0 = float(np.angle(Z[i]) / (2 * np.pi) * ibi) % ibi
    return (a0, ibi), float(np.abs(Z[i]))

LOG = {}
def grid_fit_fixed(bl, have, ibi0, span=.006):
    g, z = fitZ(bl, have, ibi0, span); how = 'near librosa'
    if z < .5:
        best = max(((fitZ(bl, have, ibi0 / r, span), r) for r in RATIOS), key=lambda x: x[0][1])
        (g, z), r = best; how = f'ratio x{r:.3g}'
        if z < .5: LOG['tempo'] = 'none'; return None
    LOG['tempo'] = how; LOG['z'] = z
    return g

def slice_agreement(d, have, a0, ibi, starts, n):
    """bar-1 agreement of the first-pass slices for the grid (a0, ibi): best single phase's summed downbeat evidence,
    as a share of the sum of each slice's own best phase."""
    tot = np.zeros(4); own = 0.
    for st in starts:
        a, b = max(0, st), min(n, st + B.FR)
        k0 = int(np.ceil((a / 50 - a0) / ibi)); k1 = int(np.floor((b / 50 - a0) / ibi))
        if k1 - k0 < 8: continue
        ks = np.arange(k0, k1 + 1); fr = np.clip(np.round((a0 + ks * ibi) * 50).astype(int), 0, n - 1)
        ok = have[fr]; ks, fr = ks[ok], fr[ok]
        if len(ks) < 8: continue
        p = 1 / (1 + np.exp(-np.array([d[max(0, f - 2):f + 3].max() for f in fr])))
        sc = np.array([p[(ks - k) % 4 == 0].mean() for k in range(4)]); tot += sc; own += sc.max()
    return tot.max() / own if own else 0.

src = inspect.getsource(B.downbeats)
src = src.replace("    g = grid_fit(bl, have, ibi0) if ibi0 else None\n", "    g = _gff(bl, have, ibi0) if ibi0 else None\n")
src = src.replace("    return phase_path(p, COST)[0], bt, g\n", """    pp, nch = phase_path(p, COST)
    sh = [int((pp[i + 1] - pp[i]) % 4) for i in np.where(np.diff(pp) != 0)[0]]
    if g is not None and len(sh) >= 2 and (all(v == 1 for v in sh) or all(v == 3 for v in sh)):
        best = None
        for dk in (-2, -1, 1, 2):
            gg, zz = _fitZ(bl, have, 60 / (60 / g[1] + dk), .002)
            if gg is None or zz < .5: continue
            a0, ib = gg
            bt2 = a0 + ib * np.arange(int(np.ceil(-a0 / ib - 1e-6)), int(np.floor((len(y) / 22050 - a0) / ib)) + 1)
            bf2 = np.clip(np.round(bt2 * 50).astype(int), 0, n - 1); p2 = ev_of(bf2); p2[~have[bf2]] = 0
            h2 = p2[have[bf2]]; p2 = np.minimum(p2 / max(np.percentile(h2, 90) if len(h2) else 1., .05), 1.5)
            pp2, n2 = phase_path(p2, COST)
            if n2 < len(sh) and (best is None or n2 < best[0]): best = (n2, gg, bt2, pp2, dk)
        _LOG['drift'] = sh
        if best is not None and best[0] <= 1:
            g, bt, pp = best[1], best[2], best[3]; _LOG['drift_fix'] = best[4]
    return pp, bt, g
""")
assert '_LOG' in src
ns = dict(B.__dict__); ns.update(_gff=grid_fit_fixed, _fitZ=fitZ, _agree=slice_agreement, _LOG=LOG); exec(src, ns)
def install():
    B.downbeats = ns['downbeats']
