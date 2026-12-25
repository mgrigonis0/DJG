"""Score every 8 and 16 beat loop of a track on the audio itself. The grid only says where the beats are.
   python loops.py track.wav grid.json out.json"""
import sys, json
import numpy as np, soundfile as sf
from scipy.ndimage import median_filter
Q = 24                                       # frames per beat
NB = 60

def features(y, sr, T0, ib, nb):
    n = 2048; w = np.hanning(n)
    f = np.arange(n // 2 + 1) * sr / n; ed = np.geomspace(35, 16000, NB + 1)
    B = np.array([np.clip(np.minimum(f + sr/n/2, b) - np.maximum(f - sr/n/2, a), 0, None) / (sr/n) for a, b in zip(ed[:-1], ed[1:])], np.float32)
    c = np.round((T0 + (np.arange(nb * Q) + .5) / Q * ib) * sr).astype(int)
    m = np.vstack([y.mean(1), (y[:, 0] - y[:, 1]) / 2]).astype(np.float32); m = np.pad(m, ((0, 0), (n, n * 2)))
    P = []
    for ch in m:
        v = np.lib.stride_tricks.sliding_window_view(ch, n)
        P.append(np.concatenate([(np.abs(np.fft.rfft(v[np.clip(c[i:i+2048] + n - n//2, 0, len(v)-1)] * w)) ** 2).astype(np.float32) @ B.T for i in range(0, len(c), 2048)]))
    return np.stack(P, 1) / (w ** 2).sum()   # frames x 2 x bands

def main(wav, grid, out):
    y, sr = sf.read(wav, dtype='float32'); g = json.load(open(grid)); assert len(g) == 1
    T0, ib = g[0]['time'], 60 / g[0]['bpm']; nb = int((len(y)/sr - T0) / ib)
    P = features(y, sr, T0, ib, nb); mono = P.sum(1)
    # ear weighting: roughly equal weight per band above a floor 45 dB under the loud parts, tilted like hearing
    fc = np.geomspace(35, 16000, NB); tilt = -6 * np.clip(np.log2(200 / fc), 0, None) - 3 * np.clip(np.log2(fc / 6000), 0, None)
    ref = np.percentile(10*np.log10(mono.sum(1) + 1e-12), 95)
    A = 10*np.log10(mono * 10**(tilt/10) + 1e-12) - ref
    X = np.maximum(A, -50.) + 50.            # 0 = inaudible
    X = X.reshape(nb, Q, NB)
    def diff(a, b):                          # mean dB difference, weighted by what is audible in either
        w = np.maximum(a, b) + 1e-3
        return (np.abs(a - b) * w).sum((-1, -2)) / w.sum((-1, -2))
    lev = 10*np.log10(mono.reshape(nb, Q, NB).mean(1).sum(1) + 1e-12) - ref
    grp = np.stack([10*np.log10(mono.reshape(nb, Q, NB).mean(1)[:, (fc >= a) & (fc < b)].sum(1) + 1e-12) for a, b in ((0, 150), (150, 800), (800, 5000), (5000, 20000))], 1)
    # sample-level: does the audio itself repeat? low-passed is not needed, use residual of best gain in 1 beat windows
    ym = y.mean(1); N = int(ib * sr)
    def resid(a, b, beats):                  # dB of (x_b - x_a) relative to x
        i, j = int(round((T0 + a*ib)*sr)), int(round((T0 + b*ib)*sr)); n = int(beats*N)
        if i < 0 or j + n > len(ym): return 0.
        u, v = ym[i:i+n], ym[j:j+n]
        best = min(float(((u - np.roll(v, k))[8:-8]**2).sum()) for k in (-2, -1, 0, 1, 2))
        return 10*np.log10(best / (float((u*u).sum() + (v*v).sum())/2 + 1e-9) + 1e-6)
    F = X.reshape(nb*Q, NB)
    # what is sounding straight through a moment: the least level over +-1/8 beat, without the bass smear
    def through(b):
        k = b*Q; return F[k-3:k+3].min(0)
    R = []
    for L in (8, 16):
        for s in range(1, nb - L - 4):
            e = s + L
            if lev[s:e].min() < -22 or lev[s:e].mean() < -14: continue
            nxt = float(np.average(diff(X[e:e+4], X[s:s+4]), weights=[3, 2, 1.5, 1.5]))   # what would have come next
            bef = float(diff(X[e-1], X[s-1]))                                               # what led into the start
            seam = float(diff(F[e*Q:e*Q+6], F[s*Q:s*Q+6]))
            cut = float(np.clip(through(e) - F[s*Q:s*Q+3].max(0) - 6, 0, None).sum() / NB)   # stops dead at the end
            tail = float(np.clip(through(s) - F[e*Q-3:e*Q].max(0) - 6, 0, None).sum() / NB)  # is suddenly there at the start
            # one-offs: each beat against the same beat in the other bars of the loop AND the bars just around it
            around = [b for b in range(s-8, e+8) if 0 <= b < nb]
            ex, hi = [], []
            for b in range(s, e):
                p = [q for q in around if (q-b) % 4 == 0 and q != b]
                m = np.median(X[p], 0); d = np.clip(X[b] - m - 6, 0, None); ex.append(d.mean()); hi.append(d[:, fc > 4000].mean())
            G = grp[s:e].reshape(-1, 4, 4).mean(1); drift = float((np.abs(G[-1] - G[0])).mean()); spread = float(G.std(0).mean())
            R.append(dict(s=s, L=L, nxt=nxt, bef=bef, seam=seam, cut=cut, tail=tail, one=float(max(ex)), one_at=int(np.argmax(ex)), hi=float(max(hi)), drift=drift, spread=spread,
                          lev=float(lev[s:e].mean()), low=float(grp[s:e, 0].mean() - ref), mid=float(grp[s:e, 2].mean() - ref)))
    for r in R:
        r['score'] = 100 - 4*r['nxt'] - 2*r['bef'] - 1.5*r['seam'] - 8*r['cut'] - 8*r['tail'] - 3*r['one'] - 1.5*r['hi'] - 1.5*r['drift'] - 1.*r['spread'] - (0 if (r['s'] % 4 == 0) else 1.5)
    R.sort(key=lambda r: -r['score'])
    for r in R[:300]: r['res'] = round(resid(r['s'], r['s'] + r['L'], 4), 1); r['resb'] = round(resid(r['s']-1, r['s'] + r['L']-1, 1), 1)
    json.dump(dict(T0=T0, ib=ib, nb=nb, dur=len(y)/sr, lev=lev.round(1).tolist(), grp=(grp-ref).round(1).tolist(), loops=[{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in R]), open(out, 'w'))
    print(wav.split('/')[-1], nb, 'beats', len(R), 'loops')
    for L in (8, 16):
        for r in [r for r in R if r['L'] == L][:7]:
            t = T0 + r['s']*ib; print(f"  {L:2} beat {r['s']:4} {int(t//60)}:{t%60:05.2f} {t/len(y)*sr:4.0%}", ' '.join(f"{k}={r[k]:.1f}" for k in ('score','nxt','bef','seam','cut','tail','one','hi','drift','spread','lev','low','mid','res','resb') if k in r))
main(*sys.argv[1:])
