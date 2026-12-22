import sys, json, glob, os, numpy as np, pickle
sys.path.insert(0, '/home/user/djg/app/backend')
import djg_backend.analysis.postprocess as P
def diag(t):
    bc, be, bf = (np.array(t[k]) for k in ('barC', 'barE', 'barF')); bars = np.array(t['bars'])
    ev = P._ph_evidence(bc, be, bf); s, e = P._ph_body(bf)
    e2 = ev.copy(); e2[:s + P.GR_EDGE] = 0; e2[max(0, e - P.GR_EDGE):] = 0
    pk = P._gr_peaks(e2); strong = sorted(sorted(pk, key=lambda i: -e2[i])[:max(10, len(pk) // 2)])
    g = P.grid16(bc, be, bf); ph = g['phase']
    # vote: summed strong evidence per phase over the whole body (main-grid view)
    vote = np.array([sum(e2[i] for i in strong if i % 4 == o) for o in range(4)]); vs = np.sort(vote)[::-1]
    margin = (vs[0] - vs[1]) / vs[0] if vs[0] > 0 else 0
    off16 = [i for i in strong if (i - ph[i]) % 4]; off8 = [i for i in strong if (i - ph[i]) % 2]
    bd = np.diff(np.append(bars, t['dur']))[:-1]; med = np.median(bd)
    odd = [i for i in range(len(bd)) if abs(bd[i] / med - 1) > 0.08 and s <= i < e]
    cl, sub = P.phrase_starts(bc, be, bf, [], grid=g)
    return dict(name=t['name'], bpm=t['bpm'], n=len(bars), body=(s, e), strong=strong, ev=ev, phase=ph, an=g['anomalies'],
                margin=margin, vote=vote, off16=off16, off8=off8, oddbars=odd, barlen=med, clear=cl, bars=bars.tolist(), dur=t['dur'])
if __name__ == '__main__':
    out = {}
    for f in sorted(glob.glob(sys.argv[1] + '/*.json')):
        out[os.path.basename(f)[:-5]] = diag(json.load(open(f)))
    pickle.dump(out, open(sys.argv[2], 'wb'))
    mm = lambda x: f'{int(x//60)}:{int(x%60):02d}'
    for k, d in out.items():
        b = d['bars'] + [d['dur']]
        an = '; '.join(f"{a['kind']} {mm(b[a['a']])}" for a in d['an'])
        print(f"{k[:8]:8s} {d['name'][:38]:38s} bpm {d['bpm']:5.1f} margin {d['margin']:.0%} strong {len(d['strong'])} off16 {len(d['off16'])} off8 {len(d['off8'])} oddbars {len(d['oddbars'])} | {an}")
