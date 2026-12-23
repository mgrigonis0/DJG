import sys, json, glob, os, pickle, numpy as np
sys.path.insert(0, '/home/user/gridx'); import gridx as X; P = X.P
C = {}
for p in range(4): C.update(pickle.load(open(f'/tmp/cutsall{p}.pkl', 'rb')))
fs = sorted(glob.glob('/home/user/fmatest/raw/*.json')) + sorted(glob.glob('/home/user/stemtest/raw/*.json'))
mm = lambda x: f'{int(x//60)}:{int(x%60):02d}'
def summ(g, bars):
    return [(a['kind'][:4], mm(bars[a['a']]), mm(bars[a['b']]), a.get('bars')) for a in g['anomalies']]
def evalt(t, g):
    """strong changes (whole curve, untrimmed peaks, top half) on the grid; and how far the track start is from a line"""
    bc, be, bf = (np.array(t[k]) for k in ('barC','barE','barF')); ev = P._ph_evidence(bc, be, bf)
    pk = P._gr_peaks(ev); st = sorted(pk, key=lambda i: -ev[i])[:max(10, len(pk)//2)]
    ph = g['phase']; return np.mean([(i - ph[i]) % 4 == 0 for i in st])
OPTS = {'PR19': (), 'gap': ('gap',), 'early': ('early',), 'edges': ('edges',), 'gap+open': ('gap','open'), 'gap+open+sum16': ('gap','open','sum16'), 'gap+edges+open+sum16': ('gap','edges','open','sum16')}
res = {}
for f in fs:
    t = json.load(open(f)); bc, be, bf = (np.array(t[k]) for k in ('barC','barE','barF')); bars = np.append(t['bars'], t['dur'])
    name = (t.get('name') or {'0bf5c893':'Lazywax','4ba8e721':"O'Flynn",'5e2d8df7':'Austin Ato','688044aa':'Eden Burns','6cf39823':'Jam El Mar','77205119':'Masarima','bfa5f4ce':'Blue Hawaii','c9600174':'Skee Mask','ca4a68fe':'Plattenlieferant','dc1da3ac':'FJAAK','ed2e3eff':'Mutsumi','ed676072':'Yere','efced297':'Enzo','f892e413':'Miss Kittin'}.get(os.path.basename(f)[:8]))[:30]
    cuts = C[f]['cuts']
    base = P.grid16(bc, be, bf); r = {}
    for k, o in OPTS.items():
        g = X.grid16x(bc, be, bf, cuts, o)
        if 'open' in o: g = X.opening(g, be, cuts, len(bc))
        if 'sum16' in o: g = X.straighten(g)
        r[k] = (summ(g, bars), round(evalt(t, g), 2), g['phase'].copy())
    assert summ(base, bars) == r['PR19'][0] and (base['phase'] == r['PR19'][2]).all(), name
    res[name] = r
pickle.dump(res, open('/tmp/gridx.pkl', 'wb'))
for name, r in res.items():
    diffs = {k: v for k, v in r.items() if k != 'PR19' and (v[0] != r['PR19'][0] or (v[2] != r['PR19'][2]).any())}
    if diffs:
        print(f"{name}: PR19 {r['PR19'][0]} on-grid {r['PR19'][1]}")
        for k, v in diffs.items(): print(f"    {k:6s} {v[0]} on-grid {v[1]}")
print('tracks changed per option:', {k: sum(1 for r in res.values() if r[k][0] != r['PR19'][0] or (r[k][2] != r['PR19'][2]).any()) for k in OPTS if k != 'PR19'})
