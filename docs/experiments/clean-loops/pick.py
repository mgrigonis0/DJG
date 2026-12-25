"""choose N varied loops per length from the later part. pick.py name n [vocal]"""
import json, sys, os, numpy as np
name, n = sys.argv[1], int(sys.argv[2]); D = json.load(open(f'an/{name}.loops.json')); G = np.array(D['grp']); nb = D['nb']
V = json.load(open(f'an/{name}.voc.json')) if len(sys.argv) > 3 else None
def total(r):
    s = r['score'] - (1.5 if r['s'] % 4 else 0)
    if r['low'] < -20: s -= 5                              # no kick or bass: a poor bed to mix over
    if V:
        v = V.get(f"{r['s']}_{r['L']}")
        if v is None: return -99.
        s -= 25 * v['cut'] + 5 * v['share']
    return s
C = [r for r in D['loops'] if r['s'] >= .4 * nb and r['s'] + r['L'] <= nb - 4]
prof = lambda r: G[r['s']:r['s']+r['L']].reshape(-1, 4, 4).mean(0).ravel()
pool = {L: sorted([dict(r, total=total(r)) for r in C if r['L'] == L], key=lambda r: -r['total'])[:600] for L in (8, 16)}
out = []
for k in range(2 * n):
    L = 16 if k % 2 == 0 else 8
    def val(r):
        v = r['total']
        for q in out:
            gap = max(q['s'] - r['s'] - r['L'], r['s'] - q['s'] - q['L'])
            if gap < 0 and q['L'] == L: return -1e9
            if gap < 0: v -= 22; continue
            near = np.abs(prof(r) - prof(q)).mean()
            v -= (6 if q['L'] == L else 3) * max(0, 1 - near / 1.5) * (1 if gap > 32 else 1.6)
        return v
    b = max(pool[L], key=val)
    if val(b) > -1e8: out.append(b)
out.sort(key=lambda r: (r['L'], r['s']))
json.dump(out, open(f'an/{name}.pick{"" if V is None else "v"}.json', 'w'))
print(name)
for r in out:
    t = D['T0'] + r['s']*D['ib']; print(f"  {r['L']:2} beat {r['s']}({r['s']%4+1}) {int(t//60)}:{t%60:05.2f} {t/D['dur']:.0%} tot={r['total']:.0f}", ' '.join(f"{k}={r[k]:.1f}" for k in ('score','nxt','bef','seam','one','hi','drift','lev','low','mid')), V and V[f"{r['s']}_{r['L']}"] or '')
