import numpy as np, glob, re, sys
sys.path.insert(0, '/home/user/beatfix'); import fix, beatthis as B
truth = {}
for l in open('tempo2.txt'):
    m = re.match(r'(\S+) lib\s+([\d.]+) ours\s+([\d.]+) onset-env\s+([\d.]+) whole-net\s+([\d.]+) \| net-fit ours ([\d.]+) onset ([\d.]+) net ([\d.]+)', l)
    if m: truth[m[1]] = (float(m[5]), float(m[8]), float(m[2]))
def sim(k, extras, span, margin):
    z = np.load(f'dump/{k}.npz'); BL = z['BL']; n = len(BL); have = np.zeros(n, bool)
    starts = sorted(set(list(range(0, max(1, n - 500), 3000)) + [max(0, n - 500)])) + [e for e in extras if n > e + 1500]
    for st in starts: have[max(0, st):min(n, st + 500)] = True
    bl = np.where(have, BL, -50); ibi0 = float(z['ibi_lib'])
    g0, z0 = fix.fitZ(bl, have, ibi0, .006)
    g1, z1 = fix.fitZ(bl, have, ibi0, span)
    g = g1 if (g1 is not None and z1 >= z0 + margin) else g0; zz = max(z0, z1)
    if zz < .5:
        (g, zz), r = max(((fix.fitZ(bl, have, ibi0 / r, .006), r) for r in fix.RATIOS), key=lambda x: x[0][1])
        if zz < .5: return None
    return 60 / g[1]
cfgs = {'current': ([], .006, 0), '20s,.012': ([1000], .012, 0), '20s,.008': ([1000], .008, 0), '20s+40s,.012': ([1000, 2000], .012, 0),
        '20s,.012,m.1': ([1000], .012, .1), '20s+40s,.012,m.1': ([1000, 2000], .012, .1), '20s,.008,m.1': ([1000], .008, .1)}
for name, (ex, sp, mg) in cfgs.items():
    bad = []; 
    for k, (tb, tf, lib) in sorted(truth.items()):
        if tf < .5: continue
        b = sim(k, ex, sp, mg)
        if b is None or min(abs(b / tb - 1), abs(b / tb / 2 - 1), abs(b / tb * 2 - 1)) > .002: bad.append(f"{k}:{'none' if b is None else round(b,2)}/{tb}")
    print(f'{name:18s} wrong {len(bad)}: ', ' '.join(bad))
