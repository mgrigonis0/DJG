import sys; sys.path.insert(0,'/tmp/ph/src')
from evalph import *; from seg2 import segment2
T = load()
new = lambda t: segment2(np.array(t['barC']), np.array(t['barE']), np.array(t['barF']), lam=1.2, p1=.3, wj=.4, snap=1, margin=.2)[0]
for nm, fn in (('old', old), ('new', new)):
    offs = []
    for t in T.values():
        vc, J = visible_changes(t); strong = [v for v in vc if J[v] >= 5]; m = [x for x in fn(t) if x > 0]
        for v in strong:
            if m:
                d = min(m, key=lambda x: abs(x - v)) - v
                if abs(d) <= 4: offs.append(d)
    offs = np.array(offs)
    print(nm, 'strong changes with a mark within 4 bars:', len(offs), ' exactly on:', (offs == 0).sum(), ' late:', (offs > 0).sum(), ' early:', (offs < 0).sum(), ' 2+ bars off:', (abs(offs) >= 2).sum())
