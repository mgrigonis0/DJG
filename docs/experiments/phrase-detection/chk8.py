import sys; sys.path.insert(0,'/tmp/ph/src'); sys.path.insert(0,'/home/user/djg/app/backend')
from opt6 import *
import djg_backend.analysis.postprocess as pp
from collections import Counter
def fn(t):
    ed = []; cl, so = pp.phrase_starts(*arr(t), edges_out=ed)
    N = len(t['bars']); lead_end = cl[1] if 0 in ed and len(cl) > 1 else 0; tail = max([x for x in ed if x > 0] or [N])
    return [x for x in cl if lead_end <= x < tail and x not in ed or x == 0 or (x == lead_end and False)], so
def secstats(keys):
    c = Counter(); edges = Counter()
    for k in keys:
        t = T[k]; ed = []; cl, so = pp.phrase_starts(*arr(t), edges_out=ed); N = len(t['bars'])
        b = cl + [N]
        for a, z in zip(b, b[1:]):
            if a in ed: edges['edge %d' % (z - a)] += 1
            else: c[z - a] += 1
    return c, edges
if __name__ == '__main__':
    print('A', fmt6(ev6(fn, A))); print('B', fmt6(ev6(fn, B)))
    c, e = secstats(A + B); print(sorted(c.items())); print(sorted(e.items(), key=lambda x: int(x[0].split()[1])))
