import sys, json; sys.path.insert(0,'/tmp/ph/src')
from opt6 import *
from seg7 import ps7
import evalph, glob, os
USE_D = len(sys.argv) > 1
g7 = lambda **k: (lambda t: ps7(*arr(t), bd=(np.array(t['barD']) if USE_D and 'barD' in t else None), **k))
grid = dict(lam=[.8,.9,1.0,1.1,1.2,1.3,1.5,1.7], wr=[0,.15,.3,.45,.6], phase=[0,.1,.2,.3,.5], brk=[0,.3,.5], c4=[.3,.6,1.0], sub=[.7,.9,1.1,1.3], wj=[.2,.4,.6], wE=[.6,1.2])
if USE_D: grid['wd'] = [0,.15,.3,.5,.8]
cur = dict(lam=1.0, wr=0, phase=0, brk=0, c4=.6, sub=.7, wj=.4, wE=1.2, wd=0)
bm = ev6(g7(**cur), A); best = bm['obj6']; print('start', fmt6(bm), flush=True)
for rnd in range(4):
    ch = False
    for k, vals in grid.items():
        for v in vals:
            if v == cur[k]: continue
            c = dict(cur, **{k: v}); m = ev6(g7(**c), A)
            if m['obj6'] > best + .004 and m['OK'] >= .95: best, cur, bm, ch = m['obj6'], c, m, True; print(rnd, k, v, fmt6(m), flush=True)
    if not ch: break
print('final', cur); json.dump(cur, open('/tmp/ph/best11%s.json' % ('d' if USE_D else ''),'w'))
print('A', fmt6(ev6(g7(**cur), A))); print('B', fmt6(ev6(g7(**cur), B)))
print('baseB', fmt6(ev6(g7(), B)))
