import sys; sys.path.insert(0,'/tmp/ph/src')
from opt import *
grid = dict(lam=[.9,1.0,1.1,1.2,1.3,1.4,1.6], p1=[0,.1,.15,.3,.5], p4=[0,.05,.1,.2], clear=[0,.15,.3,.6,1,99],
            wj=[.2,.3,.4,.6,.8,1.0], comp=['clip','log','sqrt'], cap=[2,3,5,8], jk=[2,3,4], snap=[0,1,2,3], margin=[0,.1,.2,.4,.8],
            snapk=[1,2], wE=[.6,1.2,2.0], wC=[1.5,2.5,3.5], wF=[.3,.6,1.0], soft=[.5,.6,.7,.8,1.0], nsz=[((2,.5),(4,1.),(8,1.)), ((2,1.),(4,1.),(8,1.)), ((1,.5),(2,.5),(4,1.),(8,1.)), ((2,.5),(4,1.),(8,1.),(16,.5)), ((4,1.),(8,1.))])
cur = dict(lam=1.2, p1=.15, p4=.1, clear=.3, wj=.4, comp='clip', cap=3, jk=4, snap=1, margin=.2, snapk=2, wE=1.2, wC=2.5, wF=.6, soft=.6, minL=8, nsz=((2,.5),(4,1.),(8,1.)))
bm = ev(f(**cur), A); best = bm['obj']; print('start', fmt(bm), flush=True)
for rnd in range(3):
    changed = False
    for k, vals in grid.items():
        for v in vals:
            if v == cur[k]: continue
            c = dict(cur, **{k: v}); m = ev(f(**c), A); o = m['obj']
            if o > best + 0.004 and all(m[q] >= bm[q] - .01 for q in ('P','R','X','H','AP')):
                best, cur, bm, changed = o, c, m, True; print(rnd, k, v, fmt(m), flush=True)
    if not changed: break
print('final', cur)
print('A', fmt(ev(f(**cur), A))); print('B', fmt(ev(f(**cur), B)))
import json; json.dump(cur, open('/tmp/ph/best2.json', 'w'))
