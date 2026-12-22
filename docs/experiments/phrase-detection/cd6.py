import sys, json; sys.path.insert(0,'/tmp/ph/src')
from opt6 import *
grid = dict(lam=[.8,1.0,1.2,1.4,1.6], c24=[0,.2,.4,.8], c4=[.3,.6,1.0,1.5], c2=[2.0,2.5,3.5], c13=[2.5,4.0,6.0], c48=[.3,.8,1.5],
            cfirst=[.5,1.0,1.5,3.0], ctail=[0,.3,.8], lam_sub=[.7,.9,1.1,1.3], sub_step=[4,8], vote=[0,.5,.7,.85,1.0], wj=[.2,.4,.6,.8], cap=[2,3], wE=[.6,1.2])
cur = json.load(open('/tmp/ph/best9.json')); cur.update(c2=2.5, ctail=.3)
bm = ev6(g6(**cur), A); best = bm['obj6']; print('start', fmt6(bm), flush=True)
for rnd in range(3):
    ch = False
    for k, vals in grid.items():
        for v in vals:
            if v == cur[k]: continue
            c = dict(cur, **{k: v}); m = ev6(g6(**c), A)
            if m['obj6'] > best + .004 and m['OK'] >= .95: best, cur, bm, ch = m['obj6'], c, m, True; print(rnd, k, v, fmt6(m), flush=True)
    if not ch: break
print('final', cur); json.dump(cur, open('/tmp/ph/best10.json','w'))
print('A', fmt6(ev6(g6(**cur), A))); print('B', fmt6(ev6(g6(**cur), B)))
