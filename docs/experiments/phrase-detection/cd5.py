import sys, json; sys.path.insert(0,'/tmp/ph/src')
from opt5 import *
import djg_backend.analysis.postprocess as P
cur_n = {}
def score(c, keys):
    a = ev5(g5(**c), keys); o = a['obj5']
    lim = 1.15 * sum(len(sum(map(list, P.phrase_starts(*arr(T[k]))), [])) - 1 for k in keys)
    if a['n'] + a['nsub'] > lim: o -= (a['n'] + a['nsub'] - lim) / 50
    return o, a
grid = dict(lam=[.8,1.0,1.2,1.4,1.6,1.8,2.0], vote=[0,.5,.7,.8,.9,1.0], p8x=[0,.15,.3,.6], p4=[.2,.4,.6,1.0,1.5], p4x=[.3,.5,.8,1.2],
            p2=[.8,1.2,1.8,2.5], p2x=[.8,1.2,1.8], podd=[1.0,1.5,2.0,3.0,5.0], pfirst=[0,.15,.3,.6,1.0], clear=[1.2,1.4,1.6,1.8,2.0,2.4],
            wj=[.2,.4,.6,.8], wE=[.6,1.2])
cur = json.load(open('/tmp/ph/best5.json'))
best, bm = score(cur, A); print('start', round(best,3), fmt5(bm), flush=True)
for rnd in range(3):
    ch = False
    for k, vals in grid.items():
        for v in vals:
            if v == cur[k]: continue
            c = dict(cur, **{k: v}); o, m = score(c, A)
            if o > best + .004: best, cur, bm, ch = o, c, m, True; print(rnd, k, v, round(o,3), fmt5(m), flush=True)
    if not ch: break
print('final', cur); json.dump(cur, open('/tmp/ph/best6.json','w'))
print('A', fmt5(ev5(g5(**cur), A))); print('B', fmt5(ev5(g5(**cur), B)))
