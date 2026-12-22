from chk8 import *
def setp(c):
    pp.PH_LAM = c['lam']; pp.PH_LEN[4] = c['c4']; pp.PH_LAST = c['last']; pp.PH_SUB = c['sub']
    pp.PH_PICK = {1: .2 * c['pk'], 2: .4 * c['pk'], 3: .8 * c['pk']}
grid = dict(lam=[.8, .9, 1.0, 1.1, 1.2, 1.3, 1.5], c4=[.3, .6, 1.0, 1.5], last=[0, .3, .8], pk=[0, .5, 1, 2, 4], sub=[.7, .9, 1.1])
cur = dict(lam=1.0, c4=.6, last=.3, pk=1, sub=.9)
def m(c, keys): setp(c); return ev6(fn, keys)
bm = m(cur, A); best = bm['obj6']; print('start', fmt6(bm), flush=True)
for rnd in range(3):
    ch = False
    for k, vals in grid.items():
        for v in vals:
            if v == cur[k]: continue
            c = dict(cur, **{k: v}); r = m(c, A)
            if r['obj6'] > best + .004 and r['OK'] >= .95: best, cur, bm, ch = r['obj6'], c, r, True; print(rnd, k, v, fmt6(r), flush=True)
    if not ch: break
print('final', cur); print('A', fmt6(m(cur, A))); print('B', fmt6(m(cur, B)))
