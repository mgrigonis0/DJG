import sys; sys.path.insert(0,'/tmp/ph/src')
from opt import *
from seg5 import ps5
def gridstats(fn, keys):
    std = tot = 0
    for k in keys:
        t = T[k]; cl, so = fn(t); m = sorted(set(cl + so)); n = len(t['bars'])
        for a, b in zip(m[1:], m[2:]):          # inner sections (not the intro, not the outro)
            tot += 1; std += (b - a) in (8, 16, 32, 64)
    return std / max(1, tot), tot
def ev5(fn, keys):
    a = ev(fn, keys); gs, nt = gridstats(fn, keys); a['G'] = gs; a['obj5'] = a['P'] + a['R'] + .5 * a['H'] + .5 * a['AP'] + 1.5 * gs
    return a
def fmt5(a): return fmt(a).split(' obj')[0] + f" | sections 8/16/32/64 {a['G']:.0%} obj5 {a['obj5']:.3f}"
g5 = lambda **k: (lambda t: ps5(*arr(t), **k))
