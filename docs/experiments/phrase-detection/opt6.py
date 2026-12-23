import sys; sys.path.insert(0,'/tmp/ph/src')
from opt5 import *
from seg6 import ps6
OK = (2, 4, 8, 16, 24, 32, 64)
def lenstats(fn, keys):
    ok = std = tot = 0
    for k in keys:
        t = T[k]; cl, so = fn(t); m = sorted(set(cl))
        for a, b in zip(m[1:], m[2:]):
            tot += 1; ok += (b - a) in OK; std += (b - a) in (8, 16, 32, 64)
    return ok / max(1, tot), std / max(1, tot)
def ev6(fn, keys):
    a = ev(fn, keys); a['OK'], a['G'] = lenstats(fn, keys)
    a['F'] = 2 * a['P'] * a['R'] / (a['P'] + a['R'] + 1e-9); a['obj6'] = 3 * a['F'] + .5 * a['H'] + .3 * a['AP'] + 1.5 * a['OK'] + .5 * a['G']
    return a
def fmt6(a): return fmt(a).split(' obj')[0] + f" | clear sections allowed {a['OK']:.0%} 8/16/32/64 {a['G']:.0%} obj6 {a['obj6']:.3f}"
g6 = lambda **k: (lambda t: ps6(*arr(t), **k))
