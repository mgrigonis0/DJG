import sys; sys.path.insert(0,'/tmp/ph/src')
from opt6 import *
from seg7 import ps7
g7 = lambda **k: (lambda t: ps7(*arr(t), **k))
b = dict(lam=1.0, sub=.7)
for name, kw in [('new', {}), ('ph.1', dict(phase=.1)), ('ph.2', dict(phase=.2)), ('ph.3', dict(phase=.3)), ('wr.15', dict(wr=.15)), ('wr.15 lam1.1', dict(wr=.15, lam=1.1)),('brk.3',dict(brk=.3))]:
    k = dict(b, **kw); print(name, 'all', fmt6(ev6(g7(**k), A+B)), flush=True)
