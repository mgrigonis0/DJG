import sys; sys.path.insert(0,'/tmp/ph/src')
from opt6 import *
from seg7 import ps7
g7 = lambda **k: (lambda t: ps7(*arr(t), **k))
for name, kw in [('base', {}), ('wr.3', dict(wr=.3)), ('wr.6', dict(wr=.6)), ('wr1', dict(wr=1.)),
                 ('brk.5', dict(brk=.5)), ('brk.8', dict(brk=.8)), ('ph.2', dict(phase=.2)), ('ph.4', dict(phase=.4)), ('ph.7', dict(phase=.7))]:
    a = ev6(g7(**kw), A); b = ev6(g7(**kw), B)
    print(name, 'A', fmt6(a)); print(name, 'B', fmt6(b), flush=True)
