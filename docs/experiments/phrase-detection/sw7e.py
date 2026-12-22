import sys; sys.path.insert(0,'/tmp/ph/src')
from opt6 import *
from seg7 import ps7
g7 = lambda **k: (lambda t: ps7(*arr(t), **k))
for k in [dict(), dict(lam=1.0), dict(lam=1.0, sub=.7), dict(lam=1.0, sub=1.1)]:
    print(k, 'A', fmt6(ev6(g7(**k), A))); print(k, 'B', fmt6(ev6(g7(**k), B)), flush=True)
