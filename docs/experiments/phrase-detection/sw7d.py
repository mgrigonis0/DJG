import sys; sys.path.insert(0,'/tmp/ph/src')
from opt6 import *
from seg7 import ps7
g7 = lambda **k: (lambda t: ps7(*arr(t), bd=np.array(t['barD']), **k))
for wd in (0, .2, .4, .8):
  for lam in (1.0, 1.15, 1.3):
    k = dict(lam=lam, sub=.7, wd=wd); print(wd, lam, fmt6(ev6(g7(**k), A+B)), flush=True)
