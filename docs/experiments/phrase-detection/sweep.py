import sys, itertools; sys.path.insert(0,'/tmp/ph/src')
from evalph import *; from seg2 import segment2
T = load(); names = sorted(T); A = {k: T[k] for k in names[0::2]}; B = {k: T[k] for k in names[1::2]}
def tot(fn, S):
    s = [score(fn(t), t) for t in S.values()]; s = {k: sum(x[k] for x in s) for k in s[0]}
    p = s['hit']/max(1,s['n']); r = s['rec']/max(1,s['nstrong']); s['f'] = 2*p*r/(p+r+1e-9); s['p']=p; s['r']=r; return s
f = lambda **k: (lambda t: segment2(np.array(t['barC']), np.array(t['barE']), np.array(t['barF']), **k)[0])
res = []
for lam, p1, wj in itertools.product((1.0, 1.2, 1.4, 1.6), (.15, .3, .5), (.3, .4, .5)):
    res.append((tot(f(lam=lam, p1=p1, wj=wj, snap=1, margin=.2), A)['f'], lam, p1, wj))
res.sort(reverse=True)
for r in res[:6]: print('tune', r)
_, lam, p1, wj = res[0]
for nm, S in (('tune half', A), ('check half', B), ('all', T)):
    o = tot(old, S); n = tot(f(lam=lam, p1=p1, wj=wj, snap=1, margin=.2), S)
    print(f"{nm:10s} OLD marks {o['n']} on-change {o['p']:.0%} caught {o['r']:.0%} doubles {o['dbl']} | NEW marks {n['n']} on-change {n['p']:.0%} caught {n['r']:.0%} doubles {n['dbl']}")
