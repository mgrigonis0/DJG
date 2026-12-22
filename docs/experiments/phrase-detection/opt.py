import sys, itertools, json; sys.path.insert(0,'/tmp/ph/src')
from eval3 import *; from seg4 import ps
VC = {k: visible_changes(t) for k, t in T.items()}
def step_targets(t):
    L = bar_levels(t); vc, J = VC[os_key(t)]; out = []
    for v in vc:
        if J[v] < 5: continue
        lo, hi = max(1, v - 2), min(len(L) - 1, v + 2)
        st = [np.abs(L[i] - L[i - 1]).max() for i in range(lo, hi + 1)]
        out.append(lo + int(np.argmax(st)))
    return out
_K = {id(t): k for k, t in T.items()}
os_key = lambda t: _K[id(t)]
ST = {k: step_targets(t) for k, t in T.items()}; HC = {k: harm_changes(t) for k, t in T.items()}
def ev(fn, keys):
    a = dict(n=0, hit=0, ns=0, rec=0, exact=0, hn=0, hh=0, nsub=0, subh=0)
    for k in keys:
        t = T[k]; cl, so = fn(t); cl = [x for x in cl if x > 0]; vc, J = VC[k]; st = [v for v in vc if J[v] >= 5]
        a['n'] += len(cl); a['hit'] += sum(any(abs(m - v) <= 1 for v in vc) for m in cl)
        a['ns'] += len(st); a['rec'] += sum(any(abs(m - v) <= 1 for m in cl) for v in st)
        a['exact'] += sum(v in cl for v in ST[k])
        hc = HC[k]; allm = cl + so; a['hn'] += len(hc); a['hh'] += sum(any(abs(m - v) <= 1 for m in allm) for v in hc)
        a['nsub'] += len(so); a['subh'] += sum(any(abs(m - v) <= 1 for v in hc + vc) for m in so)
    P_ = a['hit']/a['n']; R = a['rec']/a['ns']; X = a['exact']/a['ns']; H = a['hh']/a['hn']; SP = a['subh']/max(1,a['nsub'])
    AP = (a['hit'] + a['subh']) / (a['n'] + a['nsub']); a.update(P=P_, R=R, X=X, H=H, SP=SP, AP=AP, obj=P_ + R + X + .5*H + .5*AP)
    return a
def fmt(a): return f"all-marks-prec {a['AP']:.0%} prec {a['P']:.0%} recall {a['R']:.0%} exact {a['X']:.0%} harm {a['H']:.0%} subtle-ok {a['SP']:.0%} (n {a['n']}+{a['nsub']}) obj {a['obj']:.3f}"
names = sorted(T); A = names[0::2]; B = names[1::2]
f = lambda **k: (lambda t: ps(*arr(t), **k))
