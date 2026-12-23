import sys, itertools; sys.path.insert(0,'/tmp/ph/src')
from evalph import *; from seg3 import strong_soft
import djg_backend.analysis.postprocess as P
T = load()
def harm_changes(t, th=.95):
    bc = np.array(t['barC']); C = bc/(np.linalg.norm(bc,axis=1,keepdims=True)+1e-9); n=len(C); S=np.ones(n)
    for i in range(4, n-4):
        a=C[i-4:i].mean(0); b=C[i:i+4].mean(0); S[i]=a@b/(np.linalg.norm(a)*np.linalg.norm(b))
    return [i for i in range(4,n-4) if S[i] < th and S[i] == S[max(0,i-4):i+5].min()]
def evaluate(fn, S=T):
    tot = dict(n=0, hit=0, nstrong=0, rec=0, dbl=0, hh=0, hn=0, edge=0)
    for t in S.values():
        m = fn(t); s = score(m, t)
        for k in s: tot[k] += s[k]
        hc = harm_changes(t); tot['hn'] += len(hc); tot['hh'] += sum(any(abs(x-v)<=1 for x in m) for v in hc)
        n=len(t['bars']); tot['edge'] += sum(1 for x in m if 0 < x and (x >= n-3))
    return tot
def line(name, s):
    print(f"{name:28s} marks {s['n']:4d} on-visible {s['hit']/s['n']:.0%} strong-caught {s['rec']/s['nstrong']:.0%} harmonic-caught {s['hh']/s['hn']:.0%} doubles {s['dbl']} in-last-3-bars {s['edge']}")
arr = lambda t: tuple(np.array(t[k]) for k in ('barC','barE','barF'))
if __name__ == '__main__':
    line('old', evaluate(old))
    line('PR14', evaluate(lambda t: P.phrase_starts(*arr(t))))
    line('PR14+trim', evaluate(lambda t: strong_soft(*arr(t))[0]))
    for clear in (.3, .5):
        for p1 in (.3, .15):
            line(f'trim clear{clear} p1{p1}', evaluate(lambda t: strong_soft(*arr(t), clear=clear, p1=p1)[0]))
    for sf in (.6, .7, .8):
        line(f'trim + soft{sf} (all marks)', evaluate(lambda t: sum(strong_soft(*arr(t), soft=sf), [])))
