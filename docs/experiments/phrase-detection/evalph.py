import json, glob, sys, os, numpy as np
sys.path.insert(0, '/home/user/djg/app/backend')
from djg_backend.analysis.postprocess import segment as seg_old

def o8_of(t):
    bars = np.array(t['bars']); bc = np.array(t['barC']); be = np.array(t['barE'])
    nov = np.zeros(len(bars))
    for i in range(4, len(bars) - 4):
        a = bc[i-4:i].mean(0); b = bc[i:i+4].mean(0)
        nov[i] = np.linalg.norm(a/(a.sum()+1e-9) - b/(b.sum()+1e-9))*3 + abs(np.log((be[i:i+4].mean()+1e-4)/(be[i-4:i].mean()+1e-4)))
    return int(np.argmax([nov[o::8].sum() for o in range(8)]))

def old(t):
    return seg_old(np.array(t['barC']), np.array(t['barE']), np.array(t['barF']), o8_of(t))[0]

def bar_levels(t):
    """what the user sees: lo/mi/hi waveform bands, mean per bar, in dB"""
    wf = t['wf']; r = wf['rate']; bars = list(t['bars']) + [t['dur']]
    L = np.zeros((len(t['bars']), 3))
    for k, b in enumerate(('lo', 'mi', 'hi')):
        v = np.array(wf[b], float)
        for i in range(len(t['bars'])):
            a, z = int(bars[i]*r), max(int(bars[i]*r)+1, int(bars[i+1]*r))
            L[i, k] = v[a:z].mean() if z <= len(v) else v[a:].mean() if a < len(v) else 0
    return 20*np.log10(L + 1)

def visible_changes(t, th=3.0):
    L = bar_levels(t); n = len(L); J = np.zeros(n)
    from seg3 import body
    s, e = body(np.array(t['barF']))          # fades from / into silence at the ends are not changes
    for i in range(s + 2, e - 2):
        K = min(4, i - s, e - i)
        J[i] = np.abs(L[i:i+K].mean(0) - L[i-K:i].mean(0)).max()
    pk = [i for i in range(2, n-2) if J[i] >= th and J[i] == J[max(0, i-4):i+5].max()]
    return pk, J

def score(marks, t, tol=1):
    marks = sorted(m for m in marks if m > 0)
    vc, J = visible_changes(t); strong = [v for v in vc if J[v] >= 5]
    hit = sum(any(abs(m - v) <= tol for v in vc) for m in marks)
    rec = sum(any(abs(m - v) <= tol for m in marks) for v in strong)
    dbl = sum(1 for a, b in zip(marks, marks[1:]) if b - a < 8)
    return dict(n=len(marks), hit=hit, nstrong=len(strong), rec=rec, dbl=dbl)

def load():
    return {os.path.basename(p)[:-9]: json.load(open(p)) for p in sorted(glob.glob('/tmp/ph/raw/*.json'))}

def report(fns, T):
    for name, fn in fns.items():
        S = [score(fn(t), t) for t in T.values()]
        tot = {k: sum(s[k] for s in S) for k in S[0]}
        print(f"{name:10s} marks {tot['n']:4d}  on a visible change {tot['hit']/max(1,tot['n']):.0%}  "
              f"strong changes caught {tot['rec']}/{tot['nstrong']} ({tot['rec']/max(1,tot['nstrong']):.0%})  marks <8 bars apart {tot['dbl']}")
if __name__ == '__main__':
    T = load(); print(len(T), 'tracks'); report({'old': old}, T)
