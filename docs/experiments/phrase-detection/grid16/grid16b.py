import sys, json; sys.path.insert(0,'/tmp/ph/src'); sys.path.insert(0,'/home/user/djg/app/backend')
import numpy as np, glob, os
import djg_backend.analysis.postprocess as P
R = json.load(open('/tmp/ph/grid16.json'))
def evidence(t):
    bc, be, bf = (np.array(t[k]) for k in ('barC','barE','barF')); s, e = P._ph_body(bf)
    C = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9); F = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    E = np.log(be + 1e-4)[:, None]; E = (E - E.mean()) / (E.std() + 1e-9)
    nov = P._ph_novelty(np.hstack([C * 2.5, F * .6, E * P.PH_WE])); band = bf[:, -4:]; n = len(bf); jd = np.zeros(n)
    for i in range(2, n - 1):
        k = min(4, i, n - i)
        if k >= 2: jd[i] = np.abs(band[i:i + k].mean(0) - band[i - k:i].mean(0)).max()
    ev = nov + P.PH_WJ * np.clip(jd * 4.343 / 6, 0, P.PH_CAP); ev[:s] = 0; ev[e:] = 0; return ev
tot = dict(sb=0, eb=0, n=0)
for r in R:
    t = json.load(open('/tmp/ph/rawown/' + r['nm'] + '.mp3.json')); ev = evidence(t)
    pk = [i for i in range(1, len(ev) - 1) if ev[i] >= ev[max(0, i - 2):i + 3].max() and ev[i] > 0]
    pk = sorted(pk, key=lambda i: -ev[i])[:10]                     # 10 strongest raw changes, no grid assumed
    ph4 = [np.mean([(b - o) % 4 == 0 for b in pk]) for o in range(4)]; bo = int(np.argmax(ph4))
    sb = int(round(r['S'] / 4)) % 4; eb = int(round(r['E'] / 4)) % 4   # edges snapped to the nearest bar line
    near = np.mean([min((b - bo) % 4, (bo - b) % 4) <= 1 for b in pk])
    tot['sb'] += ph4[sb] == max(ph4); tot['eb'] += ph4[eb] == max(ph4); tot['n'] += 1
    print('%-34s top-10 raw changes on best 4-bar phase %3.0f%% (within 1 bar %3.0f%%) | phase from start snapped %3.0f%% | from end snapped %3.0f%%' % (r['nm'][:34], 100 * max(ph4), 100 * near, 100 * ph4[sb], 100 * ph4[eb]))
print(tot)
