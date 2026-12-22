"""Grid phase (which bar of 4 starts a 16-beat block) chosen by the current detector's evidence vs the cheap filters'
evidence, scored against Demucs stem in/out changes. All on the app's own bars (djg_fast raw output)."""
import sys, json, glob, os, numpy as np
sys.path.insert(0, '/home/user/grid/app/backend')
import djg_backend.analysis.postprocess as P

def current_evidence(t):          # copied from phrase-detection/grid16/grid16b.py (the vote's input)
    bc, be, bf = (np.array(t[k]) for k in ('barC', 'barE', 'barF')); s, e = P._ph_body(bf)
    C = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9); F = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    E = np.log(be + 1e-4)[:, None]; E = (E - E.mean()) / (E.std() + 1e-9)
    nov = P._ph_novelty(np.hstack([C * 2.5, F * .6, E * P.PH_WE])); band = bf[:, -4:]; n = len(bf); jd = np.zeros(n)
    for i in range(2, n - 1):
        k = min(4, i, n - i)
        if k >= 2: jd[i] = np.abs(band[i:i + k].mean(0) - band[i - k:i].mean(0)).max()
    ev = nov + P.PH_WJ * np.clip(jd * 4.343 / 6, 0, P.PH_CAP); ev[:s] = 0; ev[e:] = 0
    return ev, (s, e)

def bar_db(power, ft, bars, dur):
    edges = np.append(bars, dur); idx = np.searchsorted(ft, edges)
    out = [power[:, a:max(b, a + 1)].mean(1) for a, b in zip(idx[:-1], idx[1:])]
    return 10 * np.log10(np.array(out) + 1e-10)          # (nbars, k)

def jumps(d):
    n = len(d); J = np.zeros_like(d)
    for i in range(2, n - 1):
        k = min(4, i, n - i)
        if k >= 2: J[i] = d[i:i + k].mean(0) - d[i - k:i].mean(0)
    return J

def filter_evidence(cdb, body):
    J = jumps(cdb[:, [0, 1, 2, 3, 5]])                    # drums, bass, mid harmonic, side, kick band
    ev = np.clip(np.abs(J) / 6, 0, 3).sum(1); s, e = body; ev[:s] = 0; ev[e:] = 0
    return ev

def norm(ev):
    pos = ev[ev > 0]; return ev / (np.percentile(pos, 90) + 1e-9) if len(pos) else ev

def vote_margin(ev, top=10):
    n = len(ev)
    pk = [i for i in range(1, n - 1) if ev[i] >= ev[max(0, i - 2):i + 3].max() and ev[i] > 0]
    pk = sorted(pk, key=lambda i: -ev[i])[:top]
    s = sorted([sum(ev[b] for b in pk if (b - o) % 4 == 0) for o in range(4)])
    return (s[-1] - s[-2]) / (sum(s) + 1e-9)

def vote(ev, top=10):             # grid16c.py 'vote': 10 strongest peaks, phase with the most summed evidence
    n = len(ev)
    pk = [i for i in range(1, n - 1) if ev[i] >= ev[max(0, i - 2):i + 3].max() and ev[i] > 0]
    pk = sorted(pk, key=lambda i: -ev[i])[:top]
    return int(np.argmax([sum(ev[b] for b in pk if (b - o) % 4 == 0) for o in range(4)]))

def stem_events(sdb, floor_db=15, thr=6):
    J = jumps(sdb); fl = sdb.max() - floor_db; ev = []
    for i in range(sdb.shape[1]):
        a = np.abs(J[:, i])
        for b in range(4, len(a) - 3):
            if a[b] < thr or a[b] < a[max(0, b - 2):b + 3].max(): continue
            if max(sdb[b:b + 4, i].mean(), sdb[b - 4:b, i].mean()) < fl: continue
            ev.append(b)
    return np.array(ev, int)

def run(raw_dir='/home/user/stemtest/raw', fr_dir='/home/user/stemtest/out2'):
    rows = []
    for fn in sorted(glob.glob(raw_dir + '/*.json')):
        uid = os.path.basename(fn)[:8]; t = json.load(open(fn))
        z = np.load(os.path.join(fr_dir, uid + '.npz')); bars = np.array(t['bars'])
        sdb = bar_db(z['stem'], z['ft'], bars, t['dur']); cdb = bar_db(z['cheap'], z['ft'], bars, t['dur'])
        evc, body = current_evidence(t); evf = filter_evidence(cdb, body)
        se = stem_events(sdb); se = se[(se >= body[0]) & (se < body[1])]
        share = [float(np.mean(se % 4 == o)) if len(se) else 0 for o in range(4)]
        ref = int(np.argmax(share)); tie = sorted(share)[-1] - sorted(share)[-2] < 1e-9
        ph = dict(current=vote(evc), filters=vote(evf), combined=vote(norm(evc) + norm(evf)))
        mg = dict(current=vote_margin(evc), filters=vote_margin(evf), combined=vote_margin(norm(evc) + norm(evf)))
        cl, _ = P.phrase_starts(np.array(t['barC']), np.array(t['barE']), np.array(t['barF']), [])
        cl = [c for c in cl if c > 0]
        ph['current phrase marks'] = int(np.argmax([sum((c - o) % 4 == 0 for c in cl) for o in range(4)])) if cl else 0
        rows.append(dict(name=t['name'], n=len(bars), stem_events=len(se), share=share, ref=ref, tie=tie, ph=ph, mg=mg))
    return rows

if __name__ == '__main__':
    R = run(); M = list(R[0]['ph'])
    for r in R:
        print(f"{r['name'][:34]:34s} stem events {r['stem_events']:3d} best {r['ref']}{'*' if r['tie'] else ' '} shares "
              + ' '.join(f'{x:.0%}' for x in r['share']) + ' | ' + ' '.join(f"{m.split()[0][:4]} {r['ph'][m]}" for m in M))
    for m in M:
        on = np.mean([r['share'][r['ph'][m]] for r in R]); ok = sum(r['ph'][m] == r['ref'] for r in R if not r['tie'])
        print(f"{m:22s} picks the stem-best phase on {ok}/{sum(not r['tie'] for r in R)} tracks; stem changes on its grid lines {on:.0%}")
    for m in ('current', 'filters', 'combined'):
        print(f"{m:10s} vote margin (winner minus runner-up, share of the vote): median {np.median([r['mg'][m] for r in R]):.0%}, tracks under 10%: {sum(r['mg'][m] < .1 for r in R)}")
    print('current vs filters agree on', sum(r['ph']['current'] == r['ph']['filters'] for r in R), 'of', len(R))
