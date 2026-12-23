import sys, json, glob, os; sys.path.insert(0,'/tmp/ph/src'); sys.path.insert(0,'/home/user/djg/app/backend')
import numpy as np
from djg_backend.analysis.postprocess import phrase_starts
from laststrong import strengths
R = []
for p in sorted(glob.glob('/tmp/ph/rawown/*.json')):
    t = json.load(open(p)); nm = os.path.basename(p)[:-9]
    bars = np.array(t['bars']); ibi = np.median(np.diff(bars)) / 4; b0 = bars[0]
    wf = t['wf']; tot = np.array(wf['lo']) + np.array(wf['mi']) + np.array(wf['hi']); rate = wf['rate']
    on = np.where(tot > .1 * np.median(tot))[0]; t_on, t_off = on[0] / rate, (on[-1] + 1) / rate
    S = int(round((t_on - b0) / ibi)); E = int(round((t_off - b0) / ibi))      # beat index of first audible beat / end
    ed = []; cl, so = phrase_starts(np.array(t['barC']), np.array(t['barE']), np.array(t['barF']), ed)
    lead = cl[1] if 0 in ed and len(cl) > 1 else None
    marks = [m for m in cl if m > 0 and m != lead and m not in ed]
    mb = np.array([4 * m for m in marks])                                     # marks as beat indices
    st = strengths(t, cl, ed); top = sorted(marks, key=lambda m: -st.get(m, (0,))[0])[:max(2, len(marks) // 3)]
    hit = lambda ph, B=mb: float(np.mean((B - ph) % 16 == 0)) if len(B) else 0
    rates = [hit(ph) for ph in range(16)]; best = int(np.argmax(rates))
    ps, pe = S % 16, E % 16
    ptop = int(np.argmax([hit(ph, np.array([4 * m for m in top])) + 1e-3 * rates[ph] for ph in range(16)]))
    off = [m for m in marks if (4 * m - best) % 16]
    R.append(dict(nm=nm, n=len(marks), best=best, rbest=rates[best], start=ps, rstart=rates[ps], end=pe, rend=rates[pe],
                  top=ptop, rtop=rates[ptop], S=S, E=E, Eoff=E % 4, off=off, bars=len(bars)))
for r in R:
    print('%-38s marks %2d | best ph %2d %3.0f%% | start ph %2d %3.0f%% (first beat %d) | end ph %2d %3.0f%% (end beat %d, %d beats past a bar line) | strongest ph %2d %3.0f%% | off-grid marks (bars) %s' % (
        r['nm'][:38], r['n'], r['best'], 100*r['rbest'], r['start'], 100*r['rstart'], r['S'], r['end'], 100*r['rend'], r['E'], r['Eoff'], r['top'], 100*r['rtop'], r['off']))
w = lambda k: sum(abs(r['r' + k] - r['rbest']) < 1e-9 for r in R)
print('matches best: start', w('start'), 'end', w('end'), 'strongest', w('top'), 'of', len(R))
print('mean hit: best %.0f%% start %.0f%% end %.0f%% strongest %.0f%%' % tuple(100*np.mean([r['r'+k] for r in R]) for k in ('best','start','end','top')))
json.dump(R, open('/tmp/ph/grid16.json','w'))
