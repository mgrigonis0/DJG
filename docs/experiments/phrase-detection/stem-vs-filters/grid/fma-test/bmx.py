import sys, json, numpy as np
sys.path.insert(0, '/home/user/djg/app/backend'); import djg_backend.analysis.postprocess as P
t = json.load(open('/home/user/fmatest/raw/28.json')); bc, be, bf = (np.array(t[k]) for k in ('barC','barE','barF'))
bars = np.append(t['bars'], t['dur']); mm = lambda x: f'{int(x//60)}:{x%60:05.2f}'
ev = P._ph_evidence(bc, be, bf); s, e = P._ph_body(bf); e2 = ev.copy(); e2[:s+P.GR_EDGE] = 0; e2[max(0,e-P.GR_EDGE):] = 0
pk = P._gr_peaks(e2); strong = sorted(sorted(pk, key=lambda i: -e2[i])[:max(10, len(pk)//2)])
g = P.grid16(bc, be, bf); print('bpm', t['bpm'], 'anoms', [(a['kind'], a['a'], a['b'], mm(bars[a['a']]), mm(bars[a['b']]), a['phase']) for a in g['anomalies']])
print('strong:', [(i, mm(bars[i]), round(ev[i],2), int(g['phase'][i]), (i-g['phase'][i])%4) for i in strong])
lvl = 10*np.log10(be+1e-9); med = np.median(lvl[s:e])
print('bars 28-60 level dB rel median, ev, phase:')
for i in range(28, 62): print(i, mm(bars[i]), round(lvl[i]-med,1), round(ev[i],2), int(g['phase'][i]), '*' if i in strong else '')
# change-point fit for the 2nd shift: old phase -> new phase, all candidate q
a2 = g['anomalies'][1]; old = g['anomalies'][0]['phase']; new = a2['phase']
k = (new-old)%4; last_old = max([i for i in strong if i < a2['a']+4 and (i-old)%4==0] or [a2['a']-1])
w = {i: ev[i] for i in strong if last_old < i < e}
fit = lambda q: (sum(v for i,v in w.items() if i<q and (i-old)%4==0) + sum(v for i,v in w.items() if i>=q and (i-new)%4==0) + ev[q])
print('old', old, 'new', new, 'k', k, 'last_old', last_old, mm(bars[last_old]))
for q in range(last_old+1, e-P.GR_EDGE):
    if (q-new)%4==0: print('  q', q, mm(bars[q]), 'insert', mm(bars[q-k]), '-', mm(bars[q]), 'fit', round(fit(q),2), 'ev[q]', round(ev[q],2))
