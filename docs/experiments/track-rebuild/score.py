"""python score.py truth.json found.json"""
import json, sys, numpy as np
A, B = [json.load(open(p)) for p in sys.argv[1:3]]
def match(a, b, tol=.05):
    used = set(); d = []
    for x in a:
        c = [(abs(x - y), i) for i, y in enumerate(b) if i not in used and abs(x - y) < tol]
        if c: q = min(c); used.add(q[1]); d.append(b[q[1]] - x)
    return len(d), round(float(np.median(d)) * 1000, 1) if d else 0
for s in A['drums']['sounds']:
    a = [h[0] for h in A['drums']['hits'] if h[1] == s['id']]; print(s['id'], len(a), {q['id']: (len(b := [h[0] for h in B['drums']['hits'] if h[1] == q['id']]), *match(a, b)) for q in B['drums']['sounds']})
nb = B['notes']; hit = set()
for s in A['sounds']:
    n = [q for q in A['notes'] if q['sound'] == s['id']]; dt = []; dl = []; dv = []; lab = {}
    for q in n:
        c = [(abs(q['time'] - u['time']), i) for i, u in enumerate(nb) if u['pitch'] == q['pitch'] and abs(q['time'] - u['time']) < .08]
        if c: i = min(c)[1]; hit.add(i); u = nb[i]; dt.append(u['time'] - q['time']); dl.append(u['held'] / q['held']); dv.append(u['db'] - q['db']); lab[u['sound']] = lab.get(u['sound'], 0) + 1
    print(s['id'], f'found {len(dt)}/{len(n)}', 'start error ms 10/50/90 %', (np.percentile(dt, [10, 50, 90]) * 1000).round(1).tolist() if dt else '', 'over 30 ms', round(float(np.mean(abs(np.array(dt)) > .03)), 2) if dt else '', 'held ratio', np.percentile(dl, [10, 50, 90]).round(2).tolist() if dl else '', 'level', round(float(np.median(dv)), 1) if dv else '', lab)
print('extra notes', len(nb) - len(hit), 'sure', sum(q['sure'] for i, q in enumerate(nb) if i not in hit), 'of', len(nb))
