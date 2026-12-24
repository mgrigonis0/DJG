"""python judge_glide.py d/g found.json|.pk : passing notes, settled notes, vibrato"""
import sys, json, pickle
p, v = sys.argv[1].rsplit('/', 1); A = json.load(open(f'{p}/truth_{v}.json')); f = sys.argv[2]
B = [dict(t=q['time'], e=q['time'] + q['held'], p=q['pitch'], sure=q['sure']) for q in json.load(open(f))['notes']] if f.endswith('.json') else pickle.load(open(f, 'rb'))['N']
N = A['notes']; true = lambda q: any(n['pitch'] == q['p'] and n['time'] - .12 < q['t'] < n['time'] + n['held'] + .12 for n in N)
bad = [q for q in B if not true(q) and any(a - .05 < (q['t'] + min(q['e'], q['t'] + .3)) / 2 < b + .05 and any(min(x, y) - .6 + s < q['p'] < max(x, y) + .6 + s for s in (0, -12, 12)) for a, b, x, y in A['glides'])]
o = dict(passing_notes=len(bad), passing_sure=sum(bool(q['sure']) for q in bad))
for s in ('slide', 'bass8'): T = [n for n in N if n['sound'] == s]; o[s + '_settled'] = f"{sum(any(q['p'] == n['pitch'] and n['time'] - .1 < q['t'] < n['time'] + n['held'] * .7 for q in B) for n in T)}/{len(T)}"
V = [[q for q in B if q['t'] < n['time'] + n['held'] - .05 and q['e'] > n['time'] + .05 and abs(q['p'] - n['pitch']) <= 1] for n in A['vibrato']]; o['vibrato_as_one_note'] = f'{sum(len({q["p"] for q in x}) == 1 and len(x) == 1 for x in V)}/{len(V)}'; o['vibrato_missed'] = sum(not x for x in V); o['vibrato_wrong_key'] = sum(any(q['p'] != n['pitch'] for q in x) for x, n in zip(V, A['vibrato'])); print(json.dumps(o))
