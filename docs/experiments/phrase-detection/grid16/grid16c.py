import sys, json; sys.path.insert(0,'/tmp/ph/src')
from grid16b import evidence, R
import numpy as np
res = {k: [] for k in ('last', 'middle', 'vote')}; agree = {k: 0 for k in res}
for r in R:
    t = json.load(open('/tmp/ph/rawown/' + r['nm'] + '.mp3.json')); ev = evidence(t); n = len(ev)
    pk = [i for i in range(1, n - 1) if ev[i] >= ev[max(0, i - 2):i + 3].max() and ev[i] > 0]
    pk = sorted(pk, key=lambda i: -ev[i])[:10]
    on = lambda o: np.mean([(b - o) % 4 == 0 for b in pk])
    best = max(on(o) for o in range(4))
    strong = [b for b in pk if ev[b] >= np.sort(ev[pk])[-4]]          # the 4 strongest
    ph = dict(last=max(strong) % 4,
              middle=min(strong, key=lambda b: abs(b - n / 2)) % 4,
              vote=int(np.argmax([sum(ev[b] for b in pk if (b - o) % 4 == 0) for o in range(4)])))
    for k, o in ph.items(): res[k].append(on(o)); agree[k] += on(o) == best
for k in res: print(k, 'mean %.0f%%' % (100 * np.mean(res[k])), 'best phase on', agree[k], 'of', len(R))
