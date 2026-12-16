"""Builds report.html: v2 score + curve with sections, v1 score alongside."""
import json, sys
import numpy as np
v2 = json.load(open(sys.argv[1])); v1 = json.load(open(sys.argv[2]))
STEP = 4  # 0.5 s steps -> 2 s points

def sections(kick, tension):
    """Parts of the track from the kick: no kick at the start = Intro, at the
    end = Outro, in the middle = Breakdown; the end of a breakdown where
    tension (bright/noisy sounds with no kick) is high = Build-up."""
    k = np.asarray(kick); t = np.asarray(tension)
    nokick = k < 0.3
    segs = []; s0 = 0
    for i in range(1, len(k) + 1):
        if i == len(k) or nokick[i] != nokick[s0]:
            segs.append([s0, i, bool(nokick[s0])]); s0 = i
    changed = True
    while changed and len(segs) > 1:
        changed = False
        for j, (a, b, l) in enumerate(segs):
            if b - a < 8:
                kk = j - 1 if j > 0 else j + 1
                segs[kk][0] = min(segs[kk][0], a); segs[kk][1] = max(segs[kk][1], b)
                segs.pop(j); changed = True; break
        merged = []
        for sg in segs:
            if merged and merged[-1][2] == sg[2]: merged[-1][1] = sg[1]
            else: merged.append(sg)
        segs = merged
    out = []
    for j, (a, b, l) in enumerate(segs):
        if not l:
            out.append(dict(a=a, b=b, name='Main')); continue
        name = 'Intro' if j == 0 else 'Outro' if j == len(segs) - 1 else 'Breakdown'
        if name != 'Outro':
            e = b
            while e > a and t[e - 1] >= 0.35: e -= 1
            if b - e >= 4 and e - a >= 4:
                out.append(dict(a=a, b=e, name=name)); out.append(dict(a=e, b=b, name='Build-up')); continue
        out.append(dict(a=a, b=b, name=name))
    return out

rows = []
for k, v in sorted(v2.items(), key=lambda x: -x[1]['energy_raw']):
    c = v['curve']
    curve = [round(sum(c[i:i + STEP]) / len(c[i:i + STEP]), 2) for i in range(0, len(c), STEP)]
    pool = lambda x: [sum(x[i:i + STEP]) / len(x[i:i + STEP]) for i in range(0, len(x), STEP)]
    kick, tens = pool(v['kick']), pool(v['tension'])
    rows.append(dict(artist=v['artist'], title=v['title'], bpm=v['bpm'], energy=v['energy'],
                     v1=v1[k]['energy'], new=bool(v.get('new')), low=v['energy_low'], peak=v['energy_peak'],
                     ing=v['ingredients_0to1'], curve=curve, sections=sections(kick, tens)))
html = open(sys.argv[3]).read().replace('__DATA__', json.dumps(rows))
open(sys.argv[4], 'w').write(html)
