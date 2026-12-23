import sys, json; sys.path.insert(0,'/tmp/ph/src')
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): from grid16b import evidence, R
import numpy as np
from PIL import Image, ImageDraw
PEN = 2.5                         # cost of shifting the grid partway (in evidence units)
def peaks(ev):
    n = len(ev); pk = [i for i in range(1, n - 1) if ev[i] >= ev[max(0, i - 2):i + 3].max() and ev[i] > 0]
    pk = sorted(pk, key=lambda i: -ev[i])[:12]; return sorted(pk)
def viterbi(ev, pk):
    n = len(ev); w = np.zeros(n); w[pk] = ev[pk]; PEN = 1.5 * np.median(ev[pk])   # a shift needs ~2 changes to pay
    S = np.zeros(4); back = []
    for b in range(n):
        gain = np.array([w[b] if (b - o) % 4 == 0 else 0 for o in range(4)])
        stay = S; sw = S.max() - PEN
        bk = [o if stay[o] >= sw else int(np.argmax(S)) for o in range(4)]
        S = np.maximum(stay, sw) + gain; back.append(bk)
    o = int(np.argmax(S)); path = [0] * n
    for b in range(n - 1, -1, -1): path[b] = o; o = back[b][o]
    # a shift has to be backed by at least 2 strong changes on the new line before the next shift, else undo it
    while True:
        sh = [0] + [b for b in range(1, n) if path[b] != path[b - 1]] + [n]
        bad = None
        for a, z in zip(sh[1:-1], sh[2:]):
            if sum(1 for b in pk if a <= b < z and (b - path[a]) % 4 == 0) < 2: bad = (a, z); break
        if bad is None: return path
        a, z = bad
        for b in range(a, z): path[b] = path[a - 1]
def draw(r, W=1100, H=90, CW=230):
    t = json.load(open('/tmp/ph/rawown/' + r['nm'] + '.mp3.json')); ev = evidence(t); n = len(ev); pk = peaks(ev)
    bars = t['bars']; dur = t['dur']; bx = lambda b: (bars[b] if b < n else dur) / dur * W
    votes = np.array([sum(ev[b] for b in pk if (b - o) % 4 == 0) for o in range(4)]); vo = int(np.argmax(votes))
    strong = [b for b in pk if ev[b] >= np.sort(ev[pk])[-4]]
    lo_ = max(strong) % 4; mid = min(strong, key=lambda b: abs(b - n / 2)) % 4
    path = viterbi(ev, pk); shifts = [b for b in range(1, n) if path[b] != path[b - 1]]
    img = Image.new('RGB', (W + CW, H + 60), (18, 18, 18)); d = ImageDraw.Draw(img); y0 = 16
    wf = t['wf']; tot = np.array(wf['lo']) + np.array(wf['mi']) + np.array(wf['hi']); cols = np.linspace(0, len(tot), W + 1).astype(int)
    for x in range(W):
        a = tot[cols[x]:max(cols[x] + 1, cols[x + 1])].mean(); amp = min(1, a / 400) * H / 2
        d.line([(x, y0 + H / 2 - amp), (x, y0 + H / 2 + amp)], fill=(70, 70, 80))
    for b in range(n):                                            # the 16-beat grid (with shifts)
        if (b - path[b]) % 4 == 0: d.line([(bx(b), y0), (bx(b), y0 + H)], fill=(60, 140, 255) if b not in shifts else (255, 0, 255), width=2)
    emax = ev[pk].max()
    for b in pk:                                                  # strong changes: height = strength
        h = ev[b] / emax * (H - 6); on = (b - path[b]) % 4 == 0
        d.line([(bx(b), y0 + H), (bx(b), y0 + H - h)], fill=(80, 230, 110) if on else (255, 70, 70), width=4)
    for b in shifts: d.text((bx(b) + 3, y0 + 2), 'SHIFT', fill=(255, 0, 255))
    d.text((2, 1), r['nm'][:60], fill=(230, 230, 230))
    # vote chart: 16 beat phases, only 0/4/8/12 can get votes (changes sit on bar lines)
    cx = W + 20; cy = y0 + H; vm = votes.max()
    for p in range(16):
        v = votes[p // 4] if p % 4 == 0 else 0; h = v / vm * (H - 20)
        col = (80, 230, 110) if p == 4 * vo else (120, 120, 130)
        d.rectangle([cx + p * 12, cy - h, cx + p * 12 + 9, cy], fill=col)
    for lab, o, dy, c in (('V', vo, 0, (80, 230, 110)), ('L', lo_, 12, (255, 170, 60)), ('M', mid, 24, (200, 160, 255))):
        d.text((cx + 4 * o * 12 + 1, cy + 3 + dy), lab, fill=c)
    d.text((cx, y0 - 14), 'votes per 16-beat phase', fill=(200, 200, 200))
    hits = np.mean([(b - path[b]) % 4 == 0 for b in pk])
    d.text((4, y0 + H + 18), 'grid hits %d of %d strong changes (%.0f%%)   vote phase: beat %d   last-mark anchor: beat %d %s   middle anchor: beat %d %s   shifts: %s' % (
        sum((b - path[b]) % 4 == 0 for b in pk), len(pk), 100 * hits, 4 * vo, 4 * lo_, 'OK' if lo_ == vo else 'WRONG', 4 * mid, 'OK' if mid == vo else 'WRONG',
        ', '.join('bar %d' % (b + 1) for b in shifts) or 'none'), fill=(220, 220, 220))
    return img, dict(nm=r['nm'], vo=vo, lo=lo_, mid=mid, shifts=shifts, hits=hits, hits1=np.mean([(b - vo) % 4 == 0 for b in pk]))
out = sys.argv[1]; S = []
for i, r in enumerate(R, 1):
    img, s = draw(r); img.save('%s/%02d.png' % (out, i)); S.append(s); print(s['nm'][:30], 'vote', s['vo'], 'last', s['lo'], 'mid', s['mid'], 'shifts', s['shifts'], 'hits %.0f%% (one phase %.0f%%)' % (100 * s['hits'], 100 * s['hits1']))
print('mean hits with shifts %.0f%%, one phase %.0f%%' % (100 * np.mean([s['hits'] for s in S]), 100 * np.mean([s['hits1'] for s in S])))
