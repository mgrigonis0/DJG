import sys; sys.path.insert(0,'/tmp/ph/src')
from laststrong import *
from djg_backend.analysis.postprocess import _ph_body
def outro(t):
    bf = np.array(t['barF']); B = bf[:, -4:] * 4.343; n = len(B); s, e = _ph_body(bf)
    ref = np.percentile(B[s:e], 80, axis=0)
    deficit = np.clip(ref - B, 0, 20).mean(1)                    # how far below full, dB, averaged over bands
    full = deficit < 2.5
    ed = []; cl, so = phrase_starts(np.array(t['barC']), np.array(t['barE']), bf, ed)
    st = strengths(t, cl, [])                                     # tail starts count too
    cands = []
    for m in sorted(st, reverse=True):
        if m < n * .5 or n - m < 8: continue
        sc, dt, _ = st[m]
        if dt >= 0: continue                                      # the level has to go down
        before = deficit[max(s, m - 8):m].mean()
        after = [deficit[i:i + 4].mean() for i in range(m, max(m + 1, e - 3))]
        if min(after) < before + 1.5 or np.mean(after) < before + 3: continue   # lower, and never back up
        cands.append(m)
    for m in cands:                                               # from the end: the first strong one
        if st[m][0] >= 6: return m, None, 'strong drop in level, never full again', cl, st, deficit
    if cands:
        m = max(cands, key=lambda x: st[x][0]); return m, None, 'weaker drop in level, never full again', cl, st, deficit
    return None, None, 'none: the track stays full to the end', cl, st, deficit
def draw2(t, name, W=1100, H=80):
    wf = t['wf']; lo, mi, hi = (np.array(wf[k], float) for k in ('lo','mi','hi')); N = len(lo)
    cols = np.linspace(0, N, W + 1).astype(int); NB = len(t['bars'])
    img = Image.new('RGB', (W, H + 52), (20, 20, 20)); d = ImageDraw.Draw(img); y0 = 16
    bx = lambda m: (t['bars'][m] if m < NB else t['dur']) / t['dur'] * W
    for x in range(W):
        a, b = cols[x], max(cols[x] + 1, cols[x+1]); l, m, h = lo[a:b].mean(), mi[a:b].mean(), hi[a:b].mean()
        amp = min(1, (l + m + h) / 400) * H / 2
        d.line([(x, y0 + H/2 - amp), (x, y0 + H/2 + amp)], fill=(int(60 + l * .7), int(40 + m * .6), int(40 + h * .7)))
    o, raw, why, cl, st, df = outro(t)
    for m in cl:
        if m: d.line([(bx(m), y0 + H + 2), (bx(m), y0 + H + 8)], fill=(255, 220, 0), width=2)
    if o is not None:
        x = bx(o); d.line([(x, y0), (x, y0 + H)], fill=(255, 50, 50), width=4)
        ts = t['bars'][o]
        d.text((min(x + 4, W - 300), y0 + H + 12), 'OUTRO: bar %d, %d:%02d' % (o + 1, ts // 60, ts % 60), fill=(255, 90, 90))
    d.text((2, 2), name, fill=(220, 220, 220))
    return img, o, why
if __name__ == '__main__':
    out = sys.argv[1]; names = [l.strip() for l in open(sys.argv[2]) if l.strip()]
    for i, nm in enumerate(names, 1):
        img, o, why = draw2(T[nm], nm); img.save(f'{out}/{i:02d}-' + nm.replace(' ', '-') + '.png')
        ts = T[nm]['bars'][o] if o is not None else 0
        print(i, nm[:40], o, '%d:%02d' % (ts // 60, ts % 60), why, 'len', len(T[nm]['bars']))
