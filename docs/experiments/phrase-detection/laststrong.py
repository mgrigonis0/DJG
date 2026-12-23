import sys; sys.path.insert(0,'/tmp/ph/src')
from drops import *
from evalph import load
from PIL import Image, ImageDraw
T = load()
def strengths(t, cl, ed):
    bf = np.array(t['barF']); B = bf[:, -4:] * 4.343; n = len(B)
    Tt = 10 * np.log10(np.exp(bf[:, -4:]).sum(1) + 1e-12)
    out = {}
    for m in cl:
        if m <= 0 or m in ed or m >= n - 2: continue
        k = min(4, m, n - m)
        db = B[m:m + k].mean(0) - B[m - k:m].mean(0)
        dt = Tt[m:m + k].mean() - Tt[m - k:m].mean()
        a = np.sort(np.minimum(np.abs(db), 15))[::-1]; i = int(np.argmax(np.abs(db)))
        out[m] = (float(a[:2].mean()), float(dt), i)
    return out
def pick(st, frac=.7, up=False):
    if up: st = {m: v for m, v in st.items() if v[1] > 0}
    if not st: return None
    thr = max(8., np.percentile([v[0] for v in st.values()], 75))
    for m in sorted(st, reverse=True):
        if st[m][0] >= thr: return m
def draw(t, name, W=1100, H=80):
    wf = t['wf']; lo, mi, hi = (np.array(wf[k], float) for k in ('lo','mi','hi')); N = len(lo)
    cols = np.linspace(0, N, W + 1).astype(int); NB = len(t['bars'])
    img = Image.new('RGB', (W, H + 64), (20, 20, 20)); d = ImageDraw.Draw(img); y0 = 16
    bx = lambda m: (t['bars'][m] if m < NB else t['dur']) / t['dur'] * W
    for x in range(W):
        a, b = cols[x], max(cols[x] + 1, cols[x+1]); l, m, h = lo[a:b].mean(), mi[a:b].mean(), hi[a:b].mean()
        amp = min(1, (l + m + h) / 400) * H / 2
        d.line([(x, y0 + H/2 - amp), (x, y0 + H/2 + amp)], fill=(int(60 + l * .7), int(40 + m * .6), int(40 + h * .7)))
    ed = []; cl, so = phrase_starts(np.array(t['barC']), np.array(t['barE']), np.array(t['barF']), ed)
    st = strengths(t, cl, ed); p = pick(st); pu = pick(strengths(t, cl, ed))
    allst = st; pu = None
    if p is not None and st[p][1] <= 0:
        thr = max(8., np.percentile([v[0] for v in st.values()], 75))
        ups = [m for m in sorted(st, reverse=True) if st[m][1] > 0 and st[m][0] >= thr]
        pu = ups[0] if ups else None
    for m in cl:
        if m: d.line([(bx(m), y0 + H + 2), (bx(m), y0 + H + 8)], fill=(255, 220, 0), width=2)
        if m in st: d.text((bx(m) - 6, y0 + H + 10), '%d' % round(st[m][0]), fill=(200, 200, 120))
    if p is not None:
        x = bx(p); d.line([(x, y0), (x, y0 + H)], fill=(255, 50, 50), width=4)
        tsec = t['bars'][p]; up = 'up' if st[p][1] > 0 else 'down'
        d.text((x + 4, y0 + H + 24), 'LAST STRONG: bar %d, %d:%02d, %s' % (p + 1, tsec // 60, tsec % 60, up), fill=(255, 90, 90))
    if pu is not None:
        x = bx(pu); d.line([(x, y0), (x, y0 + H)], fill=(255, 160, 40), width=3)
        tsec = t['bars'][pu]
        d.text((x + 4, y0 + H + 36), 'last strong rise: bar %d, %d:%02d' % (pu + 1, tsec // 60, tsec % 60), fill=(255, 170, 60))
    d.text((2, 2), name, fill=(220, 220, 220))
    return img, (p, pu), st
if __name__ == '__main__':
    out = sys.argv[1]; names = [l.strip() for l in open(sys.argv[2]) if l.strip()]
    for i, nm in enumerate(names, 1):
        img, p, st = draw(T[nm], nm); img.save(f'{out}/{i:02d}-' + nm.replace(' ', '-') + '.png')
        f = lambda b: '-' if b is None else 'bar %d %d:%02d %s' % (b + 1, T[nm]['bars'][b] // 60, T[nm]['bars'][b] % 60, 'up' if st[b][1] > 0 else 'down')
        print(i, nm[:40], '|', f(p[0]), '|', f(p[1]))
