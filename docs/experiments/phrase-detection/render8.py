import sys; sys.path.insert(0,'/tmp/ph/src')
from cmp16 import pp16, T, arr, np
import djg_backend.analysis.postprocess as P

from evalph import visible_changes
from PIL import Image, ImageDraw
def draw(t, rows, W=1100, H=70):
    wf = t['wf']; lo, mi, hi = (np.array(wf[k], float) for k in ('lo','mi','hi'))
    N = len(lo); cols = np.linspace(0, N, W + 1).astype(int); RH = H + 30; NB = len(t['bars'])
    img = Image.new('RGB', (W, RH * len(rows)), (20, 20, 20)); d = ImageDraw.Draw(img)
    vc, J = visible_changes(t); bx = lambda m: (t['bars'][m] if m < NB else t['dur']) / t['dur'] * W
    for r, (name, (cl, so, ed)) in enumerate(rows):
        y0 = r * RH + 14
        for x in range(W):
            a, b = cols[x], max(cols[x] + 1, cols[x+1])
            l, m, h = lo[a:b].mean(), mi[a:b].mean(), hi[a:b].mean()
            amp = min(1, (l + m + h) / 400) * H / 2
            d.line([(x, y0 + H/2 - amp), (x, y0 + H/2 + amp)], fill=(int(60 + l * .7), int(40 + m * .6), int(40 + h * .7)))
        d.text((2, y0 - 13), name, fill=(220, 220, 220))
        for v in vc:
            if J[v] >= 5: d.line([(bx(v), y0 + H - 6), (bx(v), y0 + H)], fill=(0, 255, 255), width=2)
        for m in so:
            x = bx(m)
            for yy in range(int(y0), int(y0 + H - 8), 6): d.line([(x, yy), (x, yy + 3)], fill=(180, 150, 90), width=1)
        cl = sorted(set(cl))
        for m in cl:
            if m: d.line([(bx(m), y0), (bx(m), y0 + H - 8)], fill=(255, 220, 0), width=2)
        for a, b in zip(cl, cl[1:] + [NB]):
            L = b - a
            if a in ed:
                d.rectangle([bx(a) + 1, y0 + H + 3, bx(b) - 1, y0 + H + 12], fill=(60, 60, 60)); continue
            c = (120, 230, 120) if L in (8, 16, 32, 64) else (240, 170, 60) if L in (2, 4) else (240, 80, 80)
            d.text(((bx(a) + bx(b)) / 2 - 6, y0 + H + 1), str(L), fill=c)
    return img
def old(t): cl, so = pp16.phrase_starts(*arr(t)); return cl, so, []
def new(t): ed = []; cl, so = P.phrase_starts(*arr(t), edges_out=ed); return cl, so, ed
picks = sys.argv[2:]
for i, p in enumerate(picks, 1):
    nm = [k for k in T if p in k][0]; t = T[nm]
    img = draw(t, [(nm[:70] + '   BEFORE (your build)', old(t)), ('AFTER (no 24s; grid from the middle; grey = lead-in / tail, no count)', new(t))])
    fn = f"{sys.argv[1]}/{i}-" + nm.split(' [')[0].replace(' ', '-') + '.png'; img.save(fn); print(fn)
