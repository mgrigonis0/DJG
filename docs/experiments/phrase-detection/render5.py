import sys; sys.path.insert(0,'/tmp/ph/src')
from evalph import *
from seg7 import ps7
from eval3 import arr
from render import draw as _d
from PIL import Image, ImageDraw
OK = (2, 4, 8, 16, 24, 32, 64)
def draw(t, rows, W=1100, H=70):
    wf = t['wf']; lo, mi, hi = (np.array(wf[k], float) for k in ('lo','mi','hi'))
    N = len(lo); cols = np.linspace(0, N, W + 1).astype(int); RH = H + 30
    img = Image.new('RGB', (W, RH * len(rows)), (20, 20, 20)); d = ImageDraw.Draw(img)
    vc, J = visible_changes(t); bx = lambda m: t['bars'][m] / t['dur'] * W
    for r, (name, (cl, so)) in enumerate(rows):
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
        for a, b in zip(cl, cl[1:] + [len(t['bars'])]):
            L = b - a; last = b == len(t['bars'])
            c = (120, 230, 120) if L in (8, 16, 32, 64) else (240, 170, 60) if L in OK else (240, 80, 80)
            if a == 0 or last: c = (150, 150, 150)
            d.text(((bx(a) + bx(min(b, len(t['bars']) - 1))) / 2 - 6, y0 + H + 1), str(L), fill=c)
    return img
T = load()
picks = ['Hella', 'Neptun', 'High School Snaps', 'Day Bird', 'At The Count']
out_dir = sys.argv[1]
for i, p in enumerate(picks, 1):
    nm = [k for k in T if p in k][0]; t = T[nm]; a = arr(t)
    img = draw(t, [(nm[:70] + '   BEFORE (current PR)', ps7(*a)), ('AFTER (round 5)', ps7(*a, lam=1.0))])
    fn = f"{out_dir}/{i}-" + nm.split(' [')[0].replace(' ', '-') + '.png'; img.save(fn); print(fn)
