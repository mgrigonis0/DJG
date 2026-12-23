import sys; sys.path.insert(0,'/tmp/ph/src')
from drops import *
from evalph import load
from PIL import Image, ImageDraw
T = load()
def draw(t, name, W=1100, H=80):
    wf = t['wf']; lo, mi, hi = (np.array(wf[k], float) for k in ('lo','mi','hi')); N = len(lo)
    cols = np.linspace(0, N, W + 1).astype(int); NB = len(t['bars'])
    img = Image.new('RGB', (W, H + 50), (20, 20, 20)); d = ImageDraw.Draw(img); y0 = 16
    bx = lambda m: (t['bars'][m] if m < NB else t['dur']) / t['dur'] * W
    for x in range(W):
        a, b = cols[x], max(cols[x] + 1, cols[x+1]); l, m, h = lo[a:b].mean(), mi[a:b].mean(), hi[a:b].mean()
        amp = min(1, (l + m + h) / 400) * H / 2
        d.line([(x, y0 + H/2 - amp), (x, y0 + H/2 + amp)], fill=(int(60 + l * .7), int(40 + m * .6), int(40 + h * .7)))
    d.text((2, 2), name, fill=(220, 220, 220))
    ed = []; cl, so = phrase_starts(np.array(t['barC']), np.array(t['barE']), np.array(t['barF']), ed)
    for m in cl:
        if m: d.line([(bx(m), y0 + H + 2), (bx(m), y0 + H + 8)], fill=(255, 220, 0), width=2)
    res = find(t)
    for r in res:
        x = bx(r['drop']); d.line([(x, y0), (x, y0 + H)], fill=(255, 60, 60), width=3); d.text((x + 3, y0 + H + 10), 'DROP', fill=(255, 90, 90))
        if r['brk'] is not None:
            x = bx(r['brk']); d.line([(x, y0), (x, y0 + H)], fill=(80, 150, 255), width=2); d.text((x + 3, y0 + H + 22), 'break', fill=(110, 170, 255))
        if r['build'] is not None:
            x = bx(r['build']); d.line([(x, y0), (x, y0 + H)], fill=(80, 230, 120), width=2); d.text((x + 3, y0 + H + 10), 'build', fill=(110, 240, 140))
    return img, res, cl
if __name__ == '__main__':
    out = sys.argv[1]; names = [l.strip() for l in open(sys.argv[2]) if l.strip()]
    for i, nm in enumerate(names, 1):
        img, res, cl = draw(T[nm], nm); img.save(f'{out}/{i:02d}-' + nm.split(' [')[0].replace(' ', '-').replace('/', '') + '.png')
        print(i, nm[:40], [(r['brk'], r['build'], r['drop']) for r in res], 'on phrase mark:', [r['drop'] in cl for r in res])
