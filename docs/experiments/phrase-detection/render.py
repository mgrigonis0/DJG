import sys; sys.path.insert(0,'/tmp/ph/src')
from evalph import *; from seg2 import segment2
from PIL import Image, ImageDraw
def draw(t, rows, W=900, H=60):
    wf = t['wf']; lo, mi, hi = (np.array(wf[k], float) for k in ('lo','mi','hi'))
    N = len(lo); cols = np.linspace(0, N, W + 1).astype(int)
    img = Image.new('RGB', (W, (H + 14) * len(rows)), (20, 20, 20)); d = ImageDraw.Draw(img)
    vc, J = visible_changes(t)
    for r, (name, marks) in enumerate(rows):
        y0 = r * (H + 14) + 12
        for x in range(W):
            a, b = cols[x], max(cols[x] + 1, cols[x+1])
            l, m, h = lo[a:b].mean(), mi[a:b].mean(), hi[a:b].mean()
            amp = min(1, (l + m + h) / 400) * H / 2
            col = (int(60 + l * .7), int(40 + m * .6), int(40 + h * .7))
            d.line([(x, y0 + H/2 - amp), (x, y0 + H/2 + amp)], fill=col)
        d.text((2, y0 - 12), name, fill=(200, 200, 200))
        for v in vc:
            x = t['bars'][v] / t['dur'] * W; d.line([(x, y0 + H - 6), (x, y0 + H)], fill=(0, 255, 255) if J[v] >= 5 else (0, 120, 120), width=2)
        for m in marks:
            if m == 0: continue
            x = t['bars'][m] / t['dur'] * W; d.line([(x, y0), (x, y0 + H - 8)], fill=(255, 255, 0), width=2)
    return img
if __name__ == '__main__':
    T = load(); names = sys.argv[1:] or list(T)[:6]
    f = lambda t: segment2(np.array(t['barC']), np.array(t['barE']), np.array(t['barF']), lam=1.2, p1=.3, wj=.4, snap=1, margin=.2)[0]
    ims = [draw(T[nm], [(nm[:60] + '  OLD', old(T[nm])), ('NEW', f(T[nm]))]) for nm in names]
    W = max(i.width for i in ims); out = Image.new('RGB', (W, sum(i.height + 6 for i in ims)))
    y = 0
    for i in ims: out.paste(i, (0, y)); y += i.height + 6
    out.save('/tmp/ph/render.png')
