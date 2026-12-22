exec(open('/home/user/stemtest/grid8.py').read().split("if __name__")[0])
from PIL import Image, ImageDraw, ImageFont
F = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)
mmss = lambda x: f'{int(x // 60)}:{int(x % 60):02d}'
uid = 'ed2e3eff'; t, bc, be, bf = load(uid); z = np.load(f'/home/user/stemtest/out2/{uid}.npz')
bars = np.append(np.array(t['bars']), t['dur']); ev, w0, T, strong, body = evidence(bc, be, bf)
w = np.zeros(len(ev)); w[strong] = ev[strong]
def run(lam):
    bl, _ = grid8(w, T, body, lam, odd=1e9)
    return bl, [(k, b, L) + extra_window(w, bl, k, .25 * T) for k, (b, L) in enumerate(bl) if L != 4]
bl, ex = run(1.0); bl2, ex2 = run(0.25)
starts = {b for b, L in bl}
W, H, rows = 1400, 120, [(0, 2 * 60 + 50), (2 * 60 + 50, t['dur'])]
img = Image.new('RGB', (W, 70 + len(rows) * (H + 70) + 10), (18, 18, 20)); d = ImageDraw.Draw(img)
d.text((10, 8), 'Mutsumi as 16-beat blocks plus extra 8s', fill=(235, 235, 235), font=F(16))
d.text((10, 32), 'blue = start of a 16-beat block   pink band = section that holds one extra 8 (where inside it is unknown)   '
       'orange band = 2 more extra 8s if extras are made cheap', fill=(170, 170, 170), font=F(11))
d.text((10, 48), 'green/red ticks = clear changes on / off a block start (taller = stronger)', fill=(170, 170, 170), font=F(11))
ft = z['ft']; ref = np.percentile(z['cheap'][4], 98)
for r, (T0, T1) in enumerate(rows):
    y0 = 80 + r * (H + 70); X = lambda tt: 10 + (tt - T0) / (T1 - T0) * (W - 20)
    for (k, b, L, a, zz), col in [(e, (95, 25, 85)) for e in ex] + [(e, (90, 55, 10)) for e in ex2 if (e[3], e[4]) not in [(x[3], x[4]) for x in ex]]:
        xa, xb = max(10, X(bars[a])), min(W - 10, X(bars[zz]))
        if xb > xa:
            d.rectangle([xa, y0, xb, y0 + H], fill=col)
            lab = f'one extra 8 somewhere in {mmss(bars[a])}-{mmss(bars[zz])}'
            d.text((xa + 3, y0 + H + 18 + (14 if col[0] == 90 and bars[a] < 260 else 0)), lab, fill=(255, 120, 230) if col[0] == 95 else (255, 170, 60), font=F(11))
    m = (ft >= T0) & (ft < T1); cols = np.linspace(0, m.sum(), W - 19).astype(int); full = z['cheap'][4][m]
    for x in range(W - 20):
        a_, b_ = cols[x], max(cols[x] + 1, cols[x + 1]); amp = min(1, np.sqrt(full[a_:b_].mean() / ref)) * H / 2
        d.line([(10 + x, y0 + H / 2 - amp), (10 + x, y0 + H / 2 + amp)], fill=(150, 150, 160))
    for b, L in bl:
        if L == 4 and T0 <= bars[b] < T1:
            d.line([(X(bars[b]), y0), (X(bars[b]), y0 + H)], fill=(70, 140, 255), width=2)
            d.text((X(bars[b]) + 2, y0 + H + 2), mmss(bars[b]), fill=(150, 170, 220), font=F(9))
    emax = max(ev[strong])
    for i in strong:
        if T0 <= bars[i] < T1:
            h = ev[i] / emax * H * .5
            d.line([(X(bars[i]), y0 + H), (X(bars[i]), y0 + H - h)], fill=(80, 230, 110) if i in starts else (255, 80, 80), width=4)
out = '/mnt/project-files/phrase-detection/stem-vs-filters/grid/mutsumi-gaps/extra-8s.png'
img.save(out); print(out, [(mmss(bars[e[3]]), mmss(bars[e[4]])) for e in ex], [(mmss(bars[e[3]]), mmss(bars[e[4]])) for e in ex2])
