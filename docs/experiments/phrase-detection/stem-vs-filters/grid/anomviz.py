"""Pictures of the grid anomalies: per track a whole-track strip and a close-up around each anomaly."""
import numpy as np, json, os
from PIL import Image, ImageDraw, ImageFont
exec(open('/home/user/stemtest/exp.py').read())

def piecewise2(ev, body, switch=1.5, edge=4, need=2):
    e2 = ev.copy(); s, e = body; e2[:s + edge] = 0; e2[max(0, e - edge):] = 0
    ph, a = piecewise(e2, switch); pk = peaks(e2); strong = set(sorted(pk, key=lambda i: -e2[i])[:max(10, len(pk) // 2)])
    runs = [0] + a + [len(ev)]; out = ph.copy()
    for k in range(len(runs) - 1):
        r0, r1 = runs[k], runs[k + 1]; o = ph[r0]
        if k > 0 and sum(1 for i in strong if r0 - 2 <= i < r1 and i % 4 == o) < 2: out[r0:r1] = out[r0 - 1]
    return out, [b for b in range(1, len(ev)) if out[b] != out[b - 1]]

F = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)
mmss = lambda x: f'{int(x // 60)}:{int(x % 60):02d}'
BG, WAVE_LO, WAVE_MI, WAVE_HI = (18, 18, 20), (200, 60, 60), (230, 170, 60), (90, 160, 255)
GRID, GHOST, ANOM, ON, OFF = (70, 140, 255), (200, 200, 210), (255, 0, 220), (80, 230, 110), (255, 80, 80)

def strip(d, x0, y0, W, H, t, z, ev, ph, an, b0, b1, label_bars):
    bars = np.append(np.array(t['bars']), t['dur']); n = len(ev)
    T0, T1 = bars[b0], bars[min(b1, n)]
    X = lambda tt: x0 + (tt - T0) / (T1 - T0) * W
    ft = z['ft']; m = (ft >= T0) & (ft < T1); cols = np.linspace(0, m.sum(), W + 1).astype(int)
    lo = z['cheap'][1][m] + z['cheap'][5][m]; mi = z['cheap'][2][m]; full = z['cheap'][4][m]
    ref = np.percentile(z['cheap'][4], 98)
    for x in range(W):
        a, b = cols[x], max(cols[x] + 1, cols[x + 1])
        amp = min(1, np.sqrt(full[a:b].mean() / ref)) * H / 2
        r = lo[a:b].mean() / (full[a:b].mean() + 1e-9); g = mi[a:b].mean() / (full[a:b].mean() + 1e-9)
        col = tuple(int(c) for c in np.clip(np.array(WAVE_HI) * (1 - r - g) + np.array(WAVE_LO) * r * 1.4 + np.array(WAVE_MI) * g, 0, 255))
        d.line([(x0 + x, y0 + H / 2 - amp), (x0 + x, y0 + H / 2 + amp)], fill=col)
    # ghost: where the grid would have continued without the anomaly
    for a in an:
        if not (b0 <= a < b1): continue
        nxt = min([q for q in an if q > a] + [n])
        for b in range(a, min(nxt, b1)):
            if (b - ph[a - 1]) % 4 == 0 and (b - ph[a]) % 4:
                for yy in range(int(y0), int(y0 + H), 8): d.line([(X(bars[b]), yy), (X(bars[b]), yy + 4)], fill=GHOST, width=1)
    for b in range(b0, min(b1, n)):
        if (b - ph[b]) % 4 == 0:
            d.line([(X(bars[b]), y0), (X(bars[b]), y0 + H)], fill=GRID, width=2)
            if label_bars: d.text((X(bars[b]) + 2, y0 + H + 1), str(b + 1), fill=(150, 170, 220), font=F(10))
    pk = peaks(ev); emax = max(ev[pk].max(), 1e-9)
    for b in pk:
        if not (b0 <= b < b1): continue
        h = ev[b] / emax * (H * .55); on = (b - ph[b]) % 4 == 0
        d.line([(X(bars[b]), y0 + H), (X(bars[b]), y0 + H - h)], fill=ON if on else OFF, width=4)
    for a in an:
        last = max(b for b in range(a) if (b - ph[a - 1]) % 4 == 0); first = min(b for b in range(a, n + 4) if (b - ph[a]) % 4 == 0)
        span = (first - last) % 4 or 4
        if b0 <= first <= b1:
            xa, xb = X(bars[last + 4] if last + 4 < len(bars) else T1), X(bars[min(first, n)])
            xa, xb = min(xa, xb), max(xa, xb)
            ov = Image.new('RGBA', d.im.size, (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
            x_from = X(bars[last + span]) if False else None
            d.rectangle([X(bars[first]) - 3, y0 - 6, X(bars[first]) + 3, y0 - 1], fill=ANOM)
            d.line([(X(bars[first]), y0 - 6), (X(bars[first]), y0 + H + 6)], fill=ANOM, width=3)
            d.text((X(bars[first]) + 5, y0 + 1), f'ANOMALY at {mmss(bars[first])}: grid restarts on bar {first + 1}', fill=ANOM, font=F(12))
    return X

def track_sheet(uid, W=1400):
    t = json.load(open(f'/home/user/stemtest/raw/{uid}.json')); z = np.load(f'/home/user/stemtest/out2/{uid}.npz')
    ev, body = current_evidence(t); ph, an = piecewise2(ev, body); n = len(ev)
    H1, H2 = 70, 120; rows = 1 + len(an)
    img = Image.new('RGB', (W, 40 + (H1 + 40) + rows * 0 + len(an) * (H2 + 52)), BG); d = ImageDraw.Draw(img)
    d.text((10, 8), t['name'], fill=(235, 235, 235), font=F(16))
    d.text((W - 640, 10), 'blue = 16-beat grid   grey = old grid if it had carried on   green/red bars = strong changes on/off the grid',
           fill=(170, 170, 170), font=F(11))
    strip(d, 10, 40, W - 20, H1, t, z, ev, ph, an, 0, n, False)
    d.text((10, 40 + H1 + 4), 'whole track', fill=(150, 150, 150), font=F(11))
    y = 40 + H1 + 40
    for a in an:
        b0, b1 = max(0, a - 24), min(n, a + 24)
        d.text((10, y - 16), f'close-up: bars {b0 + 1}-{b1}', fill=(200, 200, 200), font=F(12))
        strip(d, 10, y, W - 20, H2, t, z, ev, ph, an, b0, b1, True)
        y += H2 + 52
    return img, an

if __name__ == '__main__':
    out = '/mnt/project-files/phrase-detection/stem-vs-filters/grid/anomalies'; os.makedirs(out, exist_ok=True)
    for uid, nm in [('77205119', 'masarima'), ('ed2e3eff', 'mutsumi'), ('f892e413', 'miss-kittin'), ('6cf39823', 'jam-el-mar')]:
        img, an = track_sheet(uid); img.save(f'{out}/{nm}.png'); print(nm, an)
