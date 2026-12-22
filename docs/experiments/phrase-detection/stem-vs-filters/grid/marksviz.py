"""Phrase marks before (grid branch as it was) and after (marks follow grid16) on a close-up of each anomaly."""
import sys, json, os, importlib.util, numpy as np
from PIL import Image, ImageDraw, ImageFont
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
NEW = load('/home/user/djg/app/backend/djg_backend/analysis/postprocess.py', 'pp_new_v')
OLD = load('/home/user/grid/app/backend/djg_backend/analysis/postprocess.py', 'pp_old_v')
F = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)
mm = lambda x: f'{int(x // 60)}:{int(x % 60):02d}'
BG = (18, 18, 20)

def wave(d, z, T0, T1, x0, y0, W, H):
    ft = z['ft']; m = (ft >= T0) & (ft < T1); cols = np.linspace(0, m.sum(), W + 1).astype(int)
    full = z['cheap'][4][m]; lo = z['cheap'][1][m] + z['cheap'][5][m]; ref = np.percentile(z['cheap'][4], 98)
    for x in range(W):
        a, b = cols[x], max(cols[x] + 1, cols[x + 1]); f = full[a:b].mean() + 1e-12
        amp = min(1, np.sqrt(f / ref)) * H / 2; r = min(1, lo[a:b].mean() / f * 1.4)
        d.line([(x0 + x, y0 + H / 2 - amp), (x0 + x, y0 + H / 2 + amp)], fill=(int(90 + 140 * r), int(150 - 80 * r), int(255 - 175 * r)))

def sheet(uid, W=1400, pad=20, after=32):
    t = json.load(open(f'/home/user/stemtest/raw/{uid}.json')); z = np.load(f'/home/user/stemtest/out2/{uid}.npz')
    bc, be, bf = (np.array(t[k]) for k in ('barC', 'barE', 'barF')); bars = np.append(np.array(t['bars']), t['dur']); n = len(bc)
    g = NEW.grid16(bc, be, bf); old, _ = OLD.phrase_starts(bc, be, bf, []); new, _ = NEW.phrase_starts(bc, be, bf, [], grid=g)
    ans = g['anomalies']; H = 110
    img = Image.new('RGB', (W, 60 + len(ans) * (H + 110)), BG); d = ImageDraw.Draw(img)
    d.text((10, 8), t['name'], fill=(235, 235, 235), font=F(16))
    d.text((10, 30), 'blue = 16-beat grid   pink box = extra bars / stretch off the main grid   grey triangles (top) = phrase marks before   '
           'white triangles (bottom) = phrase marks now', fill=(170, 170, 170), font=F(11))
    y = 80
    for a in ans:
        b0, b1 = max(0, a['a'] - pad), min(n, a['b'] + after)
        T0, T1 = bars[b0], bars[b1]; X = lambda tt: 10 + (tt - T0) / (T1 - T0) * (W - 20)
        d.text((10, y - 4), f"{a['kind']} {mm(bars[a['a']])}-{mm(bars[a['b']])}   (close-up {mm(T0)}-{mm(T1)})", fill=(220, 120, 220), font=F(12))
        y0 = y + 26
        wave(d, z, T0, T1, 10, y0, W - 20, H)
        for c in range(b0, b1):
            if (c - g['phase'][c]) % 4 == 0:
                d.line([(X(bars[c]), y0), (X(bars[c]), y0 + H)], fill=(70, 140, 255), width=2)
                d.text((X(bars[c]) + 2, y0 + H + 18), mm(bars[c]), fill=(150, 170, 220), font=F(10))
        for p, q in g['inserts']:
            if b0 <= p < b1: d.rectangle([X(bars[p]), y0, X(bars[q]), y0 + H], outline=(255, 0, 220), width=2)
        if a['kind'] == 'offset': d.rectangle([X(bars[a['a']]), y0, X(bars[min(a['b'], b1)]), y0 + H], outline=(255, 0, 220), width=1)
        for c in old:
            if b0 <= c < b1: d.polygon([(X(bars[c]) - 6, y0 - 12), (X(bars[c]) + 6, y0 - 12), (X(bars[c]), y0 - 2)], fill=(130, 130, 130))
        for c in new:
            if b0 <= c < b1: d.polygon([(X(bars[c]) - 6, y0 + H + 14), (X(bars[c]) + 6, y0 + H + 14), (X(bars[c]), y0 + H + 4)], fill=(245, 245, 245))
        y += H + 110
    return img

if __name__ == '__main__' or True:
    out = '/mnt/project-files/phrase-detection/stem-vs-filters/grid/branch-marks'; os.makedirs(out, exist_ok=True)
    for uid, nm in [('6cf39823', 'jam-el-mar'), ('f892e413', 'miss-kittin'), ('ed2e3eff', 'mutsumi')]:
        sheet(uid).save(f'{out}/{nm}.png')
