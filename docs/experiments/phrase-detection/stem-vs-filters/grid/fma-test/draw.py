import pickle, numpy as np, subprocess, sys
from PIL import Image, ImageDraw, ImageFont
F = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)
mm = lambda x: f'{int(x//60)}:{int(x%60):02d}'
D = pickle.load(open('/tmp/fma.pkl','rb')); OUT = '/mnt/project-files/phrase-detection/stem-vs-filters/grid/fma-test/'
SRC = '/mnt/project-files/energy/test_tracks_fma/'
def audio(name, sr=11025):
    raw = subprocess.run(['ffmpeg','-v','quiet','-i',SRC+name+'.mp3','-f','f32le','-ac','1','-ar',str(sr),'-'],capture_output=True,check=True).stdout
    return np.frombuffer(raw, np.float32), sr
def strip(d, y, sr, x0, y0, W, H, T0, T1, labels=True):
    dr = ImageDraw.Draw(IMG); b = np.array(d['bars'] + [d['dur']]); X = lambda t: x0 + (t - T0) / (T1 - T0) * W
    ph = d['phase']; n = len(d['bars'])
    for a in d['an']:
        col = (95, 25, 85) if a['kind'] == 'insert' else (40, 60, 90) if a['kind'] == 'cancelled' else (90, 60, 10)
        xa, xb = max(x0, X(b[a['a']])), min(x0 + W, X(b[a['b']]))
        if xb > xa: dr.rectangle([xa, y0, xb, y0 + H], fill=col)
    for i in d['oddbars']:
        xa, xb = max(x0, X(b[i])), min(x0 + W, X(b[i + 1]))
        if xb > xa: dr.rectangle([xa, y0 + H - 14, xb, y0 + H], fill=(230, 200, 40))
    seg = y[int(T0 * sr):int(T1 * sr)]; cols = np.linspace(0, len(seg), W + 1).astype(int); ref = np.percentile(np.abs(y), 99.5)
    for x in range(W):
        p = seg[cols[x]:max(cols[x] + 1, cols[x + 1])]; amp = min(1, np.abs(p).max() / ref) * H / 2 * .9 if len(p) else 0
        dr.line([(x0 + x, y0 + H / 2 - amp), (x0 + x, y0 + H / 2 + amp)], fill=(140, 140, 150))
    for i in range(n):
        if not (T0 <= b[i] < T1): continue
        on16 = (i - ph[i]) % 4 == 0
        dr.line([(X(b[i]), y0), (X(b[i]), y0 + H)], fill=(70, 140, 255) if on16 else (60, 60, 66), width=2 if on16 else 1)
        if on16 and labels: dr.text((X(b[i]) + 2, y0 + H + 2), mm(b[i]), fill=(150, 170, 220), font=F(9))
    emax = max(d['ev'][d['strong']])
    for i in d['strong']:
        if T0 <= b[i] < T1:
            on = (i - ph[i]) % 4 == 0; on8 = (i - ph[i]) % 2 == 0
            h = d['ev'][i] / emax * H * .5
            dr.line([(X(b[i]), y0 + H), (X(b[i]), y0 + H - h)], fill=(80, 230, 110) if on else (255, 170, 40) if on8 else (255, 70, 70), width=4)
def sheet(k, wins, title, note, fn, W=1400, H=110):
    global IMG
    d = D[k]; y, sr = audio(d['name'])
    IMG = Image.new('RGB', (W, 92 + len(wins) * (H + 50)), (18, 18, 20)); dr = ImageDraw.Draw(IMG)
    dr.text((10, 8), f"{d['name']}  ({d['bpm']:.0f} BPM)  {title}", fill=(235, 235, 235), font=F(15))
    dr.text((10, 32), note, fill=(230, 230, 160), font=F(12))
    dr.text((10, 54), 'blue = 16-beat grid line   grey = other bar lines   pink box = restart (extra bars)   blue-grey box = stretch that cancels out   '
            'yellow strip = bar of odd length   ticks: green on the grid, orange on the 8-beat count only, red off both', fill=(170, 170, 170), font=F(11))
    for r, (T0, T1) in enumerate(wins): strip(d, y, sr, 10, 80 + r * (H + 50), W - 20, H, T0, T1)
    IMG.save(OUT + fn); print(fn)
if __name__ == '__main__':
    sheet('00', [(0, D['00']['dur'] / 2), (D['00']['dur'] / 2, D['00']['dur'])], '', '', '_test.png')
