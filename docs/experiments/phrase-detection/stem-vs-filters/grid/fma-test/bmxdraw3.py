exec(open('/home/user/fmatest/draw.py').read().split("if __name__")[0])
import copy
d = D['28']; y, sr = audio(d['name']); W, H = 1400, 120; b = np.array(d['bars'] + [d['dur']])
alt = copy.deepcopy(d); ph = np.zeros(len(d['bars']), int); ph[5:26] = 1; ph[26:39] = 2; ph[39:64] = 3; ph[64:] = 0; alt['phase'] = ph
alt['an'] = [dict(kind='insert', a=4, b=5), dict(kind='insert', a=25, b=26), dict(kind='insert', a=38, b=39), dict(kind='insert', a=63, b=64)]
IMG = Image.new('RGB', (W, 100 + 2 * (H + 80)), (18, 18, 20)); dr = ImageDraw.Draw(IMG)
dr.text((10, 8), 'Pierlo - BMX Hero: four sets of 4 extra beats add up to 16, so the straight count from 0:00 is right again from 2:19', fill=(235, 235, 235), font=F(15))
dr.text((10, 30), 'blue = 16-beat lines following the music   dashed white = straight 16s counted from 0:00 (bar numbers from 1)   pink box = 4 extra beats (silence + pickup)   '
        'ticks: green = strong change on the blue lines', fill=(170, 170, 170), font=F(11))
dr.text((10, 48), 'running total of extra beats: 4 after 0:11, 8 after 0:57, 12 after 1:25, 16 after 2:20 = back on the straight count', fill=(230, 230, 160), font=F(12))
for r, (T0, T1) in enumerate([(0, 105), (100, 205)]):
    y0 = 80 + r * (H + 80); strip(alt, y, sr, 10, y0, W - 20, H, T0, T1, labels=False)
    X = lambda t: 10 + (t - T0) / (T1 - T0) * (W - 20)
    for i in range(0, len(d['bars']), 4):
        if T0 <= b[i] < T1:
            for yy in range(int(y0), int(y0 + H), 8): dr.line([(X(b[i]), yy), (X(b[i]), yy + 4)], fill=(235, 235, 235), width=1)
            dr.text((X(b[i]) + 2, y0 + H + 2), f'bar {i+1}', fill=(220, 220, 220), font=F(9))
    for i in range(len(d['bars'])):
        if T0 <= b[i] < T1 and (i - ph[i]) % 4 == 0: dr.text((X(b[i]) + 2, y0 + H + 14), f'{int(b[i]//60)}:{int(b[i]%60):02d}', fill=(150, 170, 220), font=F(9))
IMG.save(OUT + 'bmx-hero-whole-track.png'); print('ok')
