exec(open('/home/user/fmatest/draw.py').read().split("if __name__")[0])
import copy
d = D['28']; y, sr = audio(d['name']); W, H = 1400, 120
alt = copy.deepcopy(d); ph = np.array(alt['phase']).copy(); ph[:5] = 0; alt['phase'] = ph; alt['an'] = [dict(kind='insert', a=4, b=5, phase=1)] + list(d['an'])
IMG = Image.new('RGB', (W, 92 + 2 * (H + 70)), (18, 18, 20)); dr = ImageDraw.Draw(IMG)
dr.text((10, 8), 'Pierlo - BMX Hero: the opening (0:00-0:36)', fill=(235, 235, 235), font=F(15))
dr.text((10, 30), 'blue = 16-beat grid line   grey = other bar lines   pink box = 4 extra beats   ticks: green = strong change on the grid, red = off it', fill=(170, 170, 170), font=F(11))
for r, (dd, lab) in enumerate([(d, 'Now: grid lines at 0:02, 0:10, 0:19 ... (0:00-0:02 treated as a 1-bar lead-in)'),
                               (alt, 'With your anomaly: first 16 is 0:00-0:08.8, 4 extra beats 0:08.8-0:10.9 (3 beats of silence + pickup), then 16s from 0:10.9')]):
    y0 = 70 + r * (H + 70); dr.text((10, y0 - 18), lab, fill=(230, 230, 160), font=F(12))
    strip(dd, y, sr, 10, y0, W - 20, H, 0, 36)
IMG.save(OUT + 'bmx-hero-opening.png'); print('ok')
