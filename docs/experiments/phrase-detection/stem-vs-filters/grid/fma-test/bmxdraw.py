exec(open('/home/user/fmatest/draw.py').read().split("if __name__")[0])
import copy
d = D['28']; y, sr = audio(d['name']); W, H = 1400, 120
alt = copy.deepcopy(d); ph = np.array(alt['phase']).copy(); ph[39:] = 3; ph[25:39] = 2; alt['phase'] = ph
alt['an'] = [d['an'][0], dict(kind='insert', a=38, b=39, phase=3)]
IMG = Image.new('RGB', (W, 92 + 2 * (H + 70)), (18, 18, 20)); dr = ImageDraw.Draw(IMG)
dr.text((10, 8), 'Pierlo - BMX Hero: where do the second 4 extra beats go?', fill=(235, 235, 235), font=F(15))
dr.text((10, 30), 'blue = 16-beat grid line   grey = other bar lines   pink box = the 4 extra beats   ticks: green = strong change on the grid, red = off it', fill=(170, 170, 170), font=F(11))
for r, (dd, lab) in enumerate([(d, "Rule's choice: extra beats 1:49-1:51. Hits 1:31 and 1:51, misses 1:25.   Fit score 12.0"),
                               (alt, 'Your suggestion: extra beats 1:23-1:25 (the cut-out). Hits 1:25 and 1:51, misses 1:31.   Fit score 11.1')]):
    y0 = 70 + r * (H + 70); dr.text((10, y0 - 18), lab, fill=(230, 230, 160), font=F(12))
    strip(dd, y, sr, 10, y0, W - 20, H, 45, 125)
IMG.save(OUT + 'bmx-hero-two-placements.png'); print('ok')
