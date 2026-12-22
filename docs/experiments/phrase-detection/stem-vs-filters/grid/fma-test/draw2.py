exec(open('/home/user/fmatest/draw.py').read().split("if __name__")[0])
import librosa
sheet('15', [(200, 280)], '- beat tracking glitch', 'Three bars that are only 1 or 2 beats long (2:29, 3:44, 4:10). The one at 4:10 sits inside the restart at 4:08: the "restart" is the bar counter slipping, not the music.', '1-beat-glitch-our-ego.png')
sheet('28', [(30, 130)], '- restarts of 4 beats', 'Two 1-bar (4-beat) restarts at 0:54 and 1:49. They break even the 8-beat count; 13 of the 16 restarts on the test tracks are 4 or 12 beats long.', '2-four-beat-restarts-bmx-hero.png')
sheet('21', [(170, 250)], '- an 8-beat restart like the confirmed ones', '2 extra bars (8 beats) at 3:27-3:31, then the grid carries on. Same shape as Jam El Mar and Miss Kittin.', '3-eight-beat-restart-citylife.png')
sheet('44', [(110, 190)], '- shifts that cancel out', 'A stretch off the grid from 2:15 to 2:38 that comes back to it; the grid runs straight through, as on Mutsumi.', '4-cancelled-arrepio.png')
d = D['43']; sheet('43', [(0, d['dur'] / 2), (d['dur'] / 2, d['dur'])], '- no grid fits', 'Our tempo 84 BPM vs 129 in the reference list (2:3). 5 of 10 strong changes miss even the 8-beat count; moving the whole grid by a bar would fit better.', '5-no-grid-fits-unexpected.png')
# downbeat picture: low-band energy around each strong change, one row each; good track vs suspicious one
def rows(k):
    d = D[k]; y, sr = audio(d['name']); hop = 128
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop)) ** 2; f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    lo = np.log(S[f < 150].sum(0) + 1e-6); ft = np.arange(S.shape[1]) * hop / sr; bar = d['barlen']; b = np.array(d['bars'])
    R = []
    for i in d['strong']:
        tt = b[i] + np.linspace(-bar, bar, 400); v = np.interp(tt, ft, lo); v = (v - v.min()) / (np.ptp(v) + 1e-9); R.append(v)
    return d, np.array(R)
W, H = 1400, 360; IMG = Image.new('RGB', (W, H), (18, 18, 20)); dr = ImageDraw.Draw(IMG)
dr.text((10, 8), 'Where in the bar the changes hit: bass/kick level around each strong change, from 1 bar before to 1 bar after (bright = loud)', fill=(235, 235, 235), font=F(14))
for c, (k, lab) in enumerate([('33', 'looks right: changes hit on beat 1'), ('50', 'suspicious: changes hit on beat 2, so the downbeat may be 1 beat off')]):
    d, R = rows(k); x0 = 10 + c * 700; y0 = 60; w, h = 660, 240
    dr.text((x0, 34), f"{d['name'][:40]}: {lab}", fill=(230, 230, 160), font=F(12))
    rh = h / len(R)
    for r, v in enumerate(R):
        for x in range(w):
            g = int(v[int(x / w * 399)] * 255); dr.line([(x0 + x, y0 + r * rh), (x0 + x, y0 + (r + 1) * rh - 1)], fill=(g, int(g * .8), 40))
    for j in range(-4, 5):
        xx = x0 + (j + 4) / 8 * w; dr.line([(xx, y0 - 4), (xx, y0 + h + 4)], fill=(70, 140, 255) if j % 4 == 0 else (120, 120, 130), width=3 if j == 0 else 1)
        dr.text((xx - 10, y0 + h + 8), 'bar' if j == 0 else (f'{j % 4 + 1}' if j % 4 else '1'), fill=(170, 170, 170), font=F(11))
IMG.save(OUT + '6-downbeat-check-seguro.png'); print('ok')
