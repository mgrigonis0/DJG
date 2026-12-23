"""python leftover.py prefix [from to] : how much of the sound is left, by band and near drum hits"""
import sys, numpy as np, soundfile as sf, scipy.signal as ss
p = sys.argv[1]; L = [sf.read(f'{p}_{k}.wav', dtype='float32', always_2d=True)[0] for k in ('original', 'no_drums', 'background')]; SR = 44100
if len(sys.argv) > 3: L = [x[int(float(sys.argv[2]) * SR):int(float(sys.argv[3]) * SR)] for x in L]
n = min(map(len, L)); L = [x[:n] for x in L]; dB = lambda v: 10 * np.log10(v + 1e-12); o = dB((L[0] ** 2).mean())
print('level left, dB against the original: drums out', round(dB((L[1] ** 2).mean()) - o, 1), 'drums and notes out', round(dB((L[2] ** 2).mean()) - o, 1))
for a, b in ((20, 120), (120, 500), (500, 2000), (2000, 8000), (8000, 18000)):
    s = ss.butter(4, [a, b], 'band', fs=SR, output='sos'); e = [dB((ss.sosfilt(s, x, axis=0) ** 2).mean()) for x in L]; print(f'  {a}-{b} Hz', round(e[1] - e[0], 1), round(e[2] - e[0], 1))
