import sys, json, numpy as np, subprocess, librosa
sys.path.insert(0, '/home/user/djg/app/backend'); import djg_backend.analysis.postprocess as P
t = json.load(open('/home/user/fmatest/raw/28.json')); bc, be, bf = (np.array(t[k]) for k in ('barC','barE','barF'))
bars = np.array(t['bars']); ibi = 60 / t['bpm']; mm = lambda x: f'{int(x//60)}:{x%60:05.2f}'
ev = P._ph_evidence(bc, be, bf); s, e = P._ph_body(bf); g = P.grid16(bc, be, bf)
print('body', s, e, 'first bar', bars[0], 'GR_EDGE', P.GR_EDGE, 'phase at start', g['phase'][:12])
y = np.frombuffer(subprocess.run(['ffmpeg','-v','quiet','-i','/mnt/project-files/energy/test_tracks_fma/Pierlo - BMX Hero [39804].mp3','-f','f32le','-ac','1','-ar','11025','-'],capture_output=True).stdout, np.float32)
S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))**2; f = librosa.fft_frequencies(sr=11025, n_fft=1024); ft = np.arange(S.shape[1])*256/11025
full = 10*np.log10(S.sum(0)+1e-9); lo = 10*np.log10(S[f<150].sum(0)+1e-9); hi = 10*np.log10(S[f>3000].sum(0)+1e-9)
med, ml, mh = np.median(full), np.median(lo), np.median(hi)
print('first audio onset >-30dB at', ft[np.argmax(full > med - 30)])
for b in range(0, 16):
    row = []
    for j in range(4):
        t0 = bars[b] + j*ibi; m = (ft >= t0) & (ft < t0 + ibi); row.append(f"{full[m].mean()-med:+5.1f}/{lo[m].mean()-ml:+5.1f}/{hi[m].mean()-mh:+5.1f}")
    print(b, mm(bars[b]), f'ev {ev[b]:.2f}', 'grid' if (b - g['phase'][b]) % 4 == 0 else '    ', ' '.join(row))
