import sys, json, numpy as np, subprocess, librosa
sys.path.insert(0, '/home/user/djg/app/backend'); import djg_backend.analysis.postprocess as P
t = json.load(open('/home/user/fmatest/raw/28.json')); bc, be, bf = (np.array(t[k]) for k in ('barC','barE','barF'))
bars = np.array(t['bars']); ibi = 60 / t['bpm']; mm = lambda x: f'{int(x//60)}:{x%60:05.2f}'
ev = P._ph_evidence(bc, be, bf); g = P.grid16(bc, be, bf); s, e = P._ph_body(bf); print('n bars', len(bars), 'body', s, e, 'dur', t['dur'])
pk = P._gr_peaks(ev); T = np.median(sorted(ev[pk])[-10:])
y = np.frombuffer(subprocess.run(['ffmpeg','-v','quiet','-i','/mnt/project-files/energy/test_tracks_fma/Pierlo - BMX Hero [39804].mp3','-f','f32le','-ac','1','-ar','11025','-'],capture_output=True).stdout, np.float32)
S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))**2; f = librosa.fft_frequencies(sr=11025, n_fft=1024); ft = np.arange(S.shape[1])*256/11025
full = 10*np.log10(S.sum(0)+1e-9); lo = 10*np.log10(S[f<150].sum(0)+1e-9); med, ml = np.median(full), np.median(lo)
cl, _ = P.phrase_starts(bc, be, bf, [], grid=g)
for b in range(50, len(bars)):
    row = []
    for j in range(4):
        t0 = bars[b] + j*ibi; m = (ft >= t0) & (ft < t0 + ibi); row.append(f"{full[m].mean()-med:+5.1f}/{lo[m].mean()-ml:+5.1f}" if m.any() else '   -   ')
    print(f"idx {b:3d} (bar {b+1:3d}) {mm(bars[b])} ev {ev[b]:.2f}{'*' if b in pk and ev[b] >= .7*T else ' '} straight:{'L' if b%4==0 else ' '} restarted:{'L' if (b-g['phase'][b])%4==0 else ' '} mark:{'M' if b in cl else ' '}", ' '.join(row))
