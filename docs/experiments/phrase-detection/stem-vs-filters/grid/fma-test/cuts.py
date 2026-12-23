"""Cut-outs (2+ beats at least 12 dB below the surrounding 8 bars): is the bar after one a 16-beat grid line?"""
import sys, json, glob, os, subprocess, numpy as np, librosa, pickle
sys.path.insert(0, '/home/user/djg/app/backend'); import djg_backend.analysis.postprocess as P
jobs = [(f'/home/user/fmatest/raw/{i:02d}.json', f) for i, f in enumerate(sorted(glob.glob('/mnt/project-files/energy/test_tracks_fma/*.mp3')))]
jobs += [(f, glob.glob('/mnt/project-files/uploads/hearth/' + os.path.basename(f)[:8] + '*')[0]) for f in sorted(glob.glob('/home/user/stemtest/raw/*.json'))]
part, npart = int(sys.argv[1]), int(sys.argv[2]); out = {}
for n, (jf, af) in enumerate(jobs):
    if n % npart != part: continue
    t = json.load(open(jf)); bc, be, bf = (np.array(t[k]) for k in ('barC','barE','barF')); bars = np.array(t['bars']); ibi = 60 / t['bpm']
    g = P.grid16(bc, be, bf); s, e = P._ph_body(bf)
    y = np.frombuffer(subprocess.run(['ffmpeg','-v','quiet','-i',af,'-f','f32le','-ac','1','-ar','11025','-'],capture_output=True).stdout, np.float32)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))**2; ft = np.arange(S.shape[1])*256/11025; full = 10*np.log10(S.sum(0)+1e-9)
    nb = len(bars); lv = np.full((nb, 4), np.nan)
    for b in range(nb):
        for j in range(4):
            m = (ft >= bars[b] + j*ibi) & (ft < bars[b] + (j+1)*ibi)
            if m.any(): lv[b, j] = full[m].mean()
    cuts = []
    for b in range(max(s, 4), min(e, nb - 4)):
        ref = np.nanmedian(lv[max(s, b-4):b+5]); low = lv[b] < ref - 12
        run = max((len(x) for x in ''.join('1' if v else '0' for v in low).split('0')), default=0)
        if run >= 2: cuts.append((b, ''.join('x' if v else '.' for v in low)))
    out[jf] = dict(name=os.path.basename(af), bars=bars.tolist(), phase=g['phase'], an=g['anomalies'], cuts=cuts, body=(s, e))
pickle.dump(out, open(f'/tmp/cuts{part}.pkl', 'wb'))
