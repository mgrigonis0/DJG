"""Does the whole-track onset envelope pin the tempo (no aliasing) where the once-a-minute network slices can't?"""
import glob, sys, numpy as np, librosa
sys.path.insert(0, '/home/user/djg/pipeline'); import djg_fast as DF, beatthis as B
jobs = [(f, f'fma{i:02d}') for i, f in enumerate(sorted(glob.glob('/mnt/project-files/energy/test_tracks_fma/*.mp3')))]
jobs += [(glob.glob(f'/mnt/project-files/uploads/hearth/{u}*')[0], 'own_' + u) for u in ['5e2d8df7','bfa5f4ce','688044aa','efced297','dc1da3ac','6cf39823','0bf5c893','77205119','f892e413','ed2e3eff','4ba8e721','ca4a68fe','c9600174','ed676072']]
part, npart = int(sys.argv[1]), int(sys.argv[2])
def ray(t, w, bpm): return np.abs((w[None] * np.exp(2j * np.pi * t[None] * bpm[:, None] / 60)).sum(1)) / w.sum()
for i, (f, k) in enumerate(jobs):
    if i % npart != part: continue
    z = np.load(f'dump/{k}.npz'); y, _ = DF.load_mono(f)
    mag = np.abs(librosa.stft(y)); oenv = librosa.onset.onset_strength(S=librosa.power_to_db(librosa.feature.melspectrogram(S=mag**2, sr=22050)), sr=22050, hop_length=512)
    ft = np.arange(len(oenv)) * 512 / 22050; w = np.maximum(oenv - np.median(oenv), 0)
    ours = 60 / float(z['g'][1]) if len(z['g']) else 60 / float(z['ibi_lib'])
    BL = z['BL']; have = BL > -49; pf = B._peaks(BL, have); tn = pf / 50; wn = 1 / (1 + np.exp(-BL[np.round(pf).astype(int)]))
    lib = 60 / float(z['ibi_lib'])
    bpms = lib * (1 + np.linspace(-.02, .02, 801))
    o = bpms[np.argmax(ray(ft, w, bpms))]
    nb = bpms[np.argmax(ray(tn, wn, bpms))]
    print(f"{k} lib {lib:7.2f} ours {ours:7.2f} onset-env {o:7.2f} whole-net {nb:7.2f} | net-fit ours {ray(tn,wn,np.array([ours]))[0]:.2f} onset {ray(tn,wn,np.array([o]))[0]:.2f} net {ray(tn,wn,np.array([nb]))[0]:.2f}", flush=True)
