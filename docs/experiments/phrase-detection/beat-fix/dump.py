"""Per track: librosa beats as in djg_fast, then the Beat This pass with internals; plus the network over the WHOLE
track (for diagnosis only) -> npz."""
import sys, os, glob, time, inspect, numpy as np, librosa
sys.path.insert(0, '/home/user/djg/pipeline')
import djg_fast as DF, beatthis as B
src = inspect.getsource(B.downbeats).replace("    return phase_path(p, COST)[0], bt, g", "    return phase_path(p, COST)[0], bt, g, d, bl, have, ph")
src = src.replace("return None, bt, g", "return None, bt, g, d, bl, have, ph")
ns = dict(B.__dict__); exec(src, ns); dbx = ns['downbeats']
def run(path, out):
    y, _ = DF.load_mono(path); SR, HOP = DF.SR, DF.HOP
    mag = np.abs(librosa.stft(y)); P2 = mag ** 2
    oenv = librosa.onset.onset_strength(S=librosa.power_to_db(librosa.feature.melspectrogram(S=P2, sr=SR)), sr=SR, hop_length=HOP)
    tempo, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP, start_bpm=120, tightness=200)
    bt = librosa.frames_to_time(beats, sr=SR, hop_length=HOP); p0 = np.median(np.diff(bt))
    idx = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(bt) / p0)))])
    for _ in range(3):
        A = np.vstack([np.ones_like(idx), idx]).T; coef, *_ = np.linalg.lstsq(A, bt, rcond=None)
        keep = np.abs(bt - A @ coef) < 0.06; coef, *_ = np.linalg.lstsq(A[keep], bt[keep], rcond=None)
    ibi = coef[1]; gridb = coef[0] + idx * ibi; bt = np.where(np.abs(bt - gridb) < 0.06, bt, gridb)
    t0 = time.time(); ph, bt2, g, d, bl, have, slices = dbx(y, bt, ibi); tb = time.time() - t0
    # full network pass (diagnosis only)
    n = len(y) // 441 + 1; D = np.full(n, -50., np.float32); BL = np.full(n, -50., np.float32); st = -B.BORDER
    while st < n:
        ob, od = B.network(B.spect_slice(y, st)); a = max(0, st) + (B.BORDER if st > 0 else 0); b = min(n, st + B.FR) - (B.BORDER if st + B.FR < n else 0)
        D[a:b] = od[a - st:b - st]; BL[a:b] = ob[a - st:b - st]; st += B.FR - 2 * B.BORDER
    np.savez(out, ibi_lib=ibi, bt_lib=bt, ph=ph if ph is not None else np.array([]), bt=bt2, g=np.array(g if g else []),
             d=d, bl=bl, have=have, D=D, BL=BL, dur=len(y) / 22050, tb=tb,
             slices=np.array([[k, -1 if v is None else v] for k, v in slices.items()]))
    print(os.path.basename(out), round(60 / ibi, 1), 'net-grid', None if g is None else round(60 / g[1], 1), 'beatthis s', round(tb, 1), flush=True)
if __name__ == '__main__':
    jobs = []
    for f in sorted(glob.glob('/mnt/project-files/energy/test_tracks_fma/*.mp3')): jobs.append((f, f'fma{len(jobs):02d}'))
    for u in ['5e2d8df7','bfa5f4ce','688044aa','efced297','dc1da3ac','6cf39823','0bf5c893','77205119','f892e413','ed2e3eff','4ba8e721','ca4a68fe','c9600174','ed676072']:
        jobs.append((glob.glob(f'/mnt/project-files/uploads/hearth/{u}*')[0], 'own_' + u))
    part, np_ = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs('dump', exist_ok=True)
    for i, (f, k) in enumerate(jobs):
        if i % np_ == part and not os.path.exists(f'dump/{k}.npz'): run(f, f'dump/{k}.npz')
