"""Frame-level (22050 Hz, hop 512) Demucs stem power and cheap filter band power, so they can be put on any bar grid.
Writes OUT2/<id>.npz with ft (frame times), stem (4, n) power, cheap (6, n) power."""
import os, numpy as np, librosa, torch
exec(open('/home/user/stemtest/run.py').read().split('def per_bar')[0])   # TRACKS, decode, SRC
OUT2 = '/home/user/stemtest/out2'; os.makedirs(OUT2, exist_ok=True)

def frames_one(uid, model, do_demucs=True):
    st = decode(os.path.join(SRC, uid), 44100, 2); sr = 22050; hop = 512
    y = librosa.resample(st.mean(0), orig_sr=44100, target_sr=sr)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)) ** 2
    H, P = librosa.decompose.hpss(S, kernel_size=31)
    f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    band = lambda X, lo, hi: X[(f >= lo) & (f < hi)].sum(0)
    side = librosa.resample((st[0] - st[1]) / 2, orig_sr=44100, target_sr=sr)
    Ss = np.abs(librosa.stft(side, n_fft=2048, hop_length=hop)) ** 2
    cheap = np.stack([band(P, 40, 120) + band(P, 150, 250) + band(P, 2000, 5000) + band(P, 6000, 11025),
                      band(H, 30, 150), band(H, 300, 4000), Ss[f >= 150].sum(0), S.sum(0), band(P, 40, 120)])
    ft = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)
    from demucs.apply import apply_model
    wav = torch.from_numpy(st)[None]; ref = wav.mean(1); mu, sd = ref.mean(), ref.std()
    with torch.no_grad():
        src = apply_model(model, (wav - mu) / sd, shifts=0, split=True, overlap=0.25, progress=False)[0] * sd + mu
    stems = np.stack([librosa.resample(s, orig_sr=44100, target_sr=sr) for s in src.numpy().mean(1)])
    fr = librosa.util.frame(np.pad(stems, ((0, 0), (1024, 1024))), frame_length=2048, hop_length=hop)
    pw = (fr ** 2).mean(1)[:, :len(ft)]
    np.savez(os.path.join(OUT2, uid[:8] + '.npz'), ft=ft[:pw.shape[1]], stem=pw.astype(np.float32),
             cheap=cheap[:, :pw.shape[1]].astype(np.float32))

def main2(model):
    for uid, name in TRACKS.items():
        if os.path.exists(os.path.join(OUT2, uid[:8] + '.npz')): continue
        frames_one(uid, model); print(name, flush=True)
