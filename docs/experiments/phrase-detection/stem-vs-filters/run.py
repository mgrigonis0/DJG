"""Per-track: beat/bar grid, Demucs stem levels per bar, cheap filter levels per bar, timings.
Writes one npz per track into OUT."""
import os, sys, time, json, subprocess, numpy as np, librosa, torch

SRC = '/mnt/project-files/uploads/hearth'
OUT = '/home/user/stemtest/out'
os.makedirs(OUT, exist_ok=True)
TRACKS = {  # unique uploads (Eden Burns was uploaded twice; d951cbab skipped)
 '5e2d8df7-078b-4719-995d-46eae1602e91': 'Austin Ato - Susana',
 'bfa5f4ce-fe5a-4a33-b871-8528e391694d': 'Blue Hawaii - I Felt Love',
 '688044aa-1bde-447c-af85-0dd81c2b6369': 'Eden Burns - Invercargirl',
 'efced297-ce4f-4037-9087-dc44107ea490': 'Enzo is Burning - Cap',
 'dc1da3ac-2287-4c46-a8ba-15e950ac3442': 'FJAAK - Matte',
 '6cf39823-630c-4491-a5c8-9cb4ecc82213': 'Jam El Mar - Stab',
 '0bf5c893-1e80-43bc-b44c-1c7e4a90006d': 'Lazywax - Santa Catarina',
 '77205119-aa35-4f38-9a58-47178c9888c9': 'Masarima - Freak Like U',
 'f892e413-1ff8-40c5-9ab9-2dff5c138468': 'Miss Kittin & the Hacker - The Beach',
 'ed2e3eff-138b-47ca-a8a8-c2251222fdd5': 'Mutsumi - Look Down At Your Feet Below',
 '4ba8e721-1db2-4529-8d10-00262dc890e4': "O'Flynn - Ashiko",
 'ca4a68fe-169e-4570-a4bf-e85dc4e4261d': 'Plattenlieferant - BLAZE A BLUNT',
 'c9600174-d86e-4b6e-8011-5bee24717e87': 'Skee Mask - Muk FM',
 'ed676072-23c2-4390-a241-650156cdd19a': 'Yere - Where The Party At',
}

def decode(path, sr, ch):
    raw = subprocess.run(['ffmpeg', '-v', 'quiet', '-i', path, '-f', 'f32le', '-ac', str(ch), '-ar', str(sr), '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, ch).T.copy()

def per_bar(power_frames, frame_times, bars):
    """mean power per bar -> dB"""
    idx = np.searchsorted(frame_times, bars)
    out = np.array([power_frames[..., a:b].mean(-1) if b > a else power_frames[..., a:a+1].mean(-1)
                    for a, b in zip(idx[:-1], idx[1:])])
    return 10 * np.log10(out + 1e-10)

def main(model):
    for uid, name in TRACKS.items():
        fn = os.path.join(OUT, uid[:8] + '.npz')
        if os.path.exists(fn):
            continue
        path = os.path.join(SRC, uid)
        st = decode(path, 44100, 2)
        sr = 22050
        y = librosa.resample(st.mean(0), orig_sr=44100, target_sr=sr)
        # shared grid: beats from librosa, bars = groups of 4 beats
        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units='time')
        bars = beats[::4]
        bars = np.append(bars, len(y) / sr)

        # ---- cheap filters (timed) ----
        t0 = time.process_time(); w0 = time.time()
        hop = 512
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)) ** 2
        H, P = librosa.decompose.hpss(S, kernel_size=31)
        f = librosa.fft_frequencies(sr=sr, n_fft=2048)
        band = lambda X, lo, hi: X[(f >= lo) & (f < hi)].sum(0)
        ft = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop)
        # mid/side from the 44.1k stereo, downsampled energy
        side = librosa.resample((st[0] - st[1]) / 2, orig_sr=44100, target_sr=sr)
        Ss = np.abs(librosa.stft(side, n_fft=2048, hop_length=hop)) ** 2
        cheap = np.stack([
            band(P, 40, 120) + band(P, 150, 250) + band(P, 2000, 5000) + band(P, 6000, 11025),  # drums proxy
            band(H, 30, 150),            # bass proxy
            band(H, 300, 4000),          # pads/leads/vocals proxy
            Ss[(f >= 150)].sum(0),       # side (wide) energy
            S.sum(0),                    # plain full-band level (baseline)
            band(P, 40, 120),            # kick band only
        ])
        cheap_db = per_bar(cheap, ft, bars)
        cheap_cpu = time.process_time() - t0; cheap_wall = time.time() - w0

        # ---- Demucs (timed) ----
        t0 = time.process_time(); w0 = time.time()
        from demucs.apply import apply_model
        wav = torch.from_numpy(st)[None]
        ref = wav.mean(1)
        mu, sd = ref.mean(), ref.std()
        with torch.no_grad():
            src = apply_model(model, (wav - mu) / sd, shifts=0, split=True, overlap=0.25, progress=False)[0] * sd + mu
        dm_cpu = time.process_time() - t0; dm_wall = time.time() - w0
        stems = src.numpy().mean(1)  # (4, n) mono per stem: drums, bass, other, vocals
        stems = np.stack([librosa.resample(s, orig_sr=44100, target_sr=sr) for s in stems])
        frames = librosa.util.frame(np.pad(stems, ((0, 0), (1024, 1024))), frame_length=2048, hop_length=hop)
        pw = (frames ** 2).mean(1)
        ftd = librosa.frames_to_time(np.arange(pw.shape[1]), sr=sr, hop_length=hop)
        stem_db = per_bar(pw, ftd, bars)

        np.savez(fn, bars=bars, tempo=np.atleast_1d(tempo), cheap_db=cheap_db, stem_db=stem_db,
                 cheap_cpu=cheap_cpu, cheap_wall=cheap_wall, dm_cpu=dm_cpu, dm_wall=dm_wall, dur=len(y) / sr)
        print(f'{name}: {len(bars)-1} bars, cheap {cheap_wall:.1f}s, demucs {dm_wall:.1f}s', flush=True)
