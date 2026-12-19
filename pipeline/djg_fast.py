"""SHP-Harmo: key-pipeline (analyze -> beats -> beats_final -> beats_stable) + energy v3.1 for one track,
decoding once and computing the harmonic/percussive split once. Outputs match the original scripts.
Usage: python djg_fast.py OUTDIR WORKERS track1.mp3 track2.mp3 ...
Writes OUTDIR/raw.json, OUTDIR/beats_stable.json (inputs for score.py / merge_stable.py) and OUTDIR/energy.json."""
import os, sys, json, time
import numpy as np, librosa, scipy.signal as ss
from scipy.ndimage import maximum_filter1d, minimum_filter1d
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastmed import hpss_masks
from fastmed2 import hpss_filters
import fastviterbi; fastviterbi.install()
import energy_core as E
import fastpyin; fastpyin.install()
import fastcqt; fastcqt.install()
import fastac; fastac.install()
import fastistft; fastistft.install()
import beatthis

SR = 22050; HOP = 512

def load_mono(path, sr=SR):
    """Same samples as librosa.load(path, sr=sr, mono=True), without its slow strided channel mean."""
    import soundfile as sf
    with sf.SoundFile(path) as f:
        sr0 = f.samplerate
        y = f.read(frames=-1, dtype=np.float32, always_2d=False)
    if y.ndim == 2:
        if y.shape[1] == 2:
            y = (y[:, 0] + y[:, 1]) / np.float32(2)      # == np.mean over channels (float32 sum, then /2)
        else:
            y = librosa.to_mono(y.T)
    return librosa.resample(y, orig_sr=sr0, target_sr=sr, res_type='soxr_hq'), sr

def analyze_part(y, mag, yh, yp, path):
    """analyze.py for one track (raw.json record) + yh margin-1 / yp."""
    dur = len(y) / SR
    P2 = mag ** 2
    melP2 = librosa.feature.melspectrogram(S=P2, sr=SR)                # used twice below (onsets, MFCCs)
    oenv = librosa.onset.onset_strength(S=librosa.power_to_db(melP2), sr=SR, hop_length=HOP)
    tempo, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP, start_bpm=120, tightness=200)
    bt = librosa.frames_to_time(beats, sr=SR, hop_length=HOP)
    p0 = np.median(np.diff(bt))
    idx = np.concatenate([[0], np.cumsum(np.maximum(1, np.round(np.diff(bt) / p0)))])
    for _ in range(3):
        A = np.vstack([np.ones_like(idx), idx]).T
        coef, *_ = np.linalg.lstsq(A, bt, rcond=None)
        res = bt - A @ coef
        keep = np.abs(res) < 0.06
        coef, *_ = np.linalg.lstsq(A[keep], bt[keep], rcond=None)
    ibi = coef[1]; bpm = 60 / ibi
    S = np.abs(librosa.stft(yp, hop_length=HOP))
    low = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S[:40]), sr=SR, hop_length=HOP)
    gridb = coef[0] + idx * ibi
    vals = [np.mean(low[beats[k::4]]) for k in range(4)]
    k = int(np.argmax(vals))
    bt = np.where(np.abs(bt - gridb) < 0.06, bt, gridb)
    # bar 1: the Beat This! downbeat network (beatthis.py), which can change phase mid-track after a stray half bar or
    # odd beats; the low-band onset guess above only if the network heard no clear downbeat anywhere
    # The beats and tempo come from the network's beats too when its slices heard enough of them (19 Dec 2026):
    # librosa's tempo is often slightly off (126.19 for 126.0) and its beats then slide most of a beat over a track.
    ph, bt, g = beatthis.downbeats(y, bt, ibi)
    if g is not None:
        ibi = g[1]; bpm = 60 / ibi
        fb = np.clip(librosa.time_to_frames(bt, sr=SR, hop_length=HOP), 0, len(low) - 1)
        k = int(np.argmax([np.mean(low[fb[j::4]]) for j in range(4)]))
    segs = [(0, len(bt), k)]
    if ph is not None:
        cut = [0] + [i + 1 for i in np.where(np.diff(ph) != 0)[0]] + [len(bt)]
        segs = [(a, b, int(ph[a])) for a, b in zip(cut, cut[1:])]
    bars = []
    for si, (a, b, p) in enumerate(segs):
        j0 = a + (p - a) % 4                                # first downbeat of this stretch
        if j0 >= len(bt):
            continue
        first = bt[j0]
        if si == 0:
            while first - 4 * ibi > -1e-3: first -= 4 * ibi
        end = bt[b] - 0.06 if b < len(bt) else dur
        t = first
        while t < end: bars.append(t); t += 4 * ibi
    bars = np.array(bars)
    for i, b in enumerate(bars):
        j = np.argmin(np.abs(bt - b))
        if abs(bt[j] - b) < 0.08: bars[i] = bt[j]
    C = librosa.feature.chroma_cqt(y=yh, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz('C1'), n_octaves=7, bins_per_octave=36)
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    ft = librosa.frames_to_time(np.arange(C.shape[1]), sr=SR, hop_length=HOP)
    MF = librosa.feature.mfcc(S=librosa.power_to_db(melP2), sr=SR, n_mfcc=13); del melP2
    Sm = P2; fr = librosa.fft_frequencies(sr=SR)
    bands = np.vstack([np.log(Sm[(fr >= lo) & (fr < hi)].sum(0) + 1e-6) for lo, hi in [(20, 150), (150, 600), (600, 3000), (3000, 11025)]])
    TF = np.vstack([MF, bands])
    barC = []; barE = []; barF = []
    edges = list(bars) + [dur]
    for i in range(len(bars)):
        m = (ft >= edges[i]) & (ft < edges[i + 1])
        if m.sum() == 0: barC.append(np.zeros(12)); barE.append(0); barF.append(np.zeros(TF.shape[0])); continue
        barF.append(TF[:, m[:TF.shape[1]]].mean(1))
        w = rms[m] + 1e-6
        barC.append((C[:, m] * w).sum(1) / w.sum()); barE.append(float(np.mean(rms[m])))
    barC = np.array(barC); barE = np.array(barE); barF = np.array(barF)
    nov = np.zeros(len(bars))
    for i in range(4, len(bars) - 4):
        a = barC[i - 4:i].mean(0); b = barC[i:i + 4].mean(0)
        nov[i] = np.linalg.norm(a / (a.sum() + 1e-9) - b / (b.sum() + 1e-9)) * 3 + abs(np.log((barE[i:i + 4].mean() + 1e-4) / (barE[i - 4:i].mean() + 1e-4)))
    phase8 = int(np.argmax([nov[o::8].sum() for o in range(8)]))
    N = 1600; seg = len(y) // N
    pk = np.abs(y[:seg * N]).reshape(N, seg).max(1); pk = (pk / pk.max()).round(3).tolist()
    gw = rms + 1e-6; G = (C * gw).sum(1) / gw.sum()
    return dict(dur=dur, bpm=bpm, bars=bars.tolist(), barC=barC.tolist(), barE=barE.tolist(), barF=barF.tolist(), phase8=phase8, peaks=pk, G=G.tolist())

def key_notes_part(y, yh, t):
    """beats.py (tuning + beat grid; its R is unused downstream), beats_final.py (bass band, kick;
    its mid/high bands are replaced downstream) and beats_stable.py (mid/high bands)."""
    t = json.loads(json.dumps(t))  # same float handling as the JSON hand-off between scripts
    # --- beats.py: tuning and beats
    Ct = np.abs(librosa.cqt(yh, sr=SR, fmin=librosa.note_to_hz('C2'), n_bins=600, bins_per_octave=120, hop_length=2048)) ** 2
    e = Ct.sum(1); h = np.array([e[np.arange(len(e)) % 10 == k].sum() for k in range(10)]); h = h - h.min()
    z = (h * np.exp(2j * np.pi * np.arange(10) / 10)).sum() / h.sum(); tun = float(np.angle(z) / (2 * np.pi)); conf = float(abs(z))
    bars = np.array(t['bars']); ibi = np.median(np.diff(bars)) / 4
    beats = np.concatenate([bars[:, None] + np.arange(4)[None, :] * (np.append(np.diff(bars), ibi * 4)[:, None] / 4)], 0).ravel()
    v = json.loads(json.dumps(dict(tuning=round(float(tun), 3), tconf=round(conf, 2), beats=beats.round(3).tolist())))
    # --- beats_final.py: bass from pYIN (MID/HIGH are overwritten by beats_stable, so not computed)
    tun = v['tuning']; beats = np.array(v['beats']); ibi = np.median(np.diff(beats))
    BSR = 4000
    b_, a_ = ss.butter(6, 280 / (22050 / 2)); yl = ss.filtfilt(b_, a_, yh); yl = librosa.resample(yl, orig_sr=22050, target_sr=BSR)
    f0, vf, vp = librosa.pyin(yl, fmin=38, fmax=260, sr=BSR, frame_length=512, hop_length=64, center=True, resolution=0.1)
    rms = librosa.feature.rms(y=yl, frame_length=512, hop_length=64)[0][:len(f0)]
    tt = librosa.frames_to_time(np.arange(len(f0)), sr=BSR, hop_length=64)
    mi_ = librosa.hz_to_midi(f0) - tun; ok = (vp > .5) & np.isfinite(mi_); mi = np.where(ok, np.round(np.nan_to_num(mi_)).astype(int), -1)
    idx = np.clip(np.searchsorted(beats, tt) - 1, 0, len(beats) - 1); ph = (tt - beats[idx]) / ibi; kick = set()
    for nt in np.unique(mi[mi >= 0]):
        sel = mi == nt
        if sel.sum() >= 200 and (ph[sel] < .5).mean() > .85 and sel.sum() > .15 * ok.sum(): kick.add(int(nt))
    mf = np.nan_to_num(mi_, nan=-99.0)
    rng = maximum_filter1d(mf, 7) - minimum_filter1d(np.where(ok, mf, 999.0), 7)
    steady = ok & (np.abs(mi_ - np.round(np.nan_to_num(mi_))) <= .3) & (rng < .5)
    good = steady & ~(np.isin(mi, list(kick)) & (ph < .5))
    BASS = np.zeros((len(beats), 12)); np.add.at(BASS, (idx[good], mi[good] % 12), rms[good] * vp[good])
    BASS /= (np.bincount(idx, minlength=len(beats))[:, None] + 1e-9)
    R = np.zeros((len(beats), 3, 12)); R[:, 0] = BASS
    tot = R[:, 0].sum(1); ref = np.percentile(tot[tot > 0], 95) if (tot > 0).any() else 1
    R[:, 0] = R[:, 0] / ref * 100
    v = dict(tuning=v['tuning'], tconf=v['tconf'], beats=v['beats'], R=np.round(R, 1).tolist(), kick=[librosa.midi_to_note(k) for k in kick])
    v = json.loads(json.dumps(v))
    # --- beats_stable.py: mid/high bands
    C = np.abs(librosa.cqt(yh, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz('C3') * 2 ** (tun / 12) * 2 ** (-2 / 60), n_bins=300, bins_per_octave=60))
    pk = (C > np.roll(C, 1, 0)) & (C >= np.roll(C, -1, 0))
    off = np.arange(300) % 5; note = np.arange(300) // 5
    keep = pk & np.isin(off, [1, 2, 3])[:, None]
    # == np.add.at(Em, note, ...) (rows added in index order, float64), without add.at's overhead
    K5 = np.where(keep, C, 0).astype(np.float64).reshape(60, 5, -1)
    Em = (((K5[:, 0] + K5[:, 1]) + K5[:, 2]) + K5[:, 3]) + K5[:, 4]
    btw = pk & np.isin(off, [0, 4])[:, None]; nb = np.where(off == 4, note, note - 1)
    # == np.add.at into 61 rows then drop row 0: row n+1 gets bin 5n+4 (off 4), then bins 5n+5..5n+8 (off 0..3, only off 0 non-zero)
    W = np.where(btw, C, 0).astype(np.float64)
    BE = np.zeros((60, C.shape[1])); BE[:] = W[4::5]; BE[:59] += W[5::5]; BE[:59] += W[6::5]; BE[:59] += W[7::5]; BE[:59] += W[8::5]
    ft = librosa.frames_to_time(np.arange(C.shape[1]), sr=SR, hop_length=HOP)
    beats = np.array(v['beats']); edges = np.append(beats, t['dur'])
    MID = np.zeros((len(beats), 12)); HIGH = np.zeros((len(beats), 12))
    for i in range(len(beats)):
        m = (ft >= edges[i]) & (ft < edges[i + 1])
        if not m.any(): continue
        med = np.median(Em[:, m], axis=1)
        g = BE[:, m].mean(1)
        for n in range(59):
            a, b = med[n], med[n + 1]
            if a > 0 and b > 0 and g[n] >= .3 * min(a, b):
                if a >= b: med[n] = .35 * (a + b); med[n + 1] = 0
                else: med[n + 1] = .35 * (a + b); med[n] = 0
        med = med.reshape(5, 12)
        MID[i] = med[0:2].sum(0); HIGH[i] = med[2:5].sum(0)
    R = np.array(v['R'], float)
    for b, X in ((1, MID), (2, HIGH)):
        tot = X.sum(1); ref = np.percentile(tot[tot > 0], 95) if (tot > 0).any() else 1; R[:, b] = X / ref * 100
    return dict(v, R=np.round(R, 1).tolist())

def band_levels(mag):
    """Waveform for the app: low (<150 Hz), mid (150-2500 Hz) and high (>2500 Hz) levels per STFT frame
    (43 a second), each scaled to 0-255 against its own 99th percentile. Read from the shared spectrogram."""
    f = librosa.fft_frequencies(sr=SR, n_fft=2 * (mag.shape[0] - 1))
    out = {}
    for name, sel in (('lo', f < 150), ('mi', (f >= 150) & (f < 2500)), ('hi', f >= 2500)):
        v = np.sqrt((mag[sel] ** 2).sum(0))
        ref = np.percentile(v, 99) + 1e-9
        out[name] = np.clip(v / ref * 255, 0, 255).astype(np.uint8)
    return dict(rate=SR / HOP, **out)

def analyse_track(path, timings=None):
    T = {}; t0 = time.perf_counter()
    def lap(name):
        nonlocal t0
        t1 = time.perf_counter(); T[name] = t1 - t0; t0 = t1
    y, _ = load_mono(path); lap('decode')
    D = librosa.stft(y)                                     # n_fft 2048, hop 512: shared by every step
    mag, phase = librosa.magphase(D); del D; lap('stft')
    harm, perc = hpss_filters(mag)                          # exact, ~8x faster than scipy's
    m1, m2, me = hpss_masks(harm, perc); del harm, perc; lap('median filters + masks')
    # the three signals the key steps need, then free the complex spectrogram and masks early (memory)
    yh1 = librosa.istft((mag * m1) * phase, dtype=y.dtype, length=len(y))           # hpss margin 1: harmonic
    # hpss margin 1: percussive. The inverse STFT is linear and the two masks add up to 1, so this is the signal minus
    # its harmonic part; one inverse STFT fewer (outputs checked identical on 51 tracks, optimisation/README.md)
    yp1 = y - yh1
    del m1
    yh2 = librosa.istft((mag * m2) * phase, dtype=y.dtype, length=len(y))           # harmonic(margin=2)
    del m2, phase; lap('istft')
    en = E.analyse_shared(y, mag, me); del me; lap('energy')
    wf = band_levels(mag); lap('waveform bands')
    raw = analyze_part(y, mag, yh1, yp1, path); del yh1, yp1; lap('beats+chroma (analyze)')
    bst = key_notes_part(y, yh2, raw); lap('tuning+bass+notes')
    return dict(path=path, raw=raw, beats_stable=bst, energy=en, waveform=wf, timings=T)

def _init():
    os.environ.setdefault('OMP_NUM_THREADS', '1')

if __name__ == '__main__':
    out, workers, paths = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
    os.makedirs(out, exist_ok=True)
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers, initializer=_init) as ex:
            res = list(ex.map(analyse_track, paths))
    else:
        res = [analyse_track(p) for p in paths]
    json.dump({r['path']: r['raw'] for r in res}, open(os.path.join(out, 'raw.json'), 'w'))
    json.dump({r['path']: r['beats_stable'] for r in res}, open(os.path.join(out, 'beats_stable.json'), 'w'))
    json.dump({os.path.basename(r['path']): r['energy'] for r in res}, open(os.path.join(out, 'energy.json'), 'w'))
    json.dump({r['path']: r['timings'] for r in res}, open(os.path.join(out, 'timings.json'), 'w'))
