"""
SHP-Harmo - energy level (1-10) and energy curve.

Our own algorithm. Depends only on numpy, scipy (BSD) and librosa (ISC).
No Essentia code or models are used here.

Version 2 (research-led, see the "What makes a track feel energetic" doc). A track feels "energetic" when
  (spectral flux is measured but not scored since v2.1, see WEIGHTS)
  2. it is noisy / dense             (spectral flatness: hats, claps, noise, distortion)
  3. it is bright                    (energy above 2.5 kHz)
  4. it has a clear, strong pulse    (beat clarity; best predictor of how much people dance)
  5. drums hit hard and often        (percussive onset strength, percussive share)
  6. kick and bass drive it          (low-end weight + movement in 40-120 Hz)
  7. loud and squashed               (small weight: DJs gain-match anyway)
  8. fast                            (tempo, small weight)
Each ingredient is measured every half second, turned into a 0..1 score
against fixed reference ranges, mixed with weights, smoothed over ~8 s,
and mapped to the 1..10 scale. The track's number is taken from its
main body (upper half of the curve), so long intros don't drag it down.

Usage:
  python energy.py meta.json audio_dir out.json
"""
import sys, os, json
import numpy as np
import scipy.signal as sps
import librosa

SR = 22050
HOP = 512
NFFT = 2048
STEP_S = 0.5          # curve resolution
SMOOTH_S = 8.0        # smoothing window for the curve

# Reference ranges: value that counts as "very low" (0) and "very high" (1).
# Fixed, so a track's score doesn't depend on what else is in the library.
ANCHORS = {
    'perc':   (0.15, 0.55),   # share of energy that is percussive
    'onset':  (1.0, 5.0),     # mean onset strength (log-spectral flux)
    'bright': (-22.0, -8.0),  # dB of energy above 2.5 kHz vs total
    'full':   (0.30, 0.90),   # share of bands within 35 dB of the loudest
    'low':    (-16.0, -2.0),  # dB of 35-150 Hz energy vs total
    'loud':   (-22.0, -8.0),  # short-term K-weighted loudness, dB(LUFS-ish)
    'crest':  (16.0, 7.0),    # peak-to-RMS in dB (reversed: lower = more energy)
    'flux':   (1.0, 2.6),     # spectral flux: how fast the spectrum changes (dB/frame)
    'loflux': (0.5, 2.5),     # spectral flux in 40-120 Hz (kick/bass movement)
    'flat':   (-25.1, -13.9), # spectral flatness in dB (noise-likeness), v3.1: -60 dB floor
    'pulse':  (0.18, 0.81),   # beat salience at any metrical level (16ths to a bar)
}
# v2.1: 'flux' and 'loflux' are still measured but no longer scored. On the
# 13 test tracks they pulled against brightness/noisiness/beat clarity
# (r about -0.5) and against Mixed In Key, flattening every score toward the
# middle. Their research support came mostly from non-dance excerpts.
WEIGHTS = {
    'flat': 0.10, 'bright': 0.15, 'pulse': 0.20,
    'onset': 0.13, 'perc': 0.05, 'low': 0.12,
    'full': 0.05, 'loud': 0.05, 'crest': 0.05,
}
# v2.2 section curve: the kick drives energy; bright/noisy/busy sounds with
# no kick under them (risers, snare rolls, filtered breakdowns) count only
# half, because that is tension, not energy. Used for the curve only; the
# track number keeps the v2.1 formula, which scored best against listeners.
CURVE_KICK_WEIGHT = 0.15
# v3.1: gate 0.75 and beat regularity counts as tension too. A snare roll or a 16th hat
# pattern with no kick is perfectly regular, so 'pulse' read it as maximum groove and build-ups
# out-scored their drops. Checked on 69 real breakdowns and 13 built breakdown/build-up/drop
# arrangements: drop above build-up 10/13 -> 12/13, real drops rising 81% -> 87%.
CURVE_TENSION_GATE = 0.75
CURVE_SMOOTH_S = 4.0
TENSE = ('bright', 'flat', 'onset', 'perc', 'full', 'pulse')
TEMPO_RANGE = (95.0, 145.0)
# v3: no tempo bonus. Studies find BPM barely changes felt energy or dancing
# within dance music (Burger 2013; London 2016), and the bonus marked slow,
# heavy tracks down. Dropping it raised agreement with the Mixed In Key +
# Echo Nest consensus on held-out splits without hurting the listener test.
TEMPO_WEIGHT = 0.0


def _biquad_highshelf(fs, f0=1500.0, gain_db=4.0, q=0.71):
    A = 10 ** (gain_db / 40); w0 = 2 * np.pi * f0 / fs
    a = np.sin(w0) / (2 * q); c = np.cos(w0)
    b = [A * ((A + 1) + (A - 1) * c + 2 * np.sqrt(A) * a), -2 * A * ((A - 1) + (A + 1) * c),
         A * ((A + 1) + (A - 1) * c - 2 * np.sqrt(A) * a)]
    aa = [(A + 1) - (A - 1) * c + 2 * np.sqrt(A) * a, 2 * ((A - 1) - (A + 1) * c),
          (A + 1) - (A - 1) * c - 2 * np.sqrt(A) * a]
    return np.array(b) / aa[0], np.array(aa) / aa[0]


def k_weight(y, fs):
    """Approximate ITU-R BS.1770 K-weighting: high-pass ~40 Hz + high shelf."""
    b, a = sps.butter(2, 40.0 / (fs / 2), 'highpass')
    y = sps.lfilter(b, a, y)
    b, a = _biquad_highshelf(fs)
    return sps.lfilter(b, a, y)


def scale(x, lo, hi):
    return np.clip((np.asarray(x) - lo) / (hi - lo), 0.0, 1.0)


def raw_features(y, S=None, HP=None):
    """Per-frame raw ingredients, then averaged into STEP_S windows."""
    if S is None:
        S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP)) ** 2
    if HP is None:
        H, P = librosa.decompose.hpss(S, margin=1.0)
    else:
        H, P = HP
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    tot = S.sum(0) + 1e-10
    perc = P.sum(0) / (H.sum(0) + P.sum(0) + 1e-10)
    bright = 10 * np.log10(S[freqs >= 2500].sum(0) / tot + 1e-10)
    low = 10 * np.log10(S[(freqs >= 35) & (freqs < 150)].sum(0) / tot + 1e-10)
    mel = librosa.power_to_db(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=48, fmax=10000))
    full = (mel > mel.max(0, keepdims=True) - 35).mean(0)
    onset = librosa.onset.onset_strength(S=librosa.power_to_db(
        librosa.feature.melspectrogram(S=P, sr=SR, n_mels=64)), sr=SR)
    yk = k_weight(y, SR)
    ms = librosa.feature.rms(y=yk, frame_length=NFFT, hop_length=HOP)[0] ** 2
    peak = librosa.util.frame(np.pad(np.abs(y), (NFFT // 2, NFFT // 2)), frame_length=NFFT,
                              hop_length=HOP).max(0)
    # v2 ingredients
    melv2 = librosa.power_to_db(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=64, fmin=30, fmax=SR / 2))
    mf = librosa.mel_frequencies(66, fmin=30, fmax=SR / 2)[1:-1]
    rise = np.maximum(0, np.diff(melv2, axis=1, prepend=melv2[:, :1]))
    flux = rise.mean(0)
    loflux = rise[(mf >= 40) & (mf < 120)].mean(0)
    # v3.1: floor each frame at -60 dB below its peak before flatness, so the empty bins an MP3/AAC
    # encoder leaves behind don't read as 'less noisy' (re-encoding moved scores by 0.3 before)
    Sf = np.maximum(S, S.max(0, keepdims=True) * 1e-6 + 1e-12)
    flat = 10 * np.log10(np.exp(np.log(Sf).mean(0)) / Sf.mean(0))
    oenv_all = librosa.onset.onset_strength(S=melv2, sr=SR, hop_length=HOP)
    n = min(len(perc), len(ms), len(peak), len(onset), len(flux))
    per_step = int(round(STEP_S * SR / HOP))
    nsteps = n // per_step
    def pool(x, fn=np.mean):
        x = np.asarray(x[:nsteps * per_step]).reshape(nsteps, per_step)
        return fn(x, axis=1)
    # loudness & crest over 3 s windows (short-term loudness style)
    ms_s = pool(ms); pk_s = pool(peak, np.max)
    k = int(3.0 / STEP_S)  # 6 steps
    ms3 = np.convolve(ms_s, np.ones(k) / k, mode='same')
    pk3 = sps.order_filter(pk_s, np.ones(k + 1 - k % 2), k - k % 2)
    # beat salience at any metrical level: strongest repetition of the onset
    # envelope between 0.25 s and 2.2 s (16th notes up to a bar) in 8 s
    # windows. v2 only looked at 0.3-1.0 s, which rewarded a kick on every
    # beat and marked broken, swung or half-time grooves as "unclear".
    pulse = np.zeros(nsteps)
    win, lag_lo, lag_hi = int(8 * SR / HOP), int(0.25 * SR / HOP), int(2.2 * SR / HOP)
    for i in range(nsteps):
        c = i * per_step
        seg = oenv_all[max(0, c - win // 2): c + win // 2]
        seg = seg - seg.mean()
        if len(seg) < lag_hi + 5 or seg.std() == 0:
            continue
        ac = np.correlate(seg, seg, 'full')[len(seg) - 1:]
        pulse[i] = (ac[lag_lo:lag_hi] / (ac[0] + 1e-9)).max()
    feats = {
        'flux': pool(flux), 'loflux': pool(loflux), 'flat': pool(flat), 'pulse': pulse,
        'perc': pool(perc), 'onset': pool(onset), 'bright': pool(bright),
        'full': pool(full), 'low': pool(low),
        'loud': -0.691 + 10 * np.log10(ms3 + 1e-10),
        'crest': 20 * np.log10(pk3 + 1e-9) - 10 * np.log10(ms3 + 1e-10),
    }
    return feats


def _smooth(e, seconds):
    k = max(2, int(seconds / STEP_S))
    win = np.hanning(k); win /= win.sum()
    return np.convolve(np.pad(e, k // 2, mode='edge'), win, mode='same')[k // 2: k // 2 + len(e)]


def energy_curve(feats):
    """0..1 energy per step, smoothed (v2.1 formula, used for the track number)."""
    e = sum(WEIGHTS[k] * scale(feats[k], *ANCHORS[k]) for k in WEIGHTS) / sum(WEIGHTS.values())
    return _smooth(e, SMOOTH_S)


def kick_presence(y, bpm, S=None):
    """0..1 per step: how clearly a kick is playing. Periodicity of the
    40-100 Hz power envelope at the beat period, times its level."""
    if S is None:
        S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    p = S[(f >= 40) & (f < 100)].sum(0)
    on = np.maximum(0, np.diff(p, prepend=p[0]))
    lag = int(round(60 / bpm * SR / HOP)); per = int(round(STEP_S * SR / HOP)); win = int(4 * SR / HOP)
    n = len(on) // per; out = np.zeros(n)
    ref = np.percentile(on, 99) + 1e-12
    for i in range(n):
        seg = on[max(0, i * per - win // 2): i * per + win // 2]
        if len(seg) < 3 * lag:
            continue
        s = seg - seg.mean(); ac = np.correlate(s, s, 'full')[len(s) - 1:]
        if ac[0] <= 0:
            continue
        out[i] = max(ac[lag - 2:lag + 3].max(), 0) / ac[0] * np.clip(np.percentile(seg, 95) / ref * 3, 0, 1)
    out = np.convolve(out, np.ones(4) / 4, mode='same')
    return np.clip(out / 0.4, 0, 1)


def section_curve(feats, kick):
    """0..1 energy per step for following a track section by section, plus a
    0..1 'tension' value (bright/noisy/busy with no kick = build-up material)."""
    num, den, tense = 0.0, 0.0, 0.0
    for k, w in WEIGHTS.items():
        v = scale(feats[k], *ANCHORS[k])
        if k in TENSE:
            tense = tense + w * v
            v = v * ((1 - CURVE_TENSION_GATE) + CURVE_TENSION_GATE * kick)
        num = num + w * v; den += w
    num = num + CURVE_KICK_WEIGHT * kick; den += CURVE_KICK_WEIGHT
    tension = (tense / sum(WEIGHTS[k] for k in TENSE)) * (1 - kick)
    return _smooth(num / den, CURVE_SMOOTH_S), _smooth(tension, CURVE_SMOOTH_S)


def felt_bpm(y, S=None):
    """Tempo: take the kick-band (below 200 Hz) and full-band estimates; if
    they agree, done; if not, keep the one whose tempo is stronger across
    both bands' tempograms. Then a half/double-time check. Matched Mixed In
    Key within 4% on 59 of 64 test tracks."""
    if S is None:
        S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP)) ** 2
    low = librosa.power_to_db(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=32, fmax=200))
    full = librosa.power_to_db(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=64))
    ol = librosa.onset.onset_strength(S=low, sr=SR, hop_length=HOP)
    of = librosa.onset.onset_strength(S=full, sr=SR, hop_length=HOP)
    bl = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=ol, sr=SR, hop_length=HOP, start_bpm=125))[0])
    bf = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=of, sr=SR, hop_length=HOP, start_bpm=125))[0])
    tl = librosa.feature.tempogram(onset_envelope=ol, sr=SR, hop_length=HOP).mean(1)
    tf = librosa.feature.tempogram(onset_envelope=of, sr=SR, hop_length=HOP).mean(1)
    f = librosa.tempo_frequencies(len(tl), sr=SR, hop_length=HOP)
    def strength(b, t):
        m = (f > b * 0.97) & (f < b * 1.03)
        return t[m].max() / t[1:].max() if m.any() else 0.0
    if abs(bl - bf) / bf < 0.04:
        bpm = bf
    else:
        bpm = bl if strength(bl, tl) + strength(bl, tf) > strength(bf, tl) + strength(bf, tf) else bf
    if bpm < 90 and strength(2 * bpm, tf) >= 0.75 * strength(bpm, tf):
        bpm *= 2
    return bpm


def to_level(x):
    """0..1 -> 1..10 (one decimal)."""
    return np.round(1 + 9 * np.clip(x, 0, 1), 1)


def analyse(path, bpm=None):
    y, _ = librosa.load(path, sr=SR, mono=True)
    if bpm is None:
        bpm = felt_bpm(y)
    feats = raw_features(y)
    curve = energy_curve(feats)
    loud_enough = feats['loud'] > np.percentile(feats['loud'], 10) - 1  # skip silent tails
    body = np.sort(curve[loud_enough])[len(curve[loud_enough]) // 2:]  # upper half = main body
    kick = kick_presence(y, bpm)
    n = min(len(kick), len(curve)); kick = kick[:n]
    sec, tension = section_curve({k: v[:n] for k, v in feats.items()}, kick)
    # align the section curve's main-body level with the track number's
    sec = sec + (body.mean() - np.sort(sec)[len(sec) // 2:].mean())
    t = scale(bpm, *TEMPO_RANGE)
    track01 = (1 - TEMPO_WEIGHT) * body.mean() + TEMPO_WEIGHT * t
    parts = {k: float(np.mean(scale(feats[k], *ANCHORS[k]))) for k in WEIGHTS}
    raw = {k: float(np.median(v)) for k, v in feats.items()}
    return {
        'energy': float(to_level(track01)),
        'energy_raw': float(1 + 9 * np.clip(track01, 0, 1)),
        'energy_peak': float(to_level(np.percentile(sec, 95))),
        'energy_low': float(to_level(np.percentile(sec, 10))),
        'bpm': bpm,
        'ingredients_0to1': parts,
        'raw_medians': raw,
        'curve_step_s': STEP_S,
        'curve': [float(v) for v in to_level(sec)],
        'kick': [round(float(v), 2) for v in kick],
        'tension': [round(float(v), 2) for v in tension],
    }


def analyse_shared(y, mag, mask_harm, bpm=None):
    """analyse() on an already decoded track, reusing the shared STFT magnitude and HPSS median filters
    (median of power = (median of magnitude)^2 exactly, so H, P are identical to librosa's)."""
    S = mag ** 2
    HP = (S * mask_harm, S * (1.0 - mask_harm))   # mask_harm = softmask(median(S) over time, over freq), see fastmed.hpss_masks
    if bpm is None:
        bpm = felt_bpm(y, S)
    feats = raw_features(y, S, HP)
    curve = energy_curve(feats)
    loud_enough = feats['loud'] > np.percentile(feats['loud'], 10) - 1  # skip silent tails
    body = np.sort(curve[loud_enough])[len(curve[loud_enough]) // 2:]  # upper half = main body
    kick = kick_presence(y, bpm, S)
    n = min(len(kick), len(curve)); kick = kick[:n]
    sec, tension = section_curve({k: v[:n] for k, v in feats.items()}, kick)
    # align the section curve's main-body level with the track number's
    sec = sec + (body.mean() - np.sort(sec)[len(sec) // 2:].mean())
    t = scale(bpm, *TEMPO_RANGE)
    track01 = (1 - TEMPO_WEIGHT) * body.mean() + TEMPO_WEIGHT * t
    parts = {k: float(np.mean(scale(feats[k], *ANCHORS[k]))) for k in WEIGHTS}
    raw = {k: float(np.median(v)) for k, v in feats.items()}
    return {
        'energy': float(to_level(track01)),
        'energy_raw': float(1 + 9 * np.clip(track01, 0, 1)),
        'energy_peak': float(to_level(np.percentile(sec, 95))),
        'energy_low': float(to_level(np.percentile(sec, 10))),
        'bpm': bpm,
        'ingredients_0to1': parts,
        'raw_medians': raw,
        'curve_step_s': STEP_S,
        'curve': [float(v) for v in to_level(sec)],
        'kick': [round(float(v), 2) for v in kick],
        'tension': [round(float(v), 2) for v in tension],
    }


if __name__ == '__main__':
    meta = json.load(open(sys.argv[1]))
    audio_dir, out_path = sys.argv[2], sys.argv[3]
    out = {}
    for fname, info in meta.items():
        r = analyse(os.path.join(audio_dir, fname), info.get('bpm'))
        out[fname] = dict(info, **r)
        print(f"{r['energy']:4.1f}  (low {r['energy_low']:.1f} / peak {r['energy_peak']:.1f})  "
              f"{info['artist']} - {info['title']}   "
              + ' '.join(f"{k}={v:.2f}" for k, v in r['raw_medians'].items()))
    json.dump(out, open(out_path, 'w'))
