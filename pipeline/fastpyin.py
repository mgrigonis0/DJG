"""Faster librosa.pyin with bit-identical output.
librosa's pYIN spends most of its time in a per-frame Python loop (trough search, Boltzmann prior via
scipy.stats). The trough search and prior are done here in one numba pass over all frames; the
per-frame dot product with the threshold prior stays in numpy (same BLAS call, same rounding),
and everything after the loop is librosa's code unchanged. Verified identical f0 / voicing on test tracks."""
import numpy as np, numba
import librosa.core.pitch as _pitch

@numba.njit(cache=True)
def _troughs(yin, thr1, expk, fact):
    nper, nfr = yin.shape
    nthr = thr1.shape[0]
    # pass 1: count troughs per frame
    cnt = np.zeros(nfr, np.int64)
    for i in range(nfr):
        c = 0
        for p in range(nper):
            if p == 0:
                t = yin[0, i] < yin[1, i]
            elif p == nper - 1:
                t = yin[p, i] < yin[p - 1, i]
            else:
                t = (yin[p, i] < yin[p - 1, i]) and (yin[p, i] <= yin[p + 1, i])
            if t: c += 1
        cnt[i] = c
    off = np.zeros(nfr + 1, np.int64)
    for i in range(nfr): off[i + 1] = off[i] + cnt[i]
    tidx = np.empty(off[nfr], np.int64)
    prior = np.zeros((off[nfr], nthr), np.float64)
    gmin = np.empty(nfr, np.int64); nbelow = np.empty(nfr, np.int64)
    ntr = np.zeros(nthr, np.int64); pos = np.zeros(nthr, np.int64)
    for i in range(nfr):
        o = off[i]; c = 0
        for p in range(nper):
            if p == 0:
                t = yin[0, i] < yin[1, i]
            elif p == nper - 1:
                t = yin[p, i] < yin[p - 1, i]
            else:
                t = (yin[p, i] < yin[p - 1, i]) and (yin[p, i] <= yin[p + 1, i])
            if t:
                tidx[o + c] = p; c += 1
        if c == 0:
            gmin[i] = -1; nbelow[i] = 0; continue
        for j in range(nthr): ntr[j] = 0
        g = 0
        for a in range(c):
            h = yin[tidx[o + a], i]
            if h < yin[tidx[o + g], i]: g = a          # np.argmin: first minimum
            for j in range(nthr):
                if h < thr1[j]: ntr[j] += 1
        for j in range(nthr): pos[j] = -1
        for a in range(c):
            h = yin[tidx[o + a], i]
            for j in range(nthr):
                if h < thr1[j]:
                    pos[j] += 1
                    prior[o + a, j] = fact[ntr[j]] * expk[pos[j]]
        gmin[i] = g
        hg = yin[tidx[o + g], i]; nb = 0
        for j in range(nthr):
            if not (hg < thr1[j]): nb += 1
        nbelow[i] = nb
    return off, tidx, prior, gmin, nbelow

def _pyin_helper(yin_frames, sr, thresholds, boltzmann_parameter, beta_probs, no_trough_prob,
                 min_period, fmin, n_pitch_bins, n_bins_per_semitone):
    lam = np.float64(boltzmann_parameter)
    nthr = len(thresholds) - 1
    kk = np.arange(yin_frames.shape[0] + 1, dtype=np.float64)
    expk = np.exp(-lam * kk)                                   # scipy boltzmann._pmf: fact*exp(-lambda_*k)
    with np.errstate(divide='ignore', invalid='ignore'):
        fact = (1 - np.exp(-lam)) / (1 - np.exp(-lam * kk))   # fact for N = 0..max (N=0 unused)
    off, tidx, prior, gmin, nbelow = _troughs(np.ascontiguousarray(yin_frames), np.ascontiguousarray(thresholds[1:]), expk, fact)
    sumb = np.array([np.sum(beta_probs[:n]) for n in range(nthr + 1)])
    yin_probs = np.zeros_like(yin_frames)
    for i in range(yin_frames.shape[1]):
        if gmin[i] < 0: continue
        o, e = off[i], off[i + 1]
        probs = np.ascontiguousarray(prior[o:e]).dot(beta_probs)
        probs[gmin[i]] += no_trough_prob * sumb[nbelow[i]]
        yin_probs[tidx[o:e], i] = probs
    # ---- from here on: librosa's code, unchanged ----
    yin_period, frame_index = np.nonzero(yin_probs)
    n_periods = yin_frames.shape[0]
    interior = (yin_period > 0) & (yin_period < n_periods - 1)
    p_safe = np.clip(yin_period, 1, n_periods - 2)
    v_center = yin_frames[p_safe, frame_index]
    v_plus = yin_frames[p_safe + 1, frame_index]
    v_minus = yin_frames[p_safe - 1, frame_index]
    a = v_plus + v_minus - 2.0 * v_center
    b = 0.5 * (v_plus - v_minus)
    valid = interior & (np.abs(b) < np.abs(a))
    shift = np.zeros_like(b)
    np.divide(-b, a, out=shift, where=valid)
    period_candidates = min_period + yin_period + shift
    f0_candidates = sr / period_candidates
    bin_index = 12 * n_bins_per_semitone * np.log2(f0_candidates / fmin)
    bin_index = np.clip(np.round(bin_index), 0, n_pitch_bins).astype(int)
    observation_probs = np.zeros((2 * n_pitch_bins, yin_frames.shape[1]))
    observation_probs[bin_index, frame_index] = yin_probs[yin_period, frame_index]
    voiced_prob = np.clip(np.sum(observation_probs[:n_pitch_bins, :], axis=0, keepdims=True), 0, 1)
    observation_probs[n_pitch_bins:, :] = (1 - voiced_prob) / n_pitch_bins
    return observation_probs[np.newaxis], voiced_prob

def install():
    setattr(_pitch, '__pyin_helper', _pyin_helper)
