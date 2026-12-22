"""Grid experiments: (1) piecewise 16-beat grid with anomalies, (2) beat-level downbeat check,
(3) repetition vote, (4) confidence-gated combination. Shares helpers with gridcmp.py."""
import numpy as np, json, glob, os
exec(open('/home/user/stemtest/gridcmp.py').read().split("if __name__")[0])

def peaks(ev, top=None):
    n = len(ev); pk = [i for i in range(1, n - 1) if ev[i] >= ev[max(0, i - 2):i + 3].max() and ev[i] > 0]
    pk = sorted(pk, key=lambda i: -ev[i]); return sorted(pk[:top] if top else pk)

# ---- 1. piecewise grid: Viterbi over phase 0..3 per bar; a peak earns its evidence when it sits on a grid line,
#         changing phase costs SWITCH (in units of the track's strong-peak evidence) ----
def piecewise(ev, switch=2.0, min_run=16):
    n = len(ev); pk = peaks(ev); w = np.zeros(n); w[pk] = ev[pk]
    strong = np.median(sorted(ev[pk])[-10:]) if pk else 1.0
    cost = switch * strong
    score = np.zeros((n, 4)); back = np.zeros((n, 4), int)
    for b in range(n):
        gain = np.array([w[b] if b % 4 == o else 0 for o in range(4)])
        if b == 0: score[b] = gain; continue
        for o in range(4):
            stay = score[b - 1, o]; sw = score[b - 1].max() - cost; j = int(np.argmax(score[b - 1]))
            score[b, o], back[b, o] = (stay, o) if stay >= sw else (sw, j)
            score[b, o] += gain[o]
    o = int(np.argmax(score[-1])); ph = np.zeros(n, int)
    for b in range(n - 1, -1, -1):
        ph[b] = o; o = back[b, o]
    # anomaly = first bar of a new phase run; merge runs shorter than min_run into neighbours
    return ph, [b for b in range(1, n) if ph[b] != ph[b - 1]]

def anomaly_bar(ph, ev, b0):
    """Place the anomaly at the strongest evidence peak around the phase change (the change is between grid lines)."""
    lo, hi = max(0, b0 - 8), min(len(ev), b0 + 2)
    return lo + int(np.argmax(ev[lo:hi]))

# ---- 2. beat-level check: 4 beats per bar (equal split), novelty of 16-beat windows each side on cheap features,
#         summed at each beat offset within the bar over the whole track ----
def beat_level(z, bars, dur):
    edges = np.append(bars, dur); beats = []
    for a, b in zip(edges[:-1], edges[1:]): beats += list(a + (b - a) * np.arange(4) / 4)
    beats = np.array(beats); X = bar_db(z['cheap'][[0, 1, 2, 5]], z['ft'], beats, dur)    # dB per beat
    n = len(X); nov = np.zeros(n)
    for i in range(16, n - 16):
        nov[i] = np.abs(X[i:i + 16].mean(0) - X[i - 16:i].mean(0)).sum()
    pk = peaks(nov, top=40)
    s = np.array([sum(nov[i] for i in pk if i % 4 == k) for k in range(4)])
    srt = np.sort(s); return int(np.argmax(s)), (srt[-1] - srt[-2]) / (s.sum() + 1e-9)

# ---- 3. repetition vote: structure features (Serra): recurrence of 4-bar embedded features, lag matrix, smoothed,
#         novelty = change between consecutive lag rows ----
def repetition_evidence(t, body, m=4):
    bc, bf = np.array(t['barC']), np.array(t['barF'])
    X = np.hstack([bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9) * 2.5, (bf - bf.mean(0)) / (bf.std(0) + 1e-9) * .6])
    n = len(X); E = np.array([X[i:i + m].ravel() for i in range(n - m + 1)])
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9); S = E @ E.T; k = len(E)
    thr = np.quantile(S, .9, axis=1, keepdims=True); R = (S >= thr) & (S >= thr.T)
    L = np.zeros((k, k))
    for i in range(k):
        for l in range(k):
            L[i, l] = R[i, (i + l) % k]
    from scipy.ndimage import gaussian_filter
    L = gaussian_filter(L.astype(float), (1.0, 0.5))
    nov = np.zeros(n); nov[1:k] = np.linalg.norm(np.diff(L, axis=0), axis=1)
    s, e = body; nov[:s] = 0; nov[e:] = 0; return nov

def vote_scores(ev, top=10, ph_mask=None):
    pk = sorted(peaks(ev), key=lambda i: -ev[i])[:top]
    return np.array([sum(ev[b] for b in pk if (b - o) % 4 == 0) for o in range(4)])

def margin(s):
    srt = np.sort(s); return (srt[-1] - srt[-2]) / (s.sum() + 1e-9)
