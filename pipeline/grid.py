"""Module one: the grid of a track. One tempo and one first marker, from audio samples alone.

    find_grid(y) -> dict(first, bpm, sure, steady, ...)       y: 22050 Hz mono float audio

first   time (s) of the first grid marker: the first bar line ("1" of a bar of 4 beats) at which the music is playing.
        Beats before it (a pickup) are left out, and so is silence at the start of the file.
        Can be a few ms below 0 when the file starts on the attack of the first beat.
bpm     the tempo, one value for the whole track. Beat k of the grid is at first + k * 60 / bpm.
steady  False if the music does not keep to one grid (played by hand, tempo changes, no beat): don't trust the result.
sure    False if not steady, or if two beats of the bar are nearly as likely to be the "1", or if the network
        hears its beats elsewhere, or if its tempo leaves the grid for a long stretch: worth a listen.

How it works
1. Onsets: how suddenly each part of the spectrum gets louder, 689 times a second.
2. Rough beats: the small Beat This! network (beatthis.py) listens to a few 10 s slices and marks beats and downbeats.
3. Tempo: every tempo from 65 to 184 is tried against those beats and against the repetition of the onsets over the whole
   track. A track of 5 minutes pins the tempo down to about 0.001 BPM.
4. Fine fit: the average onset pattern of one beat is lined up with every stretch of 16 beats; a straight line through
   the offsets corrects tempo and position (robustly: stretches that disagree lose their say).
5. Position: the beat is put on the attack of the drum, the steepest rise of the average beat, not on the middle of the
   hit where the network puts it (6-25 ms later).
6. Half or double speed: if the network marks only every other beat the tempo is halved; below 78 BPM it is doubled.
7. Bar line: which beat of four is the "1" is decided from three independent sources: the network's downbeats, the beats
   on which sections start or end, and the start of the sound (producers export from the first bar). If they disagree the network listens to the
   whole track first.

Only numpy, scipy, librosa's mel filters and the MIT-licensed network are used."""
import numpy as np
import scipy.fft as sfft
import librosa
import beatthis as B

SR = 22050
HOP = 32
FPS = SR / HOP                # onset frames per second
NFFT = 256
LATE = .0016                  # s: the onset peak comes this much before the true attack (measured on synthetic drums)
SNAP = .0015                  # BPM: a tempo this close to a whole number is that number (when the fit can't tell)
GROUPS = (slice(0, 3), slice(3, 9), slice(9, 18), slice(18, 32))      # bass, low mid, high mid, treble of 32 mel bands
CLEAR = .4                    # the best beat must lead the next by this much, or the network listens to all of it (and then: not sure)
HEARD = .4                    # share of the network's beats that must sit on the grid, or: not sure
AWAY = 3                      # stretches of 8 s in a row at another tempo than the grid's, or: not sure
SLOW = 78.                    # BPM: slower than this is counted at double speed. Every bar line stays a bar line
EARLY = .9                    # beats: a bar still counts as the first if its sound starts this late (an off-beat hi-hat)
W_NET, W_SEC, W_START = 1., 1., .3                                    # say of the three sources for the "1"


# ---- onsets ---------------------------------------------------------------------------------------------------------
def onsets(y, lag=3):
    """onset strength per frame: rise of log magnitude over `lag` frames, summed over bass, middle and treble"""
    w = np.hanning(NFFT + 1)[:-1].astype(np.float32)
    n = len(y) // HOP + 1
    yp = np.pad(y.astype(np.float32), (NFFT // 2, NFFT))
    fb = librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=20, fmin=20, fmax=11000, norm=None).astype(np.float32)
    fb = fb[fb.sum(1) > 0]
    fc = (fb * np.arange(NFFT // 2 + 1)).sum(1) / fb.sum(1) * SR / NFFT
    bands = [s / s.sum() for s in ((fc < 220) * 1., ((fc >= 220) & (fc < 2500)) * 1., (fc >= 2500) * 1.)]
    bw = np.sum(bands, 0).astype(np.float32)
    out = np.zeros(n, np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(yp, NFFT)[::HOP]
    for a in range(0, n, 8192):
        b = min(n, a + 8192)
        a0 = max(0, a - lag)
        M = np.log1p(100 * (np.abs(sfft.rfft(frames[a0:b] * w, axis=1)) @ fb.T))
        d = np.maximum(0, M[lag:] - M[:-lag]) @ bw
        out[a0 + lag:b] = d
    return out


def sound_start(y, db):
    """first time the level passes `db` below the track's loud level"""
    n = len(y) // 55
    r = np.sqrt((y[:n * 55].reshape(-1, 55).astype(np.float64) ** 2).mean(1))
    if n == 0 or r.max() <= 0:
        return 0.
    return float(np.argmax(r > np.percentile(r, 95) * 10 ** (db / 20)) * 55 / SR)


def music_start(y):
    """when the music starts: the first sound, or, if that is only a steady noise (vinyl, tape), the end of the noise"""
    a, b = sound_start(y, -50), sound_start(y, -35)
    if b - a > .5:
        x = y[int(a * SR):int(b * SR)]
        r = np.sqrt((x[:len(x) // 1102 * 1102].reshape(-1, 1102).astype(np.float64) ** 2).mean(1))[1:-1]    # 50 ms
        if len(r) and np.percentile(r, 95) < 2 * np.percentile(r, 5):
            return b
    return a


# ---- network slices -------------------------------------------------------------------------------------------------
class Listener:
    """beat and downbeat logits (50 a second) in the slices heard so far"""
    def __init__(self, y):
        self.y = y
        self.n = len(y) // 441 + 1
        self.beat = np.full(self.n, -50., np.float32)
        self.down = np.full(self.n, -50., np.float32)
        self.have = np.zeros(self.n, bool)
        self.slices = 0

    def net(self, st):
        return B.network(B.spect_slice(self.y, st))

    def listen(self, st, enough=.8):
        n, FR, BD = self.n, B.FR, B.BORDER
        st = int(max(-BD, min(st, n - FR + BD)))
        a = max(0, st) + (BD if st > 0 else 0)
        b = min(n, st + FR) - (BD if st + FR < n else 0)
        if self.have[a:b].mean() > enough:
            return
        ob, od = self.net(st)
        self.beat[a:b] = ob[a - st:b - st]
        self.down[a:b] = od[a - st:b - st]
        self.have[a:b] = True
        self.slices += 1


def _peaks(x):
    i = np.where((x[1:-1] > 0) & (x[1:-1] >= x[:-2]) & (x[1:-1] > x[2:]))[0] + 1
    a, b, c = x[i - 1], x[i], x[i + 1]
    den = a - 2 * b + c
    return (i + np.where(den < 0, .5 * (a - c) / np.where(den < 0, den, -1), 0)) / 50., 1 / (1 + np.exp(-b))


# ---- tempo ----------------------------------------------------------------------------------------------------------
def rough_grid(on, L, lo=65., hi=184.):
    """best (time of a beat, seconds per beat) for the network's beats and the whole track's onset repetition.
    Also returns how well the network's beats fit it (0-1) and the best other tempo's score relative to it"""
    t, w = _peaks(L.beat)
    if len(t) < 8:
        return None
    e = on[:len(on) // 4 * 4].reshape(-1, 4).mean(1)
    e = e - e.mean()
    n = sfft.next_fast_len(len(e) * 4)
    S = np.abs(sfft.rfft(e, n)) ** 2 / ((e ** 2).sum() * len(e) / 2 + 1e-9)      # share of the onsets' variance
    df = FPS / 4 / n
    f = np.arange(lo / 60, hi / 60, df / 2)
    run = np.concatenate([[0], np.cumsum(np.diff(t) > 3)])              # which stretch of listening each beat is from
    Z = np.zeros((run[-1] + 1, len(f)), complex)
    for r in range(run[-1] + 1):
        m = run == r
        for i in range(0, len(f), 512):
            Z[r, i:i + 512] = np.exp(-2j * np.pi * f[i:i + 512, None] * t[None, m]) @ w[m]
    # 1 = the network's beats sit on one grid: across the whole track, and within each stretch
    z = (np.abs(Z.sum(0)) + np.abs(Z).sum(0)) / 2 / w.sum()
    s = np.zeros(len(f))
    for h in range(1, 9):                                               # the beat and its divisions, over the whole track
        j = np.round(f * h / df).astype(int)
        s += np.maximum(np.maximum(S[j - 1], S[j]), S[j + 1])
    heard = L.have.sum() / 50.
    fill = np.minimum(1, w.sum() * z / (heard * f))                      # share of the grid's beats the network marked
    over = np.minimum(1, heard * f / w.sum())                            # fewer grid beats than marked: too slow
    q = z * np.sqrt(s * fill) * over
    i = int(np.argmax(q))
    r = f / f[i]
    far = (np.abs(r - 1) > .01) & (np.abs(r - 2) > .02) & (np.abs(r - .5) > .005)
    ibi = 1 / f[i]
    # where in the beat: the spot most of the network's beats share. Their average would be pulled to the off-beats
    x = np.exp(2j * np.pi * (t / ibi - np.arange(0, 1, .005)[:, None]))
    j = int(np.argmax(np.exp(40 * (x.real - 1)) @ w))
    m = x[j].real > .8                                                   # within a tenth of a beat
    t0 = (j * .005 + np.angle((x[j] * w)[m].sum()) / (2 * np.pi)) * ibi
    return t0 % ibi, ibi, float(np.abs(Z[:, i].sum()) / w.sum()), float(q[far].max() / q[i])


def fine_fit(on, t0, ibi, chunk=16, maxlag=.045):
    """corrects (t0, ibi) by lining the average beat up with every `chunk` beats.
    Returns t0, ibi, offsets of the chunks from the grid (s) and how much each counted"""
    M = int(maxlag * FPS)
    res = w = np.zeros(0)
    for _ in range(5):
        L = int(ibi * .5 * FPS)
        c = (t0 + np.arange(int((len(on) / FPS - t0) / ibi)) * ibi) * FPS
        i = np.round(c).astype(int)
        ks = np.where((i - L - M >= 0) & (i + L + M < len(on)))[0]
        nc = len(ks) // chunk
        if nc < 3:
            return t0, ibi, res, w
        ks = ks[:nc * chunk]
        E = on[i[ks][:, None] + np.arange(-L - M, L + M + 1)]
        T = E.mean(0)[M:-M]
        T = (T - T.mean()) / (np.linalg.norm(T - T.mean()) + 1e-9)
        C = E.reshape(nc, chunk, -1).mean(1)
        C = C - C.mean(1, keepdims=True)
        X = ks.reshape(nc, chunk).mean(1)
        O = (i[ks] - c[ks]).reshape(nc, chunk).mean(1)
        W = np.zeros(nc)
        for j in range(nc):
            cc = np.correlate(C[j], T, 'valid')
            m = int(np.argmax(cc))
            if 0 < m < len(cc) - 1:
                den = cc[m - 1] - 2 * cc[m] + cc[m + 1]
                O[j] += m - M + (.5 * (cc[m - 1] - cc[m + 1]) / den if den < 0 else 0)
                W[j] = max(0., cc[m] / (np.linalg.norm(C[j]) + 1e-9)) ** 2
        O = O / FPS
        A = np.vstack([np.ones(nc), X]).T
        w = W.copy()
        for _ in range(8):
            sw = np.sqrt(w + 1e-9)
            co = np.linalg.lstsq(A * sw[:, None], O * sw, rcond=None)[0]
            res = O - A @ co
            w = W / (1 + (res / (1.5 * np.median(np.abs(res)) + .0005)) ** 2)
        t0 += co[0]
        ibi += co[1]
        if abs(co[0]) < 1e-5 and abs(co[1]) < 1e-8:
            break
    return t0, ibi, res, w


def attack(on, t0, ibi, reach=.05):
    """offset (s) from the grid to the attack: the peak of the average onset curve within `reach` of the beat"""
    L = int(reach * FPS) + 1
    c = (t0 + np.arange(1, int((len(on) / FPS - t0) / ibi) - 1) * ibi) * FPS
    i = np.round(c).astype(int)
    ok = (i - L >= 0) & (i + L < len(on))
    if not ok.any():
        return 0.
    m = on[i[ok][:, None] + np.arange(-L, L + 1)].mean(0)
    j = 1 + int(np.argmax(m[1:-1]))
    den = m[j - 1] - 2 * m[j] + m[j + 1]
    return (j - L + (.5 * (m[j - 1] - m[j + 1]) / den if den < 0 else 0) + (i[ok] - c[ok]).mean()) / FPS + LATE


def on_grid(L, t0, ibi):
    """share of the network's beats that sit on the grid (0-1)"""
    t, w = _peaks(L.beat)
    x = (t - t0) / ibi
    return float(w[np.abs(x - np.round(x)) < .12].sum() / w.sum())


def off_tempo(L, ibi, span=8., tol=.03):
    """longest run of `span` s stretches in which the network's beats are regular but at another tempo than the grid's.
    Half and double speed count as the same tempo; stretches without a regular beat end a run. A tempo that differs in
    what was heard so far makes the network listen to the whole track first"""
    def away(a):
        x = t[(t >= a) & (t < a + span)]
        if len(x) < 8:
            return False
        d = np.diff(x)
        if np.mean(np.abs(d - np.median(d)) < .04) < .8:
            return False
        d = np.polyfit(np.arange(len(x)), x, 1)[0] if np.all(np.abs(d - np.median(d)) < .04) else np.median(d)
        return min(abs(ibi * m / d - 1) for m in (.5, 1, 2)) > tol

    n = int(span * 50)
    t, w = _peaks(L.beat)
    t = t[w > .3]
    if not any(L.have[a:a + n].all() and away(a / 50) for a in range(0, L.n - n, 50)):
        return 0
    for st in range(0, L.n, B.FR - 2 * B.BORDER):
        L.listen(st - B.BORDER, .97)
    t, w = _peaks(L.beat)
    t = t[w > .3]
    best = run = 0
    for a in range(0, L.n - n, n):
        run = run + 1 if away(a / 50) else 0
        best = max(best, run)
    return best


def half_time(L, t0, ibi):
    """True if the network marks only every other beat of this grid: the tempo is half of it"""
    t, w = _peaks(L.beat)
    x = (t - t0) / ibi
    k = np.round(x).astype(int)
    on = np.abs(x - k) < .15
    a, b = w[on & (k % 2 == 0)].sum(), w[on & (k % 2 == 1)].sum()
    return min(a, b) < .45 * max(a, b), int(b > a)


# ---- which beat is the "1" -------------------------------------------------------------------------------------------
def beat_levels(y, t0, ibi):
    """32-band log-mel level of every beat; the first row is beat 0 (t0 is the first beat of the file)"""
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=441, window=B._WIN)) / np.float32(32)
    M = np.log1p(1000 * (S.T @ B._fb())).reshape(S.shape[1], 32, 4).mean(2)
    n = int((len(y) / SR - t0) / ibi)
    c = np.vstack([np.zeros(32), np.cumsum(M, 0, dtype=np.float64)])
    e = np.clip((t0 + np.arange(n + 1) * ibi) * 50, 0, len(M) - 1)
    i = e.astype(int)
    C = c[i] + (e - i)[:, None] * M[i]
    return (C[1:] - C[:-1]) / np.maximum(e[1:] - e[:-1], 1e-6)[:, None]


def section_votes(X, bars=4, top=20):
    """votes per beat of a 16-beat block for the beats where the music changes for good: the pattern of the 4 bars before
    differs from that of the 4 bars after, and both are steady. Judged separately in 4 parts of the spectrum."""
    n, L = len(X), 4 * bars
    v = np.zeros(16)
    if n < 2 * L + 9:
        return v
    W = np.lib.stride_tricks.sliding_window_view(X, L, axis=0)
    P = W.reshape(W.shape[0], X.shape[1], bars, 4)
    T = np.median(P, 2)
    R = np.abs(P - T[:, :, None]).reshape(P.shape[0], X.shape[1], L)
    w = np.ones(L)
    w[-2:] = .6, .35                                                   # a drum fill just before a change is normal
    k = np.arange(L, n - L + 1)
    for g in GROUPS:
        old = (R[:, g] * w).sum(2).mean(1) / w.sum()
        new = R[:, g].mean((1, 2))
        c = np.abs(T[k][:, g] - T[k - L][:, g]).mean((1, 2))
        e = np.zeros(n)
        e[k] = c / (.12 + old[k - L] + new[k]) * np.minimum(1, c / .25)
        pk = [i for i in range(4, n - 4) if e[i] > .6 and e[i] == e[max(0, i - 3):i + 4].max()]
        for i in sorted(pk, key=lambda i: -e[i])[:top]:
            s = min(e[i], 4.)
            v[i % 16] += s
            v[(i - 1) % 16] += .35 * s                                  # sounds that stop often ring on through the "1"
    return v


def bar_evidence(L, X, t0, ibi, starts):
    """share of each source for beat 0, 1, 2 and 3 being the "1" """
    n = len(X)
    f = np.clip(np.round((t0 + np.arange(n) * ibi) * 50).astype(int), 2, L.n - 3)
    p = 1 / (1 + np.exp(-np.max([L.down[f + j] for j in range(-2, 3)], 0)))
    h = L.have[f]
    k = np.arange(n) % 4
    net = np.array([p[h & (k == q)].mean() if (h & (k == q)).any() else 0. for q in range(4)])
    net = net / max(net.sum(), .15)
    v = section_votes(X)
    s = np.array([v[q::4].max() for q in range(4)])
    sec = s / max(s.sum(), 3.)
    st = np.zeros(4)
    for a in starts:                                                   # each level at which the sound starts on a beat
        b = (a - t0) / ibi
        if abs(b - round(b)) * ibi < .02:
            st[int(round(b)) % 4] += 1 / len(starts)
    return net, sec, st


def find_grid(y, listener=None, every=3000):
    """The grid of a track, or None if no steady beat was found."""
    if len(y) < 10 * SR:
        return None
    on = onsets(y)
    L = listener or Listener(y)
    s0 = music_start(y)
    for st in sorted(set(range(0, max(1, L.n - B.FR), every)) | {int(s0 * 50) - 25, L.n - B.FR}):
        L.listen(st)
    g = rough_grid(on, L)
    for off in (every // 2, every // 4, every * 3 // 4):                 # unsure of the tempo: listen to more of it
        if g is not None and g[2] > .6 and g[3] < .5:
            break
        for st in range(off, L.n - B.FR, every):
            L.listen(st)
        g = rough_grid(on, L)
    if g is None:
        return None
    t0, ibi, z, rival = g
    half, odd = half_time(L, t0, ibi)
    if half and 30 / ibi >= SLOW:
        t0, ibi = t0 + odd * ibi, 2 * ibi
    elif 60 / ibi < SLOW:                                               # 70 -> 140: DJs count these at the double
        ibi /= 2
    t0, ibi, off, w = fine_fit(on, t0, ibi)
    t0 += attack(on, t0, ibi)
    bpm = 60 / ibi
    if abs(bpm - round(bpm)) < SNAP:                                    # keep the middle of the track where it is
        mid = round((len(y) / SR / 2 - t0) / ibi)
        t0 += mid * (ibi - 60 / round(bpm))
        ibi = 60 / round(bpm)
        bpm = float(round(bpm))
    t0 -= np.floor((t0 + .012) / ibi) * ibi                              # beat 0 = first beat of the file
    X = beat_levels(y, max(t0, 0), ibi)
    starts = [sound_start(y, d) for d in (-50, -40, -30, -20)]
    net, sec, st = bar_evidence(L, X, t0, ibi, starts)
    other = W_SEC * sec + W_START * st
    if np.argmax(net) != np.argmax(other) or np.ptp(np.sort(W_NET * net + other)[-2:]) < CLEAR:
        for st0 in range(0, L.n, B.FR - 2 * B.BORDER):                  # the sources disagree: listen to all of it
            L.listen(st0 - B.BORDER, .97)
        net, sec, st = bar_evidence(L, X, t0, ibi, starts)
    score = W_NET * net + W_SEC * sec + W_START * st
    one = int(np.argmax(score))
    o = np.sort(score)
    m = np.ceil((s0 - EARLY * ibi - (t0 + one * ibi)) / (4 * ibi))      # the first bar whose first beat has sound in it
    first = t0 + one * ibi + max(0, m) * 4 * ibi
    margin = float(o[-1] - o[-2])
    heard = on_grid(L, t0, ibi)
    steady = len(off) > 0 and bool(np.mean((np.abs(off) < .006) & (w > .08)) >= .4)
    away = off_tempo(L, ibi)
    sure = steady and margin >= CLEAR and heard >= HEARD and away < AWAY
    return dict(first=float(first), bpm=float(bpm), sure=sure, steady=steady, one=one,
                beat0=float(t0), start=s0, margin=margin, fit=z, on_grid=heard, away=away, rival=rival,
                spread=float(np.median(np.abs(off))) if len(off) else None, score=score.round(3).tolist(),
                net=net.round(3).tolist(), sections=sec.round(3).tolist(), sound=st.round(3).tolist(), slices=L.slices,
                offsets=off, weights=w)
