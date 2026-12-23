"""Trial version of the grid detector's output with tempo changes. Not part of the app or of pipeline/grid.py.

    find_points(y) -> [dict(time, bpm, sure), ...] in time order; bpm None = anomalous, no grid until the next point

Martynas's rule (23 Dec 2026): a change goes on the first "1" where the new grid is sure; the stretch before it is anomalous.

1. The network listens to the whole track. Stretches where its beats keep one tempo for 14 s or more give the candidate tempos.
2. Each second is given to the candidate whose grid the hits around it keep, or to none. Changing costs something, so short
   doubts don't count. A tempo that only the network hears (120 as 180) loses, because the hits keep the other one.
3. Each stretch of one tempo gets its own exact grid, fitted as in grid.py, and its own "1" from the network's downbeats.
4. Between two grids every hit votes for or against each. The old grid ends at the first beat after its last good hits, the
   new one starts at the first "1" from which the hits keep it."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'pipeline'))
import beatthis as B                                                                      # noqa: E402
import grid as G                                                                          # noqa: E402

F = G.FPS
SPAN, HOP = 8., 1.            # s: window for step 2
SAME = .025                   # tempos closer than this are the same candidate
LEAST = 12.                   # s: a shorter stretch of a tempo is not a change
NONE = .13                    # hits must keep a grid at least this well, or the window has none
CLEAR_HEARD, CLEAR_LOCKED = .6, .5      # a stretch of tempo counts if this much of the network's beats and of its 4-16 beat pieces fit
SWITCH = .5                   # cost of a change in step 2


class Heard:
    """whole-track network output, or a part of it"""
    def __init__(s, beat, down):
        s.beat, s.down, s.n, s.have = beat, down, len(beat), np.ones(len(beat), bool)

    def part(s, a, b):
        i, j = int(a * 50), int(b * 50)
        return Heard(s.beat[i:j], s.down[i:j])


def listen(y):
    L = G.Listener(y)
    for st in range(0, L.n, B.FR - 2 * B.BORDER):
        L.listen(st - B.BORDER, .97)
    return Heard(L.beat, L.down)


def candidates(L):
    """tempos the network's beats keep for 14 s or more, as (bpm, seconds heard)"""
    t, w = G._peaks(L.beat)
    t = t[w > .3]
    runs, cur = [], []
    for a in np.arange(0, L.n / 50 - 8 + .1, 2):
        x = t[(t >= a) & (t < a + 8)]
        if len(x) < 8:
            continue
        d = np.diff(x)
        ok = np.abs(d - np.median(d)) < .03
        if ok.mean() < .8:
            continue
        v = 60 / d[ok].mean()
        if cur and abs(v / np.median([q[1] for q in cur]) - 1) < .02 and a - cur[-1][0] <= 12:
            cur.append((a, v))
        else:
            runs.append(cur)
            cur = [(a, v)]
    runs.append(cur)
    out = []
    for r in sorted((r for r in runs if r and r[-1][0] + 8 - r[0][0] >= 14), key=len, reverse=True):
        v = float(np.median([q[1] for q in r]))
        if 60 <= v <= 215 and all(abs(np.log(v / u[0])) > SAME for u in out):
            out.append([v, 0.])
        for u in out:
            u[1] += (r[-1][0] + 8 - r[0][0]) * (abs(np.log(v / u[0])) <= SAME)
    return out


def hits_of(on):
    """(time, strength) of the clear onsets"""
    h = on / np.percentile(on, 95)
    m = 27                                                                                # +-40 ms
    pad = np.pad(h, m)
    top = np.lib.stride_tricks.sliding_window_view(pad, 2 * m + 1).max(1)
    i = np.where((h >= top) & (h > .6))[0]
    return i / F, np.minimum(h[i] - .3, 1.5)


def keep(t, w, bpm, wide=.006):
    """how well hits keep one unbroken grid of quarter, half or whole beats at about this tempo (0-1), and the exact tempo"""
    if len(t) < 8:
        return 0., bpm
    best = 0., bpm
    for d in (1, 2, 4):
        n = int(np.ceil(2 * wide * bpm / 60 * d * (t[-1] - t[0]) * 5)) | 1                  # fine enough not to miss the peak
        f = np.linspace(1 - wide, 1 + wide, max(n, 13)) * bpm / 60 * d
        s = np.abs(np.exp(2j * np.pi * f[:, None] * t[None]) @ w) / w.sum()
        j = int(np.argmax(s))
        if s[j] > best[0]:
            best = float(s[j]), f[j] * 60 / d
    return best


def refine(t, w, bpm):
    """exact tempo from the windows that keep it best; chance alone gives about 1/sqrt(hits), so longer windows count more"""
    r = []
    for T in (20, 40):
        for a in np.arange(0, max(t[-1] - T, 1), T / 4):
            m = (t >= a) & (t < a + T)
            k, v = keep(t[m], w[m], bpm, .012)
            r.append((k * np.sqrt(m.sum()), v))
    r = sorted(r, reverse=True)[:5]
    return float(np.median([q[1] for q in r]))


def label(t, w, dur, C):
    """step 2: the candidate (or -1) of every second"""
    at = np.arange(0, dur - SPAN, HOP)
    P = np.array([[NONE] + [keep(t[m], w[m], c)[0] for c in C] for a in at for m in [(t >= a) & (t < a + SPAN)]])
    n, k = P.shape
    S, back = P[0].copy(), np.zeros((n, k), int)
    for i in range(1, n):
        j = int(np.argmax(S))
        stay = S >= S[j] - SWITCH
        back[i] = np.where(stay, np.arange(k), j)
        S = np.where(stay, S, S[j] - SWITCH) + P[i]
    q = [int(np.argmax(S))]
    for i in range(n - 1, 0, -1):
        q.append(int(back[i][q[-1]]))
    return at + SPAN / 2, np.array(q[::-1]) - 1, P


def unbroken(tb, wb, a, b, bpm):
    """cuts a stretch of one tempo where its beats jump sideways for good (an edit): [(from, to), ...]"""
    half = 30 / bpm
    P = []                                                                                # where the beats sit in half a beat, every 2 s
    for u in np.arange(a, max(b - 10, a) + .1, 2):
        m = (tb >= u) & (tb < u + 10)
        z = np.exp(2j * np.pi * tb[m] / half) @ wb[m] / max(wb[m].sum(), 1e-9)
        if abs(z) > .85 and m.sum() > 6:
            P.append((u, np.angle(z) / (2 * np.pi)))
    away = lambda x, y: abs((x - y + .5) % 1 - .5) * half
    parts = []
    for u, x in P:
        if parts and away(x, parts[-1][2]) < .05:
            parts[-1][1], parts[-1][2] = u + 10, x                                        # follows a slow slide
        elif parts and u + 10 - parts[-1][1] < 4:
            continue                                                                      # still partly over the cut
        else:
            parts.append([u, u + 10, x])
    parts = [q for q in parts if q[1] - q[0] >= LEAST]
    if len(parts) < 2:
        return [(a, b)]
    out = [list(parts[0])]
    for q in parts[1:]:
        if away(q[2], out[-1][2]) < .05:
            out[-1][1] = q[1]
        else:
            out.append(list(q))
    out[0][0], out[-1][1] = a, b
    return [(q[0], q[1]) for q in out]


def fit(on, L, th, wh, a, b, bpm):
    """the exact grid of one stretch: time of a "1", seconds per beat, and how sure"""
    e, l = on[int(a * F):int(b * F)], L.part(a, b)
    a1, a2 = int(a * F) / F, int(a * 50) / 50
    t, w = G._peaks(l.beat)
    t = t + a2 - a1
    m = (th >= a) & (th < b)
    ibi = 60 / keep(th[m], wh[m], bpm, .006)[1]
    x = np.exp(2j * np.pi * (t / ibi - np.arange(0, 1, .01)[:, None]))                     # as rough_grid
    t0 = int(np.argmax(np.exp(40 * (x.real - 1)) @ w)) * .01 * ibi
    beats = (b - a) / ibi
    t0, ibi, off, ww = G.fine_fit(e, t0, ibi, chunk=int(np.clip(beats // 6, 4, 16)))
    t0 += G.attack(e, t0, ibi)
    i2 = 60 / round(60 / ibi)                                                             # a whole number, if the hits keep it about as well
    k1, k2 = (abs(np.exp(8j * np.pi * th[m] / i) @ wh[m]) for i in (ibi, i2))
    if abs(60 / ibi - 60 / i2) < .1 and k2 > .9 * k1:
        t0 += round((b - a) / 2 / ibi) * (ibi - i2)
        ibi = i2
    t0 -= np.floor(t0 / ibi) * ibi
    f = np.clip(np.round((t0 + a1 - a2 + np.arange(int((b - a - t0) / ibi)) * ibi) * 50).astype(int), 2, l.n - 3)
    p = 1 / (1 + np.exp(-np.max([l.down[f + j] for j in range(-2, 3)], 0)))
    net = np.array([p[q::4].mean() for q in range(4)])
    one = int(np.argmax(net))
    o = np.sort(net) / max(net.sum(), .15)
    x = np.abs((t - t0) / ibi * 2 - np.round((t - t0) / ibi * 2)) < .24                   # beats at double speed are fine
    locked = float(np.mean((np.abs(off) < .008) & (ww > .05))) if len(off) else 0.
    return dict(t0=a1 + t0 + one * ibi, ibi=ibi, margin=float(o[-1] - o[-2]), heard=float(w[x].sum() / max(w.sum(), 1e-9)), locked=locked)


def votes(t, w, g):
    """per hit: for (+) or against (-) this grid, on the division of the beat that the stretch keeps best"""
    m = (t >= g['a']) & (t < g['b'])
    x = {d: np.cos(2 * np.pi * (t[m] - g['t0'] + G.LATE) / g['ibi'] * d) @ w[m] for d in (1, 2, 4)}
    d = max(d for d in x if x[d] >= .6 * max(x.values()))
    c = np.cos(2 * np.pi * (t - g['t0'] + G.LATE) / g['ibi'] * d)
    return w * (c - (c[m] @ w[m]) / w[m].sum() / 2)                                       # halfway between its own average and chance (0)


def find_points(y, L=None, on=None, debug=None):
    dur = len(y) / G.SR
    on = G.onsets(y) if on is None else on
    L = L or listen(y)
    t, w = hits_of(on)
    C = candidates(L)
    main = max(C, key=lambda c: c[1])[0] if C else None
    V = []
    for v, _ in C:
        v = min((v * m for m in (.5, 1, 2)), key=lambda q: abs(np.log(q / main)))          # one octave for the whole track
        v = refine(t, w, v)
        if all(abs(np.log(v / u)) > SAME for u in V):
            V.append(v)
    runs = []
    if len(V) > 1:
        at, q, P = label(t, w, dur, V)
        i = 0
        while i < len(q):
            j = i
            while j < len(q) and q[j] == q[i]:
                j += 1
            if q[i] >= 0 and (j - i) * HOP >= LEAST - SPAN / 2:
                runs.append([q[i], max(0, at[i] - 2 if i else 0), min(dur, at[j - 1] + 2 if j < len(q) else dur)])
            i = j
        if debug is not None:
            debug.update(V=V, runs=[list(r) for r in runs], q=''.join('.' if k < 0 else 'ABCDEFGH'[k] for k in q))
        m = []
        for r in runs:                                                                    # the same tempo again: one stretch
            if m and m[-1][0] == r[0]:
                m[-1][2] = r[2]
            else:
                m.append(r)
        runs = m
    if not runs and V:
        runs = [[0, 0., dur]]
    tb, wb = G._peaks(L.beat)
    tb, wb = tb[wb > .3], wb[wb > .3]
    gs = []
    for k, a, b in [(k, *q) for k, a, b in runs for q in unbroken(tb, wb, a, b, V[k])]:
        g = fit(on, L, t, w, a, b, V[k])
        g.update(a=a, b=b, k=k)
        o = next((h for h in gs if h['k'] == k), None)                                    # a tempo that comes back is the same tempo,
        if o and o['ibi'] != g['ibi']:                                                    # unless the hits say otherwise
            m = (t >= a) & (t < b)
            z = [np.exp(2j * np.pi * t[m] / q['ibi']) @ w[m] for q in (o, g)]
            z4 = [abs(np.exp(8j * np.pi * t[m] / q['ibi']) @ w[m]) for q in (o, g)]
            if abs(o['ibi'] / g['ibi'] - 1) < .006 and max(abs(z[0]) / abs(z[1]), z4[0] / z4[1]) > .8:
                c = (a + b) / 2
                g['t0'] += round((c - g['t0']) / g['ibi'] / 4) * 4 * (g['ibi'] - o['ibi'])
                g['ibi'] = o['ibi']
        if g['locked'] >= CLEAR_LOCKED and (g['heard'] >= CLEAR_HEARD or g['margin'] >= G.CLEAR):                     # else not clear enough to be a change
            gs.append(g)
        if debug is not None:
            debug.setdefault('all', []).append(g)
    m = []
    for g in gs:                                                                          # the same grid on both sides of a doubt: one stretch
        if m and m[-1]['k'] == g['k']:
            x = (g['t0'] - m[-1]['t0']) / m[-1]['ibi']
            if abs(x - round(x)) * g['ibi'] < .04 and (round(x) % 4 == 0 or g['margin'] < G.CLEAR):
                m[-1]['b'] = g['b']
                continue
        m.append(g)
    gs = m
    if len(gs) < 2:                                                                       # no change: the module as it is
        g = G.find_grid(y, None)
        return [dict(time=round(g['first'], 3), bpm=round(g['bpm'], 3), sure=bool(g['sure']))] if g else []
    ends, starts = [], [None]
    if gs[0]['a'] > LEAST:                                                                # no grid at first
        g = gs[0]
        m = t < (g['a'] + g['b']) / 2
        s = t[m][int(np.argmax(np.cumsum(votes(t, w, g)[m][::-1])[::-1]))]
        starts[0] = g['t0'] + np.ceil((s - g['t0'] - .025) / (4 * g['ibi'])) * 4 * g['ibi']
    for A, C_ in zip(gs, gs[1:]):
        lo, hi = (A['a'] + A['b']) / 2, (C_['a'] + C_['b']) / 2
        m = (t >= lo) & (t < hi)
        h = t[m]
        pa, pc = votes(t, w, A), votes(t, w, C_)
        va, vc = np.cumsum(pa[m]), np.cumsum(pc[m][::-1])[::-1]
        e, s = h[int(np.argmax(va))], h[int(np.argmax(vc))]
        if s < e:                                                                         # both fit for a moment: best single cut
            j = int(np.argmax(va + np.append(vc[1:], 0)))
            e, s = h[j], h[min(j + 1, len(h) - 1)]
        def total(p, a, b):
            return p[(t >= a - .025) & (t < b - .025)].sum()

        bar = 4 * C_['ibi']
        T = C_['t0'] + np.ceil((s - C_['t0'] - .025) / bar) * bar
        while T - bar > lo and total(pc, T - bar, T) > max(0, total(pa, T - bar, T)):         # a bar earlier still fits
            T -= bar
        E = A['t0'] + np.ceil((min(e, T) - A['t0'] - .025) / A['ibi']) * A['ibi']
        while E > T + .03:
            E -= A['ibi']
        n = 1                                                                             # on while the next 1 to 8 beats fit on the whole
        while n <= 8 and E + n * A['ibi'] <= T + .03:                                     # beats without hits count as kept
            E, n = (E + n * A['ibi'], 1) if total(pa, E, E + n * A['ibi']) >= 0 else (E, n + 1)
        ends.append(E)
        starts.append(T)
    out = []
    s0 = G.music_start(y)
    if starts[0] is not None:
        out.append(dict(time=0., bpm=None, sure=False))
    for i, g in enumerate(gs):
        bar = 4 * g['ibi']
        s = starts[i] if starts[i] is not None else g['t0'] + np.ceil((max(s0 - G.EARLY * g['ibi'], -.012) - g['t0']) / bar) * bar
        sure = g['margin'] >= G.CLEAR
        out.append(dict(time=round(float(s), 3), bpm=round(float(60 / g['ibi']), 3), sure=bool(sure)))
        if i < len(ends) and starts[i + 1] - ends[i] > .03:
            out.append(dict(time=round(float(min(ends[i], starts[i + 1])), 3), bpm=None, sure=False))
    if debug is not None:
        debug.update(gs=gs)
    return out


if __name__ == '__main__':
    import json
    import librosa
    import soundfile as sf
    for p in sys.argv[1:]:
        y, sr = sf.read(p, dtype='float32', always_2d=True)
        y = y.mean(1)
        if sr != G.SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=G.SR, res_type='soxr_hq')
        print(p, json.dumps(find_points(y[:G.SR * 600])))
