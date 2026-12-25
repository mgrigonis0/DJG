"""Round 2 of the trial detector (points.py has round 1 and the shared parts).

    find_points(y) -> [dict(time, bpm, sure), ...]; bpm None = anomalous

1. The network listens to the whole track. Every 12 s stretch where its beats lie on a line gives a grid; each grid grows as far
   as the beats follow it, and is then fitted exactly to the hits.
2. One path through the track: every half second belongs to a grid (with one of its four beats as the "1") or to none. A grid
   earns by beats, downbeats and hits that keep it and pays for those that don't. A change costs, so a messy passage does not
   end a grid that comes back, and a grid is left only when the beats contradict it.
3. A BPM that is a simple ratio of the one before (3:4, 2:3, 4:5, 8:9) must also show that the hits stop keeping the old grid.
4. A new grid at the same BPM counts only if hits and beats both move off the old sixteenths. A cut by whole or half beats is
   therefore missed: on real tracks that is nearly always the network hearing the beat elsewhere, not a cut.
5. Tempos less than 3% apart, or that never settle, are drift: one grid, not sure.
6. The change is put on the first "1" from which beats and hits keep the new grid."""
import numpy as np

import points as P
from points import G, Heard, hits_of, keep, listen

STEP = .5                     # s per frame of the path
WIN = 12.                     # s
NEAR = .035                   # s: a beat this close is on the grid
# costs and limits, set on the dev half of the tests (joins.py, bench.py)
C = dict(change=12., none=8., one=10., shift=25., ratio=1.,                               # leaving a grid for: another, none, another "1", the same hits
         w_down=.5, w_hit=.5, floor=.05,                                                  # what downbeats and hits earn next to beats; what "none" earns
         clear=.5, slow=70., fast=188., many=24, solid=14., cover=.5, strong=.25, plain=.5, least=10.,          # candidates, BPM range, shortest stretch (s)
         drift=.03, same=.02, r_new=.2, r_old=.6, locked=.08,                             # when a new stretch is believed
         early=-NEAR, h_beat=.6, h_hit=.7,                                                 # a fit this far after the beats is wrong; when a middle is anomalous
         s_gain=.8, s_hit=.05, s_tone=.1, s_like=.7, s_down=.5,                           # when a bar pattern that comes back shifted is a cut
         look=25., gap=8., first=-2., idle=.6, v_down=.5, v_beat=.25, v_hit=.5, half=.5)  # votes on where the change sits


def single(tb, wb):
    """the network often marks one beat twice, some 60 ms apart: keep the stronger"""
    ok = np.ones(len(tb), bool)
    for i in range(1, len(tb)):
        j = i - 1
        while j >= 0 and not ok[j]:
            j -= 1
        if j >= 0 and tb[i] - tb[j] < .09:
            ok[i if wb[i] <= wb[j] else j] = False
    return tb[ok], wb[ok]


def lines(tb, wb, dur, c):
    """grids the beats follow: (from, to, time of a beat, seconds per beat)"""
    out = []
    F1 = np.arange(1.05, 6.2, .01)
    for a in np.arange(0, max(dur - WIN, 0) + .1, 3.):
        m = (tb >= a) & (tb < a + WIN)
        if m.sum() < 8:
            continue
        x, w = tb[m] - a, wb[m]
        z = np.exp(2j * np.pi * F1[:, None] * x) @ w / w.sum()
        s = np.abs(z)
        top = np.where((s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:]) & (s[1:-1] > c['clear']))[0] + 1
        for j in top[np.argsort(-s[top])][:3]:
            f = F1[j]
            p = np.angle(z[j]) / (2 * np.pi) / f
            if f * 60 < c['slow']:
                qs = [(p, .5 / f)]
            elif f * 60 < c['fast']:
                qs = [(p, 1 / f)]
            else:
                qs = [(p, 2 / f), (p + 1 / f, 2 / f)]                                     # half beats: either half may be the beat
            for t0, ib in qs:
                out.append(grow(tb, wb, a, a + WIN, a + t0, ib, dur))
    keepers = []
    for q in sorted((q for q in out if q), key=lambda q: -q[4]):
        if not any(same(q, p) for p in keepers):
            keepers.append(q)
    return [q[:4] for q in keepers[:c['many']]]


def grow(tb, wb, lo, hi, t0, ib, dur):
    """follows the beats in both directions, 3 s at a time, refitting"""
    def fits(m):
        r = (tb[m] - t0) / ib
        on, half = np.abs(r - np.round(r)) * ib < NEAR, np.abs(r - np.floor(r) - .5) * ib < NEAR
        return on, half, wb[m][on].sum() > .4 * wb[m].sum() and wb[m][on | half].sum() > .75 * wb[m].sum()
    for i in range(80):
        m = (tb >= lo) & (tb < hi)
        k = np.round((tb[m] - t0) / ib)
        on, half, ok = fits(m)
        if i == 0 and not ok:
            return None
        if on.sum() > 6:
            ib, t0 = np.polyfit(k[on], tb[m][on], 1, w=wb[m][on])
        grown = False
        for u, v in ((lo - 3, lo), (hi, hi + 3)):
            m = (tb >= u) & (tb < v)
            if m.sum() >= 3 and fits(m)[2]:
                lo, hi, grown = min(lo, u), max(hi, v), True
        if not grown:
            break
    m = (tb >= lo) & (tb < hi)
    return max(lo, 0.), min(hi, dur), t0, ib, wb[m][fits(m)[0]].sum() * ib


def same(q, p):
    """q says nothing that p does not say, over q's own stretch"""
    r = [(t - p[2]) / p[3] for t in (q[2] + np.round((x - q[2]) / q[3]) * q[3] for x in (q[0] + 1, q[1] - 1))]
    return abs(p[3] / q[3] - 1) < .02 and all(abs(x - round(x)) * p[3] < .03 for x in r)


def octave(gs, tb):
    """one counting speed for the whole track: that of the longest grid"""
    main = max(gs, key=lambda g: g['b'] - g['a'])['ibi']
    for g in gs:
        for m in (2., .5):
            if abs(np.log(g['ibi'] * m / main)) < abs(np.log(g['ibi'] / main)) - .05:
                g['ibi'] *= m
                break


def ones(g, down, dur):
    """probability of a downbeat at every beat of the grid"""
    n0, n1 = int(np.ceil((0 - g['t0']) / g['ibi'])), int((dur - .1 - g['t0']) / g['ibi'])
    k = np.arange(n0, n1)
    f = np.clip(np.round((g['t0'] + k * g['ibi']) * 50).astype(int), 2, len(down) - 3)
    return k, 1 / (1 + np.exp(-np.max([down[f + j] for j in range(-2, 3)], 0)))


def lag(g, tb, wb, a, b):
    """how late the network hears this grid's beats: up to 60 ms on a kick with a slow bass"""
    m = (tb >= a) & (tb < b)
    x = (tb[m] - g['t0']) / g['ibi']
    x = (x - np.round(x)) * g['ibi']
    x = x[(x > -.03) & (x < .08)]
    x = np.median(x) if len(x) > 8 else 0.
    return float(min(x, .06)) if x > .025 else 0.                                         # less than this is within NEAR anyway


def nudge(x, ib, a, b, t, w):
    """the attack that belongs to a beat heard at x: where the hits agree best, at most 60 ms before it"""
    m = (t >= a) & (t < b)
    at = x - np.arange(-.01, .061, .002)
    return at[int(np.argmax(np.cos(8 * np.pi * (t[m] - at[:, None] + G.LATE) / ib) @ w[m]))]


def broken(A, B, q, d, c):
    """exactly the same tempo before and after a long stretch without a grid, but not in step: true if beats and hits in there speak against both,
    so something else played and the old grid did not go on"""
    a, b = A['to'], B['from']
    if abs(A['ibi'] / B['ibi'] - 1) > .0005 or b - a < c['solid'] or q is not None and np.mean(q[int(a / STEP):int(b / STEP)] == 0) < .8:
        return False
    tb, wb = d['tb'], d['wb']
    def loud(u, v):
        return wb[(tb >= u) & (tb < v)].sum() / (v - u)
    if loud(a, b) < .25 * loud(A['from'], a):
        return False
    m = (tb >= a) & (tb < b)
    for g in (A, B):
        x = (tb[m] - g['t0'] - lag(g, tb, wb, g['from'], g['to'])) / g['ibi']
        if wb[m][np.abs(x - np.round(x)) * g['ibi'] < NEAR].sum() > c['h_beat'] * wb[m].sum():
            return False
        if held(g, {'from': a, 'to': b}, d['t'], d['w']) > c['h_hit'] * held(g, g, d['t'], d['w']):
            return False
    return True


def score(gs, tb, wb, t, w, down, dur):
    """what every grid earns in every frame by beats, by hits, and for each choice of its "1" by downbeats"""
    n = int(dur / STEP) + 1
    e, h, d = np.zeros((n, len(gs))), np.zeros((n, len(gs))), np.zeros((n, 4 * len(gs)))
    k7 = np.ones(7)
    tot = np.convolve(np.bincount((t / STEP).astype(int), w, n)[:n], k7, 'same') + 2.
    for i, g in enumerate(gs):
        ib = g['ibi']
        g['lag'] = lag(g, tb, wb, g['a'], g['b'])
        x = (tb - g['t0'] - g['lag']) / ib
        r = np.abs(x - np.round(x))
        s = np.where(r * ib < NEAR, 1., np.where((.5 - r) * ib < NEAR, 0., -1.))
        e[:, i] = np.clip(np.bincount((tb / STEP).astype(int), wb * s, n)[:n] * ib, -STEP * 1.2, STEP * 1.2)
        z = w * np.cos(8 * np.pi * (t - g['t0'] + G.LATE) / ib)
        h[:, i] = STEP * np.convolve(np.bincount((t / STEP).astype(int), z, n)[:n], k7, 'same') / tot
        k, p = ones(g, down, dur)
        fr = np.clip(((g['t0'] + k * ib) / STEP).astype(int), 0, n - 1)
        for q in range(4):
            d[:, 4 * i + q] = np.bincount(fr, np.where(k % 4 == q, p, -p / 1.5), n)[:n] * ib
    return e, h, d


def path(E, gs, c):
    n, S = E.shape
    grid = np.concatenate([[-1], np.repeat(np.arange(len(gs)), 4)])
    cost = np.full((S, S), c['change'])                                                   # from, to
    cost[0, :] = c['none']
    cost[:, 0] = c['none']
    cost[grid[:, None] == grid[None, :]] = c['one']
    for i, a in enumerate(gs):
        for j, b in enumerate(gs):
            if i != j and ratio(a['ibi'], b['ibi']):
                cost[np.ix_(grid == i, grid == j)] = c['change'] * (1 + c['ratio'])
            elif i != j and abs(a['ibi'] / b['ibi'] - 1) < .004:                          # the hits stay on the same sixteenths: the beat is
                x = (a['t0'] - b['t0']) / a['ibi'] * 4                                    # heard differently rather than cut
                if abs(a['ibi'] / b['ibi'] - 1) < .0005 and abs(x - round(x)) * a['ibi'] / 4 < .012:
                    cost[np.ix_(grid == i, grid == j)] = c['shift']
    np.fill_diagonal(cost, 0)
    s, back = E[0].copy(), np.zeros((n, S), int)
    for f in range(1, n):
        m = s[:, None] - cost
        back[f] = np.argmax(m, 0)
        s = m[back[f], np.arange(S)] + E[f]
    q = [int(np.argmax(s))]
    for f in range(n - 1, 0, -1):
        q.append(int(back[f][q[-1]]))
    return np.array(q[::-1])


def ratio(a, b, tol=.004):
    r = max(a, b) / min(a, b)
    return any(abs(r / x - 1) < tol for x in (4 / 3, 3 / 2, 5 / 4, 9 / 8))


def held(g, s, t, w):
    """how well the hits of stretch s keep g's grid, at the best division of the beat (threes too: 3 x 128 = 4 x 96)"""
    m = (t >= s['from']) & (t < s['to'])
    return max(np.cos(2 * np.pi * d * (t[m] - g['t0'] + G.LATE) / g['ibi']) @ w[m]
               for d in ((1, 2, 3, 4) if g['ibi'] < .6 else (1, 2, 3, 4, 6, 8))) / max(w[m].sum(), 1e-9)


def old_goes_on(A, B, t, w, c):
    """B's BPM is a simple ratio of A's, and the hits don't clearly say that it changed"""
    return held(B, B, t, w) < c['r_new'] or held(A, B, t, w) > c['r_old'] * held(B, B, t, w)


def jump(A, B, t, w, tb, wb):
    """same tempo, but the hits leave A's sixteenths for B's, and the beats move as far: a cut, not a swung passage"""
    def c(g, s):
        m = (t >= s['from']) & (t < s['to'])
        return np.cos(8 * np.pi * (t[m] - g['t0'] + G.LATE) / g['ibi']) @ w[m] / max(w[m].sum(), 1e-9)
    def side(s):                                                                          # where the beats sit in half a beat of A
        m = (tb >= s['from']) & (tb < s['to'])
        return np.angle(np.exp(4j * np.pi * (tb[m] - A['t0']) / A['ibi']) @ wb[m]) / (4 * np.pi) * A['ibi']
    q = A['ibi'] / 4
    x = B['t0'] + round((B['from'] - B['t0']) / B['ibi']) * B['ibi'] - A['t0']
    if abs((side(B) - side(A) - x + q / 2) % q - q / 2) > min(.012, .5 * abs((x + q / 2) % q - q / 2)):
        return False
    return min(c(A, A), c(B, B)) > .25 and c(A, B) < .4 * c(B, B) and c(B, A) < .4 * c(A, A)


def fill(seg, tempos, d, c):
    """stretches the beats give no grid, but whose hits plainly keep a tempo known from elsewhere in the track"""
    t, w, dur, out = d['t'], d['w'], d['dur'], []
    ends = [0.] + [x for s in seg for x in (s['from'], s['to'])] + [dur]
    for a, b in zip(ends[::2], ends[1::2]):
        out += [s for s in seg if s['to'] == a]
        if b - a < c['solid']:
            continue
        at = np.arange(a, b - 8 + .1, 2)
        W = [(t >= u) & (t < u + 8) for u in at]
        best = None
        for bpm in tempos:                                                                # the longest run of 8 s windows that keep it
            k = np.array([keep(t[m], w[m], bpm, .004)[0] if m.sum() > 12 else 0. for m in W]) > c['plain']
            i = 0
            while i < len(k):
                j = i
                while j < len(k) and k[j]:
                    j += 1
                if j > i and at[j - 1] + 8 - at[i] >= c['solid'] and (best is None or j - i > best[0]):
                    best = j - i, at[i], at[j - 1] + 8, bpm
                i = j + 1
        if best:
            _, u, v, bpm = best
            v = min(v, dur - .1)
            g = P.fit(d['on'], Heard(d['beat'], d['down']), t, w, u, v, bpm)
            g.update({'from': float(u), 'to': float(v), 'st': -1 - len(out)})
            m = (t >= u) & (t < v)
            if np.cos(8 * np.pi * (t[m] - g['t0'] + G.LATE) / g['ibi']) @ w[m] / w[m].sum() > c['plain']:
                out.append(g)
    return out + [s for s in seg if s['to'] == dur and s not in out]


EDGES = np.array([30, 80, 130, 200, 300, 450, 700, 1100, 1700, 2600, 4000, 6500, 10500])
HOP, FOLD = 220, 96                                                                      # samples per frame, places in a bar


def bands(y):
    """12 bands, 100 times a second: rises (first 12) and levels"""
    out = []
    win = np.hanning(1025)[:-1].astype(np.float32)
    f = np.fft.rfftfreq(1024, 1 / G.SR)
    cut = np.searchsorted(f, EDGES)
    y = np.pad(y, 512)
    n = (len(y) - 1024) // HOP + 1
    for i in range(0, n, 4096):                                                           # in pieces, to spare memory
        at = np.arange(i, min(i + 4096, n))[:, None] * HOP + np.arange(1024)
        P = np.abs(np.fft.rfft(y[at] * win, axis=1)) ** 2 / 65536
        out.append(np.log(np.add.reduceat(P, cut, 1)[:, :12] * 1e4 + 1e-3))
    B = np.concatenate(out).T
    F = np.zeros_like(B)
    F[:, 1:-1] = np.maximum(B[:, 2:] - B[:, :-2], 0)
    return np.vstack([F, B]).astype(np.float16)


def folded(d, g, a, b):
    """the bars of g between a and b, each cut into FOLD places: bands and downbeats"""
    bar = 4 * g['ibi']
    t0 = g['t0'] + np.ceil((a - g['t0']) / bar - .02) * bar
    n = int((b - t0) / bar)
    if n < 12:
        return None
    x = t0 + np.arange(n * FOLD) * bar / FOLD
    X = np.array([np.interp(x, np.arange(d['bands'].shape[1]) * HOP / G.SR, v) for v in d['bands'].astype(np.float32)])
    X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)
    p = np.interp(x, np.arange(len(d['down'])) / 50, 1 / (1 + np.exp(-d['down'])))
    return np.vstack([X, p]).reshape(25, n, FOLD), t0, bar


def alike(A, B):
    """how much pattern B looks like A, for every shift of B"""
    A, B = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    z = np.fft.irfft(np.conj(np.fft.rfft(A, axis=1)) * np.fft.rfft(B, axis=1), FOLD, axis=1).sum(0)
    return z / np.sqrt((A ** 2).sum() * (B ** 2).sum() + 1e-9)


def shifted(d, g, a, b, c):
    """a cut inside a stretch with one BPM: the bar pattern (rises, levels and downbeats alike) goes on, but at another place in the bar.
    A beat merely heard elsewhere does not move the pattern, and drift moves it bit by bit. -> (time of the cut, shift in s)"""
    z = folded(d, g, a, b)
    if z is None:
        return None
    X, t0, bar = z
    n = X.shape[1]
    parts = [slice(0, 12), slice(12, 24), slice(24, 25)]
    near = np.abs((np.arange(FOLD) + FOLD // 2) % FOLD - FOLD // 2) <= 2
    best = None
    for T in range(4, n - 4):
        A, B = X[:, max(0, T - 16):T].mean(1), X[:, T + 1:T + 17].mean(1)
        s = np.array([alike(A[p], B[p]) for p in parts])
        gain = s - s[:, near].max(1, keepdims=True)
        tot = np.where(near, -9, gain.sum(0))
        j = int(np.argmax(tot))
        if best is None or tot[j] > best[0]:
            best = tot[j], T, j, gain[:, j], s[:, j]
    tot, T, j, gain, s = best
    if tot < c['s_gain'] or gain[0] < c['s_hit'] or gain[1] < c['s_tone'] or gain[2] < c['s_down'] or min(s[0], s[1]) < c['s_like']:
        return None
    for P in (X[:24, max(0, T - 16):T], X[:24, T + 1:T + 17]):                            # both sides keep still: not drift
        h = P.shape[1] // 2
        q = alike(P[:, :h].mean(1), P[:, h:].mean(1))
        if abs(int(np.argmax(np.r_[q[-12:], q[:13]])) - 12) > 1:
            return None
    A, B = X[:, max(0, T - 16):T].mean(1), X[:, T + 1:T + 17].mean(1)
    u, v = max(0, T - 3), min(n, T + 4)                                                   # where the one pattern takes over from the other
    Y = X[:24, u:v].reshape(24, -1)
    e = ((Y - np.tile(B[:24], v - u)) ** 2 - (Y - np.tile(A[:24], v - u)) ** 2).sum(0)     # > 0: the old one fits better
    cut = t0 + u * bar + int(np.argmax(np.concatenate([[0], np.cumsum(e)]))) * bar / FOLD
    return cut, j * bar / FOLD


def recut(g, d, c):
    """g, split wherever the bar pattern jumps"""
    a, b = max(g['from'], d['start']), g['to']
    z = shifted(d, g, a, b, c)
    if z is None:
        return [g]
    cut, shift = z
    P2 = [dict(g, to=cut), dict(g, t0=g['t0'] + shift, cut=cut)]
    P2[1]['from'] = cut
    q, on = np.zeros((2, 4)), np.zeros(2)
    for s in P2:
        u, v = max(s['from'], a) + .5, s['to'] - .5
        f = P.fit(d['on'], Heard(d['beat'], d['down']), d['t'], d['w'], u, min(v, d['dur'] - .1), 60 / s['ibi'])
        x = s['t0'] + round(((u + v) / 2 - s['t0']) / s['ibi']) * s['ibi']                # the same beat in the exact fit
        y = f['t0'] + round((x - f['t0']) / f['ibi']) * f['ibi']
        if abs(f['ibi'] / s['ibi'] - 1) < .002 and abs(x - y) < .04:
            k = round((x - s['t0']) / s['ibi'])
            s.update(t0=y - k * f['ibi'], ibi=f['ibi'])
        for h in (0, 1):                                                                  # the whole-track grid may sit between the beats
            z = dict(s, t0=s['t0'] + h * s['ibi'] / 2)
            k, p = ones(z, d['down'], d['dur'])
            m = (z['t0'] + k * z['ibi'] >= u) & (z['t0'] + k * z['ibi'] < v)
            q[h] += [p[m & (k % 4 == j)].sum() for j in range(4)]
            on[h] += ones(z, d['beat'], d['dur'])[1][m].sum()
    h = int(on[1] > on[0])
    for s in P2:                                                                          # the "1" is at the same place in the pattern on both sides
        s['t0'] += (int(np.argmax(q[h])) + h / 2) * s['ibi']
    return [y for s in P2 for y in recut(s, d, c)]


def border(A, B, ev, c):
    """the beat where A stops fitting and the first "1" where B fits: every beat and hit votes on both, over the "1"s of B"""
    lo, hi = max(A['from'], A.get('start', 0) + 4 * A['ibi'], A['to'] - c['look']), min(B['to'], B['from'] + c['look'])
    bar = 4 * B['ibi']
    Ts = B['t0'] + np.arange(np.ceil((lo - B['t0']) / bar), np.floor((hi - B['t0']) / bar) + 1) * bar
    t, va = ev(A)
    _, vb = ev(B)
    if not len(Ts):
        T = B['t0'] + np.ceil((B['from'] - B['t0']) / bar) * bar
        return T, T
    m = (t >= lo) & (t < hi)
    t, va, vb = t[m], va[m], vb[m]
    ca, cb = np.concatenate([[0], np.cumsum(va)]), np.concatenate([np.cumsum(vb[::-1])[::-1], [0]])
    i = np.searchsorted(t, Ts - .03)
    ca = ca - c['idle'] * (np.concatenate([[lo], t]) - lo) / A['ibi'] / 4                 # a bar that nothing speaks for costs a little
    cb = cb - c['idle'] * (hi - np.concatenate([t, [hi]])) / B['ibi'] / 4
    best = np.maximum.accumulate(ca)
    s = np.maximum(best[i] - c['gap'], ca[i]) + cb[i]
    raw = np.concatenate([[0], np.cumsum(vb)])                                            # sure from its first bar on
    k1, k2 = (np.searchsorted(t, Ts + n * bar - .03) for n in (1, 2))
    ok = (raw[k1] - raw[i] > c['first']) & (raw[k2] - raw[i] > c['first'])
    s = np.where(ok, s, s - 1e3)
    j = i[int(np.argmax(s))]
    T = Ts[int(np.argmax(s))]
    if ca[j] >= best[j] - c['gap']:                                                       # A fits up to the change
        return T, T
    e = int(np.argmax(ca[:j + 1]))
    e = t[e - 1] if e else lo
    return min(T, A['t0'] + np.ceil((e - A['t0'] + .03) / A['ibi']) * A['ibi']), T


def find_points(y, L=None, on=None, whole=None, c=C, debug=None):
    return decide(prepare(y, L, on, whole, c), c, debug)


def prepare(y, L=None, on=None, whole=None, c=C):
    """everything that has to be heard or fitted: the slow part"""
    dur = len(y) / G.SR
    on = G.onsets(y) if on is None else on
    L = L or listen(y)
    t, w = hits_of(on)
    tb, wb = G._peaks(L.beat)
    tb, wb = single(tb[wb > .15], wb[wb > .15])
    one = whole() if whole else G.find_grid(y, None)
    gs = []
    if one:                                                                               # the grid of the whole track is always a candidate
        gs.append(dict(t0=one['first'], ibi=60 / one['bpm'], a=0., b=dur, whole=True))
    m = wb > .3
    for a, b, t0, ib in lines(tb[m], wb[m], dur, c):
        g = P.fit(on, L, t, w, a, b, 60 / ib)
        mid = t0 + round(((a + b) / 2 - t0) / ib) * ib                                    # the fit must stay with the beats
        r = (mid - g['t0']) / g['ibi']
        off = (r - round(r)) * ib                                                         # the network hears a beat late, hardly ever early
        if abs(g['ibi'] / ib - 1) > .004 or abs(off) > .05:
            g.update(t0=t0 + round((a - t0) / ib) * ib - .015, ibi=ib)
        elif off < c['early']:
            g['t0'] = nudge(mid, g['ibi'], a, b, t, w)
        g.update(a=a, b=b)
        q = [(x - gs[0]['t0']) / gs[0]['ibi'] for x in (g['t0'] + np.round((v - g['t0']) / g['ibi']) * g['ibi'] for v in (a + 1, b - 1))] if one else [.5]
        if one and abs(g['ibi'] / gs[0]['ibi'] - 1) < .02 and all(abs(x - round(x)) * ib < .015 for x in q):
            continue                                                                      # the same grid
        gs.append(g)
        m2 = (t >= a) & (t < b)                                                           # the hits may keep another tempo than the beats
        k0 = keep(t[m2], w[m2], 60 / ib)[0]
        for x in (4 / 3, 3 / 4, 3 / 2, 2 / 3):
            if 70 <= 60 / ib * x < 188 and m2.sum() > 20 and keep(t[m2], w[m2], 60 / ib * x)[0] > k0 + .1:
                h = P.fit(on, L, t, w, a, b, 60 / ib * x)
                h.update(a=a, b=b)
                gs.append(h)
    if gs:
        octave(gs, tb)
    return dict(bands=bands(y), on=on, beat=L.beat, dur=dur, t=t, w=w, tb=tb, wb=wb, down=L.down, one=one, gs=gs, start=G.music_start(y),
                parts=score(gs, tb, wb, t, w, L.down, dur) if gs else None)


def decide(d, c=C, debug=None):
    dur, t, w, tb, wb, down, one, gs = (d[k] for k in ('dur', 't', 'w', 'tb', 'wb', 'down', 'one', 'gs'))
    gs = list(gs)

    def one_grid(drift=False):
        return [dict(time=round(one['first'], 3), bpm=round(one['bpm'], 3), sure=bool(one['sure'] and not drift))] if one else []

    def cut_grid():
        """one BPM for the whole track: the whole-track grid, unless the bar pattern jumps"""
        s = recut({'t0': one['first'], 'ibi': 60 / one['bpm'], 'from': 0., 'to': dur}, d, c) if one else []
        return s if len(s) > 1 else None

    if not gs:
        return one_grid()
    e, h, dn = d['parts']
    E = np.concatenate([np.full((len(e), 1), c['floor']), np.repeat(e + c['w_hit'] * h, 4, 1) + c['w_down'] * dn], 1)
    while True:                                                                           # grids used too little are dropped, worst first
        q = path(E, gs, c)
        use = [np.sum((q > 4 * i) & (q <= 4 * i + 4)) * STEP for i in range(len(gs))]
        if debug is not None:
            debug.setdefault('first', q)
        bad = [i for i, u in enumerate(use) if u == 0] or sorted((i for i, u in enumerate(use) if u < c['solid']), key=lambda i: use[i])[:1]
        if not bad:
            break
        gs = [g for i, g in enumerate(gs) if i not in bad]
        E = E[:, [0] + [1 + 4 * i + j for i in range(len(E[0]) // 4) if i not in bad for j in range(4)]]
        if not gs:
            return one_grid(True)
    seg, i = [], 0
    while i < len(q):
        j = i
        while j < len(q) and q[j] == q[i]:
            j += 1
        if q[i]:
            g = gs[(q[i] - 1) // 4]
            r = dict(g, t0=g['t0'] + ((q[i] - 1) % 4) * g['ibi'], k=(q[i] - 1) // 4, st=int(q[i]))
            r.update({'from': i * STEP, 'to': min(j * STEP, dur)})
            seg.append(r)
        i = j
    if np.mean(q > 0) < c['cover'] and max(held(s, s, t, w) for s in seg) < c['strong']:  # little of it has a grid, and no part a clear one
        return one_grid(True)
    if debug is not None:
        debug.update(gs=gs, seg=[dict(s) for s in seg], E=E, q=q)
    out = []                                                                              # tidy: short ones, comebacks, false ratios
    for s in seg:
        if s['to'] - s['from'] < c['least']:
            continue
        if out and out[-1]['st'] == s['st']:
            out[-1]['to'] = s['to']
        elif out and ratio(out[-1]['ibi'], s['ibi']) and old_goes_on(out[-1], s, t, w, c):
            out[-1]['to'] = s['to']
        else:
            out.append(s)
    m = []
    for s in out:
        if m and m[-1]['st'] == s['st']:
            m[-1]['to'] = s['to']
        else:
            m.append(s)
    seg = m
    if c['plain'] < 1 and seg:
        seg = fill(seg, [60 / g['ibi'] for g in seg] + [one['bpm']] * bool(one) + [60 / g['ibi'] for g in d['gs'][:8]], d, c)
    if len(seg) < 2:
        cuts = cut_grid()
        if not cuts:
            return one_grid()
    L = Heard(d['beat'], down)
    m, lost = [], []
    for s in seg:                                                                         # every stretch gets its own exact fit
        a, b = max(s['from'] - 1, 0), min(s['to'] + 1, dur - .1)
        g = P.fit(d['on'], L, t, w, a, b, 60 / s['ibi'])
        x = s['t0'] + round(((a + b) / 2 - s['t0']) / (4 * s['ibi'])) * 4 * s['ibi']
        y = g['t0'] + round((x - g['t0']) / g['ibi']) * g['ibi']
        if abs(g['ibi'] / s['ibi'] - 1) < .006 and abs(x - y) < .04:
            s = dict(s, t0=y, ibi=g['ibi'])
        if m and abs(s['ibi'] / m[-1]['ibi'] - 1) < .004:                                 # same tempo: only a cut that moves the hits off
            o = m[-1]                                                                     # the old sixteenths is believed. Otherwise the
            x = (s['t0'] + round((s['from'] - s['t0']) / s['ibi']) * s['ibi'] - o['t0']) / o['ibi'] * 4       # beat is only heard differently
            if abs(x - round(x)) * o['ibi'] / 4 < c['same'] or not (jump(o, s, t, w, tb, wb) or broken(o, s, q, d, c)):
                o.update({k: v for k, v in (s if s['to'] - s['from'] > o['to'] - o['from'] else o).items() if k != 'from'})
                o['to'] = s['to']
                continue
        elif m and ratio(m[-1]['ibi'], s['ibi']) and old_goes_on(m[-1], s, t, w, c):
            m[-1]['to'] = s['to']
            continue
        x = (tb - s['t0'] - lag(s, tb, wb, s['from'], s['to'])) / s['ibi'] * 2                                                 # loose drums will do if the beat is clear for long
        x = np.abs(x - np.round(x)) / 2 * s['ibi'] < NEAR
        y = (tb >= s['from']) & (tb < s['to'])
        if held(s, s, t, w) >= c['locked'] or s['to'] - s['from'] > 40 and wb[x & y].sum() > .85 * wb[y].sum():
            m.append(s)
        else:
            lost.append(s)
    seg = m
    lost = [s for s in lost if s['to'] - s['from'] > 40 and seg and all(abs(s['ibi'] / g['ibi'] - 1) > .01 for g in seg)
            and (s['to'] <= seg[0]['from'] or s['from'] >= seg[-1]['to'])]
    if len(seg) < 2 and not lost:                                                         # a long loose beginning or end stays anomalous
        seg = cut_grid()
        if not seg:
            return one_grid()
    else:
        seg = [x for s in seg for x in recut(s, d, c)]
    close = [abs(np.log(a['ibi'] / b['ibi'])) for a, b in zip(seg, seg[1:])]
    if any(.0025 < x < c['drift'] for x in close):                                        # drift, not a step
        return one_grid(True)

    td, wd = G._peaks(down)
    td, wd = td[wd > .2], wd[wd > .2]

    par = np.zeros(2)                                                                     # only every other beat marked: half the BPM
    odd = []
    for g in seg:
        m = (tb >= g['from']) & (tb < g['to'])
        x = (tb[m] - g['t0']) / g['ibi'] % 2
        v = [wb[m][np.abs((x - h + 1) % 2 - 1) < .15].sum() for h in (0, 1)]
        odd.append(int(v[1] > v[0]))
        par += sorted(v)
    if par[0] < .2 * par[1] and min(30 / g['ibi'] for g in seg) >= G.SLOW:
        for g, h in zip(seg, odd):                                                        # the "1" stays, unless it falls between the beats
            k, p = ones(dict(t0=g['t0'] + h * g['ibi'], ibi=2 * g['ibi']), down, dur)
            x = g['t0'] + h * g['ibi'] + k * 2 * g['ibi']
            m = (x >= g['from']) & (x < g['to'])
            q = [p[m & (k % 4 == j)].sum() for j in range(4)]
            g.update(t0=g['t0'] + h * g['ibi'] + int(np.argmax(q)) * 2 * g['ibi'], ibi=2 * g['ibi'])

    def ev(g):
        x = (tb - g['t0'] - lag(g, tb, wb, g['from'], g['to'])) / g['ibi']
        r = np.abs(x - np.round(x))
        vb = np.where(r * g['ibi'] < NEAR, 1., np.where((.5 - r) * g['ibi'] < NEAR, 0., -1.)) * wb * c['v_beat']
        m = (t >= g['from']) & (t < g['to'])
        z = np.cos(8 * np.pi * (t - g['t0'] + G.LATE) / g['ibi'])
        vh = w * (z - max(0., (z[m] @ w[m]) / max(w[m].sum(), 1e-9)) * c['half']) * c['v_hit']
        x = np.concatenate([tb, t, td])
        r = np.abs((td - g['t0']) / (4 * g['ibi']) - np.round((td - g['t0']) / (4 * g['ibi']))) * 4 * g['ibi']
        i = np.argsort(x, kind='stable')
        return x[i], np.concatenate([vb, vh, c['v_down'] * wd * np.where(r < .05, 1., -1.)])[i]

    pts = []
    s0 = d['start']
    g = seg[0]
    bar = 4 * g['ibi']
    lead = g['from'] > c['least']
    if lead:
        pts.append(dict(time=0., bpm=None, sure=False))
    T = g['t0'] + np.ceil((max(g['from'] if lead else s0 - G.EARLY * g['ibi'], -.012) - g['t0']) / bar) * bar
    for i, g in enumerate(seg):
        k, p = ones(g, down, dur)
        x = (g['t0'] + k * g['ibi'] >= g['from']) & (g['t0'] + k * g['ibi'] < g['to'])
        net = np.array([p[x & (k % 4 == j)].mean() if (x & (k % 4 == j)).any() else 0 for j in range(4)])
        net = net / max(net.sum(), .15)
        sure = net[0] - np.max(net[1:]) >= G.CLEAR
        pts.append(dict(time=round(float(T), 3), bpm=round(float(60 / g['ibi']), 3), sure=bool(sure)))
        if i + 1 < len(seg):
            g['start'] = T
            B = seg[i + 1]
            e, T = border(g, B, ev, c)
            if 'cut' in B:                                                                # the pattern tells better than the beats
                T = B['t0'] + np.ceil((B['cut'] - B['t0']) / (4 * B['ibi']) - .02) * 4 * B['ibi']
                e = g['t0'] + np.ceil((B['cut'] - g['t0']) / g['ibi'] - .1) * g['ibi']
                x = (T - g['t0']) / g['ibi']
                if abs(x - round(x)) < .1:                                                # the beat goes on, only the "1" moves
                    e = T
            elif T - e > .03 and abs(g['ibi'] / B['ibi'] - 1) < .0005 and not broken(g, B, None, d, c):
                e = g['t0'] + np.floor((T - .03 - g['t0']) / g['ibi']) * g['ibi']         # same BPM on both sides: the old grid lasts through the break
            T = max(T, g['start'] + 4 * g['ibi'])
            e = max(min(e, T), g['start'] + 4 * g['ibi'])
            if T - e > .03:
                pts.append(dict(time=round(float(e), 3), bpm=None, sure=False))
    if lost and lost[-1]['from'] >= seg[-1]['to']:
        pts.append(dict(time=round(float(g['t0'] + np.ceil((g['to'] - g['t0']) / g['ibi']) * g['ibi']), 3), bpm=None, sure=False))
    return pts
