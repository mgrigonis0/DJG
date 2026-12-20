"""Bar-by-bar harmony (agreed 19 Dec 2026; the music-theory write-up "Layered harmony: music-theory deep dive").

Every bar of track A is scored against every bar of track B (what you hear wherever you drop B):
- key score: score2.js's Normal score of the two sections the bars are in, at the chosen grid (roughness at the real
  key relation against the other 11 transpositions, common scale and key fit). Per single bar it is too jumpy: a busy
  bar against itself can look like the wrong key;
- chord fit: roughness between the two bars' notes beyond what each bar has on its own (so a track over itself is
  perfect), which the key score cannot see (two different chords of the same key). Anchored on chords: C major over C major = 95, C over Am (together Am7) = 70 (green starts here),
  C over Db = 5. Bass against bass is not counted (assumes basses are swapped with EQ), and the app passes the
  playing track in with its bass cut (scorer.Track nobass, agreed 19 Dec 2026), so the strips hear a bass swap; the cue
  view's bass meter (bassclash.py) covers the two basses together;
- colour tiers: green needs both; if the chords clash, the bar can be yellow at most: the clash pulls it down to between
  70 and 55 by how bad it is, never lower on its own. Only a wrong key makes it red.

From the bar pairs:
- section colour (strips): Normal = share of the two sections' bar pairs that are green, yellow counting half; Strict =
  share that are green. Wherever you drop B inside the section, that's how much of the time it fits. Bars without
  notes (drums only) are left out; a section pair with no bar pair that has notes on both sides gets no score (nan),
  not the old safe 90 (agreed 20 Dec 2026: drum-only sections are marked, not shown as green);
- best drop points: for each section pair, the bars of A's section where B's section start fits best (bar by bar);
- Harmony filter: the longest run of green bars, following both tracks forward bar by bar from any drop point;
  Normal: bars of 70-80 keep the run going with partial credit, 80+ count fully, one 80+ needed; Strict: every bar 80+.
  Quiet bars (few notes) neither add nor break a run. Capped at 64 bars.
"""
import numpy as np
from numba import njit

from . import scorer as S

GREEN, FULL, ORANGE = 70.0, 80.0, 55.0
CAP = 64.0


def _chord(root, minor=False):
    v = np.zeros(36)
    for i in (0, 3 if minor else 4, 7):
        v[12 + (root + i) % 12] = 1
    v[root % 12] = 1
    return v


def _dx(a, b, K0):
    """roughness between a and b per unit energy, beyond the average of each against itself"""
    d = lambda u, v: float(u @ K0 @ v) / (u.sum() * v.sum())
    return d(a, b) - .5 * (d(a, a) + d(b, b))


_ANCH = None


def anchors():
    """chord-fit anchors: excess roughness of C over C (0), C over Am, C over Db"""
    global _ANCH
    if _ANCH is None:
        K0 = S.kernels()[1]
        c = _chord(0)
        _ANCH = (_dx(c, c, K0), _dx(c, _chord(9, True), K0), _dx(c, _chord(1), K0))
    return _ANCH


@njit(cache=True)
def _fit(dx, d_same, d_am, d_bad):
    if dx <= d_am:
        return min(95.0, 70.0 + 25.0 * (d_am - dx) / (d_am - d_same))
    return max(0.0, 5.0 + 65.0 * (d_bad - dx) / (d_bad - d_am))


@njit(cache=True, error_model='numpy')
def _pairs(BKA, BeA, BsA, BvBT, BeB, BsB, e0, prop, d_same, d_am, d_bad):
    """grid-independent parts of every bar pair: key relation c, note-richness te, chord fit.
    BvBT is B's bar notes transposed (36, nb). Each pair's two sums still run over z = 0..35 in order (identical
    values); doing 8 of B's bars at a time lets the loop vectorise. error_model='numpy' only drops numba's
    divide-by-zero check: every division here is guarded."""
    na = BeA.shape[0]
    nb = BeB.shape[0]
    C = np.zeros((na, nb))
    TE = np.zeros((na, nb))
    F = np.zeros((na, nb))
    M = np.empty(nb)
    R0 = np.empty(nb)
    for i in range(na):
        for j in range(nb):
            M[j] = 0.0
            R0[j] = 0.0
        for z in range(36):
            a = BKA[0, i, z]
            b = BKA[1, i, z]
            for j in range(nb):
                w = BvBT[z, j]
                M[j] += a * w
                R0[j] += b * w
        for j in range(nb):
            m = M[j] / 12
            r0 = R0[j]
            c = prop * (m - r0) / (m if m != 0 else 1.0)
            C[i, j] = min(1.0, max(-1.0, c))
            te = min(1.0, min(BeA[i], BeB[j]) / e0)
            TE[i, j] = te
            dx = r0 / (BeA[i] * BeB[j]) - .5 * (BsA[i] + BsB[j]) if BeA[i] > 0 and BeB[j] > 0 else 0.0
            F[i, j] = te * _fit(dx, d_same, d_am, d_bad) + (1 - te) * 100.0
    return C, TE, F


@njit(cache=True)
def _final(F, ks, sa, sb, safe):
    na, nb = F.shape
    out = np.zeros((na, nb))
    for i in range(na):
        for j in range(nb):
            key = ks[sa[i], sb[j]] if sa[i] >= 0 and sb[j] >= 0 else safe
            f = F[i, j]
            out[i, j] = key if f >= 70.0 else min(key, 55.0 + 15.0 * f / 70.0)
    return out


@njit(cache=True)
def _credit(v):
    return 1.0 if v >= 70.0 else (0.5 if v >= 55.0 else 0.0)


@njit(cache=True)
def _sections(V, TE, a0, an, b0, bn, safe):
    """Normal / Strict share per section pair, and the 2 best drop points (bar offset into A's section, score)"""
    nx = a0.shape[0]
    ny = b0.shape[0]
    sN = np.full((nx, ny), np.nan)                     # nan: no bar pair with notes on both sides (drums only)
    sS = np.full((nx, ny), np.nan)
    bd = np.full((nx, ny, 2), -1, np.int64)
    bs = np.zeros((nx, ny, 2))
    for x in range(nx):
        for y in range(ny):
            n = 0
            cn = 0.0
            cs = 0.0
            for i in range(a0[x], a0[x] + an[x]):
                for j in range(b0[y], b0[y] + bn[y]):
                    if TE[i, j] < 1.0:
                        continue
                    n += 1
                    cr = _credit(V[i, j])
                    cn += cr
                    if cr == 1.0:
                        cs += 1.0
            if n == 0:
                continue
            sN[x, y] = 100.0 * cn / n
            sS[x, y] = 100.0 * cs / n
            for d in range(an[x]):
                m = 0
                c = 0.0
                for t in range(min(an[x] - d, bn[y])):
                    i = a0[x] + d + t
                    j = b0[y] + t
                    if TE[i, j] < 1.0:
                        continue
                    m += 1
                    c += _credit(V[i, j])
                if m < 2:
                    continue
                sc = 100.0 * c / m
                if bd[x, y, 0] < 0 or sc > bs[x, y, 0]:
                    bd[x, y, 1] = bd[x, y, 0]
                    bs[x, y, 1] = bs[x, y, 0]
                    bd[x, y, 0] = d
                    bs[x, y, 0] = sc
                elif bd[x, y, 1] < 0 or sc > bs[x, y, 1]:
                    bd[x, y, 1] = d
                    bs[x, y, 1] = sc
    return sN, sS, bd, bs


@njit(cache=True)
def _runs(V, TE, cap):
    """longest green run along any diagonal (A bar i with B bar i+o): (Normal bars, Strict bars)"""
    na, nb = V.shape
    bestN = 0.0
    bestS = 0.0
    for o in range(-(na - 1), nb):
        curN = 0.0
        hasN = False
        curS = 0.0
        for i in range(max(0, -o), min(na, nb - o)):
            j = i + o
            if TE[i, j] < 1.0:
                continue
            v = V[i, j]
            if v < GREEN:
                curN = 0.0
                hasN = False
            else:
                curN += min(1.0, (v - GREEN) / (FULL - GREEN))
                if v >= FULL:
                    hasN = True
                if hasN and curN > bestN:
                    bestN = curN
            if v < FULL:
                curS = 0.0
            else:
                curS += 1.0
                if curS > bestS:
                    bestS = curS
    return min(bestN, cap), min(bestS, cap)


@njit(cache=True, error_model='numpy')
def _final_runs(F, TE, ks, sa, sb, safe, cap):
    """_final followed by _runs, without storing the bar scores, reading the bar pairs row by row (contiguous memory)
    with one running state per diagonal. Each diagonal still sees its bar pairs in the same order, with the same
    expressions, and the best runs are maxima, so the results are identical to _runs(_final(...))."""
    na, nb = F.shape
    nd = na + nb - 1
    curN = np.zeros(nd)
    hasN = np.zeros(nd, np.bool_)
    curS = np.zeros(nd)
    bestN = 0.0
    bestS = 0.0
    for i in range(na):
        base = na - 1 - i                    # diagonal of (i, j) is base + j
        si = sa[i]
        for j in range(nb):
            if TE[i, j] < 1.0:
                continue
            d = base + j
            key = ks[si, sb[j]] if si >= 0 and sb[j] >= 0 else safe
            f = F[i, j]
            v = key if f >= 70.0 else min(key, 55.0 + 15.0 * f / 70.0)
            if v < GREEN:
                curN[d] = 0.0
                hasN[d] = False
            else:
                curN[d] += min(1.0, (v - GREEN) / (FULL - GREEN))
                if v >= FULL:
                    hasN[d] = True
                if hasN[d] and curN[d] > bestN:
                    bestN = curN[d]
            if v < FULL:
                curS[d] = 0.0
            else:
                curS[d] += 1.0
                if curS[d] > bestS:
                    bestS = curS[d]
    return min(bestN, cap), min(bestS, cap)


def _secbars(T, g):
    """first bar and bar count of each section at grid g, clipped to the bars the track has"""
    ps = T.secs_bars.get(g)
    if ps is None:
        return None
    a0 = np.array([p[0] for p in ps], np.int64).reshape(-1)
    an = np.array([p[1] for p in ps], np.int64).reshape(-1)
    return a0, an


def _secmap(nbars, a0, an):
    m = np.full(nbars, -1, np.int64)
    for x in range(len(a0)):
        m[a0[x]:a0[x] + an[x]] = x
    return m


def _per_track(T):
    """things barscore needs from one track, made once per track: its bar notes transposed, and per grid the first bar
    and bar count of each section and the section of every bar"""
    c = T.__dict__.get('_barscore')
    if c is None:
        c = dict(BvT=np.ascontiguousarray(np.asarray(T.Bv, np.float64).T), sec={})
        for g in S.GRIDS:
            sb = _secbars(T, g)
            c['sec'][g] = None if sb is None else (sb, _secmap(len(T.Be), *sb))
        T._barscore = c
    return c


def bar_matrix(A, B):
    """grid-independent bar-pair parts (C, TE, F)"""
    d = anchors()
    # in a bass swap (A's bass cut) each side's baseline is its mids and highs against its whole self (Track.Bm), the
    # same shape as the cross term; comparing with B's whole-bar self roughness made a track over itself look clashy
    Bs = B.Bm if getattr(A, 'nobass', False) else B.Bs
    return _pairs(A.BK, A.Be, A.Bs, _per_track(B)['BvT'], B.Be, Bs, S.P['e0'], S.P['prop'], d[0], d[1], d[2])


def _grid_final(A, B, g, parts):
    r = S._grid(A, B, g)
    sa, sb = _secbars(A, g), _secbars(B, g)
    if r is None or sa is None or sb is None:
        return None
    C, TE, F = parts
    V = _final(F, np.ascontiguousarray(r[2]), _per_track(A)['sec'][g][1], _per_track(B)['sec'][g][1], S.P['safe'])
    return V, TE, sa, sb


def pair_sections(A, B, grids=S.GRIDS):
    """{grid: (Normal, Strict, best drop bars, best drop scores)} for the strips: rows A's sections, cols B's"""
    parts = bar_matrix(A, B)
    out = {}
    for g in grids:
        r = _grid_final(A, B, g, parts)
        if r is None:
            out[g] = None
            continue
        V, TE, (a0, an), (b0, bn) = r
        out[g] = _sections(V, TE, a0, an, b0, bn, S.P['safe'])
    return out


def pair_runs(A, B, grids=S.GRIDS):
    """{grid: (Normal bars, Strict bars)} for the Harmony filter"""
    parts = bar_matrix(A, B)
    ca, cb = _per_track(A)['sec'], _per_track(B)['sec']
    out = {}
    for g in grids:
        r = S._grid(A, B, g)
        if r is None or ca[g] is None or cb[g] is None:
            out[g] = None
            continue
        out[g] = _final_runs(parts[2], parts[1], np.ascontiguousarray(r[2]), ca[g][1], cb[g][1], S.P['safe'], CAP)
    return out
