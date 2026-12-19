"""Bass clash meter for the cue view (agreed with Martynas, 19 Dec 2026): the two basslines together.

The section strips score the playing track with its bass cut against the whole incoming track (a bass swap), so they
never hear the two basses at once. When you cross them for a while, this is what clashes: the playing track's bass
against the incoming track's bass, scored like score2.js's Normal score (roughness at the real key relation against the
other 11 transpositions, +1 smoothest .. -1 roughest) on the same 40-90 scale as the strips, blended toward the safe 90
when either side has hardly any steady bass. Every note sits at the same pitch height, as in the strips, so a clash is
music theory (a G bass against an F# bass), not low-end mud."""
import numpy as np

from . import scorer as S

_KB = None


def kernels():
    """Like scorer.kernels() but with bass against bass kept: (sum over the 12 transpositions, transposition 0)."""
    global _KB
    if _KB is not None:
        return _KB
    OCT = 60
    NH = 6
    Ks = np.zeros((12, 36, 36))
    for k in range(12):
        for X in range(36):
            mx = OCT + X % 12
            fx = S._hz(mx)
            for Y in range(36):
                q, p0 = Y // 12, X // 12
                my = OCT + (Y % 12 + k) % 12
                y0 = my + 12 if my < mx - .5 else my
                places = [y0] if q > p0 else [y0 - 12] if q < p0 else ([my, my - 12 if my > mx else my + 12] if abs(my - mx) > .5 else [my])
                d = 0.0
                for m in places:
                    fy = S._hz(m)
                    for i in range(1, NH + 1):
                        for j in range(1, NH + 1):
                            d += S._g(i * fx, j * fy) / (i * j)
                Ks[k, X, Y] = d / len(places)
    _KB = (Ks.sum(0), Ks[0].copy())
    return _KB


BASS = np.r_[np.ones(12), np.zeros(24)]


def _score(U, V, Ksum, K0):
    """Normal-style score of every row of U (A's part) against every row of V (B's part), and the note pair that adds
    the most roughness beyond the average transposition (A's pitch class, B's pitch class; -1 if none)."""
    P = S.P
    m = (U @ Ksum @ V.T) / 12
    r0 = U @ K0 @ V.T
    with np.errstate(divide='ignore', invalid='ignore'):
        c = np.clip(P['prop'] * (m - r0) / np.where(m == 0, 1, m), -1, 1)
    te = np.minimum(1, np.minimum(U.sum(1)[:, None], V.sum(1)[None, :]) / P['e0'])
    s = te * (P['mid'] + P['span'] * c) + (1 - te) * P['safe']
    ex = np.maximum(0, K0 - Ksum / 12)                         # extra roughness of each note pair at the real key
    E = U[:, None, :, None] * V[None, :, None, :] * ex[None, None]
    flat = E.reshape(len(U), len(V), -1)
    best = flat.argmax(2)
    has = flat.max(2) > 1e-6
    xa = np.where(has, (best // 36) % 12, -1)
    yb = np.where(has, (best % 36) % 12, -1)
    return s, xa, yb


def _both(U, V, Ksum, K0):
    """bass against bass; ints for JSON"""
    s, xa, yb = _score(U * BASS, V * BASS, Ksum, K0)
    return dict(b=np.floor(s + .5).astype(int).tolist(), bp=np.stack([xa, yb], -1).tolist())


def pair_bass(A, B, grids=S.GRIDS):
    """{grid: {'b': [[score]] rows A's sections, cols B's; 'bp': [[[A's bass note, B's bass note]]] (-1: none);
    'w': the same for each of A's sections against B as a whole}} (None for a missing grid)"""
    Ksum, K0 = kernels()
    out = {}
    for g in grids:
        sa, sb = A.sec.get(g), B.sec.get(g)
        if sa is None or sb is None:
            out[g] = None
            continue
        U, V = sa['aT'].T, sb['aT'].T
        r = _both(U, V, Ksum, K0)
        r['w'] = _both(U, B.vmean[None, :], Ksum, K0)
        out[g] = r
    return out
