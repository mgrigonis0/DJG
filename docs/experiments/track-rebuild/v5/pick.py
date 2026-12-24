"""from the model's opinion on every candidate to the notes that are written"""
import numpy as np
def pick(t, p, P, a=.45, b=.6, gap=.07, near=.06, bass=None):
    """a: how sure the key itself must be. b: how sure the name must be when the octave stays open; then only the likeliest octave is written, and only if nothing of that name starts there already"""
    ex, nm = P[:, 2], P[:, 1] + P[:, 2]; keep = []; a = np.where(p < 48, a if bass is None else bass, a)      # doubtful bass notes turned out right far more often than doubtful higher ones
    byk = {}
    for i in np.flatnonzero(ex > a)[np.argsort(-ex[ex > a])]:
        if all(abs(t[i] - u) > gap for u in byk.get(p[i], ())): byk.setdefault(p[i], []).append(t[i]); keep.append(i)
    byn = {}
    for i in keep: byn.setdefault(p[i] % 12, []).append(t[i])
    c = np.flatnonzero((nm > b) & (ex <= a) & (ex > .1))
    for i in c[np.argsort(-ex[c])]:
        if all(abs(t[i] - u) > max(gap, near) for u in byn.get(p[i] % 12, ())): byn.setdefault(p[i] % 12, []).append(t[i]); keep.append(i)
    return np.array(sorted(keep, key=lambda i: t[i]), int)
