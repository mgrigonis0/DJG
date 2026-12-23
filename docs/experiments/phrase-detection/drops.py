import sys; sys.path.insert(0,'/tmp/ph/src'); sys.path.insert(0,'/home/user/djg/app/backend')
import numpy as np
from djg_backend.analysis.postprocess import _ph_body, phrase_starts
def levels(bf):
    B = np.array(bf)[:, -4:] * 4.343                    # band power in dB
    T = 10 * np.log10(np.exp(np.array(bf)[:, -4:]).sum(1) + 1e-12)
    return B[:, 0], T
def find(t, jump=6., full=4., low=8., minbreak=4, minintro=8, gap=16):
    bf = np.array(t['barF']); s, e = _ph_body(bf); L, T = levels(bf); n = len(L)
    Lh = np.percentile(L[s:e], 80); Th = np.percentile(T[s:e], 80)
    isfull = (L >= Lh - full) & (T >= Th - full)
    cand = []
    for d in range(s + 2, e - 3):
        if isfull[d:d + 4].sum() < 3 or not isfull[d]: continue
        j = L[d:d + 4].mean() - L[d - 2:d].mean()
        jt = T[d:d + 4].mean() - T[d - 2:d].mean()
        if j < jump and jt < jump * .6: continue
        k = d - 1
        while k >= s and not isfull[k]: k -= 1
        if d - 1 - k < (minintro if k < s else minbreak): continue
        # the breakdown starts where the bass/level is clearly down, the last such stretch before the drop
        b = d - 1
        while b - 1 > k and (L[b - 1] <= Lh - 6 or T[b - 1] <= Th - 5 or b - 1 >= d - 2): b -= 1
        cand.append((j + jt, d, k + 1))
    drops = []
    for sc, d, b in sorted(cand, reverse=True):
        if all(abs(d - x[0]) >= gap for x in drops): drops.append((d, b))
    out = []
    for d, b in sorted(drops):
        intro = b <= s
        # build-up: a steady rise (each bar at most 1 dB below the next) of 3 dB+ into the drop
        k = d - 1
        while k - 1 >= b and T[k - 1] <= T[k] + 1: k -= 1
        bu = k if (d - k >= 2 and T[d - 1] - T[k] >= 3 and (T[d - 1] - T[k]) / (d - 1 - k) >= .5) else None
        out.append(dict(drop=d, brk=None if intro else b, build=bu, intro=intro))
    return out
