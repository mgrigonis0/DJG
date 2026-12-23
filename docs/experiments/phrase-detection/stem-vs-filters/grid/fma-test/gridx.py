"""Experiment: grid16() from PR 19 with four optional parts (PR 19 itself untouched).
  start  - the track's first bar with music counts as a likely start of a 16 (evidence = the track's typical strong change)
  gap    - a bar with 2+ silent beats that ends with sound (silence + pickup) is evidence that the NEXT bar starts a 16
           (half a typical strong change)
  early  - the extra bars of a shift may sit anywhere after the previous shift (not only after the last change that
           still fits the old grid)
  edges  - the first and last GR_EDGE bars are no longer zeroed; peaks are found on the whole curve and edge bars count
           half (zeroing them moved the final peak a bar early on BMX Hero, which faked a hit on the wrong grid)
Shifts whose extra beats add up to a multiple of 16 keep one straight grid ('cancelled'), as in PR 19."""
import sys, numpy as np
sys.path.insert(0, '/home/user/djg/app/backend')
import djg_backend.analysis.postprocess as P


def evidence(bc, be, bf, cuts, opts):
    n = len(bc); ev = P._ph_evidence(bc, be, bf); s, e = P._ph_body(bf); E = P.GR_EDGE
    if 'edges' in opts:
        e2 = ev.copy(); e2[:s + E] *= .5; e2[max(0, e - E):] *= .5
    else:
        e2 = ev.copy(); e2[:s + E] = 0; e2[max(0, e - E):] = 0
    pk = P._gr_peaks(e2)
    T = float(np.median(sorted(e2[pk])[-10:])) if len(pk) else 1.
    w = np.zeros(n); w[pk] = e2[pk]
    extra = np.zeros(n)
    if 'start' in opts:
        lvl = 10 * np.log10(be + 1e-9); m0 = int(np.argmax(lvl > np.median(lvl) - 20)); extra[m0] += T
    if 'gap' in opts:
        for b, pat in cuts:
            if pat.endswith('.') and b + 1 < n: extra[b + 1] += .5 * T
    return ev, e2, w + extra, pk, T, (s, e)


def place(ev, w, e2, strong, sup, old, new, lo, a, end, opts):
    k = (new - old) % 4
    if 'early' in opts:
        start = lo
    else:
        start = max([i for i in strong if i < a + 4 and (i - old) % 4 == 0] or [a - 1]) + 1
    ws = {i: (ev[i] + w[i] - e2[i] if w[i] > e2[i] else ev[i]) for i in sup if start <= i < end}
    fit = lambda q: (sum(v for i, v in ws.items() if i < q and (i - old) % 4 == 0)
                     + sum(v for i, v in ws.items() if i >= q and (i - new) % 4 == 0) + ev[q] + max(0., w[q] - e2[q]))
    cands = [q for q in range(start, end) if (q - new) % 4 == 0 and q - k >= max(lo, 0)]
    if not cands: return a, a + k, k
    q = max(cands, key=lambda q: (round(fit(q), 6), -q))
    return q - k, q, k


def grid16x(bc, be, bf, cuts=(), opts=()):
    bc, be, bf = np.asarray(bc), np.asarray(be), np.asarray(bf); n = len(bc)
    ev, e2, w, pk, T, (s, e) = evidence(bc, be, bf, cuts, opts)
    if len(pk) < 2: return dict(phase=np.zeros(n, int), main=np.zeros(n, int), inserts=[], anomalies=[])
    ph = P._gr_viterbi(w, P.GR_SWITCH * T)
    strong = sorted(sorted(pk, key=lambda i: -e2[i])[:max(10, len(pk) // 2)])
    sup = set(strong) | {i for i in range(n) if w[i] > e2[i]}         # start / gap evidence counts as support too
    runs = [0] + [b for b in range(1, n) if ph[b] != ph[b - 1]] + [n]
    for k in range(1, len(runs) - 1):
        r0, r1 = runs[k], runs[k + 1]
        if sum(1 for i in sup if r0 - 2 <= i < r1 and (i - ph[r0]) % 4 == 0) < P.GR_NEED: ph[r0:r1] = ph[r0 - 1]
    cuts_ = [0] + [b for b in range(1, n) if ph[b] != ph[b - 1]] + [n]
    segs = [(cuts_[k], cuts_[k + 1], int(ph[cuts_[k]])) for k in range(len(cuts_) - 1)]
    cur = segs[0][2]; main = np.full(n, cur); phase = main.copy(); inserts = []; an = []; k = 1; lo = 0
    end = e if 'edges' not in opts else n
    while k < len(segs):
        a, b, o = segs[k]
        back = next((j for j in range(k + 1, len(segs)) if segs[j][2] == cur), None)
        if back is not None:
            an.append(dict(kind='cancelled', a=a, b=segs[back][0], phase=o, steps=[segs[j][2] for j in range(k, back)])); lo = segs[back][0]; k = back + 1; continue
        q0, q1, ins = place(ev, w, e2, strong, sup, cur, o, lo, a, end - (0 if 'edges' in opts else P.GR_EDGE), opts)
        after = [i for i in sup if q1 <= i < end]
        new_w = sum(w[i] for i in after if (i - o) % 4 == 0); old_w = sum(w[i] for i in after if (i - cur) % 4 == 0)
        if new_w > 0 and new_w >= 2 * old_w:
            cur = o; main[q1:] = o; phase[q1:] = o; inserts.append((q0, q1)); lo = q1
            an.append(dict(kind='insert', a=q0, b=q1, bars=ins, phase=o))
        else:
            an.append(dict(kind='unsure', a=q0, b=q1, bars=ins, phase=o))
        k += 1
    return dict(phase=phase, main=main, inserts=inserts, anomalies=an, segs=segs)


def opening(g, be, cuts, n):
    """'open': the first 16 starts with the music. If the music starts off the grid and a silence + pickup bar sits
    right before a grid line, the bars between a whole number of 16s from the start and that line are extra beats."""
    ph = g['phase']; lvl = 10 * np.log10(np.asarray(be) + 1e-9); m0 = int(np.argmax(lvl > np.median(lvl) - 20))
    if (m0 - ph[m0]) % 4 == 0: return g
    for b, pat in cuts:
        q = b + 1
        if q > m0 + 11: break                                          # the opening only: within the first two 16s
        if b < m0 + 4 or q >= n or not pat.endswith('.') or (q - ph[q]) % 4: continue
        if any(a['a'] <= q for a in g['anomalies']): break           # only before the first anomaly
        k = (q - m0) % 4
        if k == 0: continue
        g = dict(g); ph = ph.copy(); ph[:q] = (m0 % 4); g['phase'] = ph
        g['anomalies'] = [dict(kind='insert', a=q - k, b=q, bars=k, phase=int(ph[q]), opening=True)] + list(g['anomalies'])
        return g
    return g


def straighten(g):
    """Shifts whose extra beats add up to a multiple of 16 (the grid comes back to an earlier phase): one straight grid
    from the first of them to the return."""
    ph = g['phase'].copy(); n = len(ph)
    cuts = [0] + [b for b in range(1, n) if ph[b] != ph[b - 1]] + [n]
    segs = [[cuts[k], cuts[k + 1], int(ph[cuts[k]])] for k in range(len(cuts) - 1)]
    out = []
    for s in segs:
        j = next((i for i in range(len(out)) if out[i][2] == s[2]), None)
        if j is not None:
            out = out[:j + 1]; out[j][1] = s[1]
        else:
            out.append(s)
    for a, b, p in out: ph[a:b] = p
    g = dict(g); g['phase'] = ph
    g['straight'] = [(o[0], o[1]) for o in out]
    return g
