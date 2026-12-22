"""Turns the pipeline's per-track output (raw / beats_stable / energy from pipeline/djg_fast.py) into what the app
stores: the key, phrases at each length with their notes, and the cleaned per-beat notes.

This is the per-track part of harmonic-meshing/score.py (phrases, key) followed by the per-track part of
harmonic-meshing/merge_stable.py (bass clean-up, phrase notes, scale, chord, mask), with the code kept as it was
so the results are identical (checked in tests/test_postprocess_matches_scripts.py). Two things are added, both
from numbers those scripts already computed:
  - the ranked list of key candidates with their scores (data model 2.2, "next best key"), not just the winner;
  - 32-bar phrases, because the agreed mockup's harmonic grid offers 4, 8, 16 and 32 bars. score.py already
    handles L=32 (`if L in (16,32)`), it just wasn't in its list.
"""
import numpy as np

N = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
KK_MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
CAM_MAJ = {0: '8B', 7: '9B', 2: '10B', 9: '11B', 4: '12B', 11: '1B', 6: '2B', 1: '3B', 8: '4B', 3: '5B', 10: '6B', 5: '7B'}
CAM_MIN = {9: '8A', 4: '9A', 11: '10A', 6: '11A', 1: '12A', 8: '1A', 3: '2A', 10: '3A', 5: '4A', 0: '5A', 7: '6A', 2: '7A'}

# --- score.py, unchanged -------------------------------------------------------------------------------------------
SC_SCORE = {'major': [0, 2, 4, 5, 7, 9, 11], 'natural minor': [0, 2, 3, 5, 7, 8, 10], 'harmonic minor': [0, 2, 3, 5, 7, 8, 11],
            'melodic minor': [0, 2, 3, 5, 7, 9, 11], 'dorian': [0, 2, 3, 5, 7, 9, 10], 'mixolydian': [0, 2, 4, 5, 7, 9, 10],
            'lydian': [0, 2, 4, 6, 7, 9, 11], 'phrygian': [0, 1, 3, 5, 7, 8, 10]}
PRIOR = {'major': .03, 'natural minor': .03, 'harmonic minor': 0, 'melodic minor': 0, 'dorian': .01, 'mixolydian': .01, 'lydian': 0, 'phrygian': 0}
LAM, TH, RT = 0.75, 0.1, 0.7          # the arguments score.py is run with: score.py 0 0 0 0 0.75 0.1 0.7
LENS = ['auto', 'auto4', 4, 8, 16]    # score.py's list
LENS_APP = LENS + [32]                # + 32 bars for the mockup's grid


def key_candidates(c):
    """score.py key(): Krumhansl-Kessler correlation over all 24 keys. Returns every key, best first, with its score."""
    out = []
    for r in range(12):
        for prof, mode in ((KK_MAJ, 'maj'), (KK_MIN, 'min')):
            s = np.corrcoef(c, np.roll(prof, r))[0, 1]
            out.append((float(s), r, mode))
    # score.py keeps the first maximum in this loop order; a stable sort on -score keeps that order for ties
    order = sorted(range(len(out)), key=lambda i: -out[i][0])
    res = []
    for i in order:
        s, r, m = out[i]
        res.append(dict(name=N[r] + (' major' if m == 'maj' else ' minor'),
                        camelot=(CAM_MAJ if m == 'maj' else CAM_MIN)[r], score=round(s, 4)))
    return res


def notes_score(c):
    c = np.asarray(c, float)
    s = np.clip(c - np.median(c), 0, None)
    return s / (s.sum() + 1e-9)


def tonal(c):
    c = np.asarray(c, float); c = c / (c.max() + 1e-9)
    return float(np.clip((c.max() - np.median(c)) / 0.6, 0, 1))


def scale_score(p):
    best = None
    for r in range(12):
        for n, iv in SC_SCORE.items():
            m = np.zeros(12); m[[(r + i) % 12 for i in iv]] = 1
            s = (p * m).sum() + .12 * p[r] + .06 * p[(r + 7) % 12] + PRIOR[n]
            if best is None or s > best[0]: best = (s, r, n, m)
    return best[1], best[2], best[3]


def chord(p):
    best = None
    for r in range(12):
        for q, iv in (('', [0, 4, 7]), ('m', [0, 3, 7])):
            s = p[[(r + i) % 12 for i in iv]].sum()
            if best is None or s > best[0]: best = (s, N[r] + q)
    return best[1]


def segment(bc, be, bf, o8):
    n = len(bc)
    C = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9)
    F = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    E = np.log(be + 1e-4)[:, None]; E = (E - E.mean()) / (E.std() + 1e-9)
    X = np.hstack([C * 2.5, F * 0.6, E * 1.2])
    nov = np.zeros(n)
    for K, wt in ((4, 1.0), (8, 1.0)):
        for i in range(1, n):
            a = X[max(0, i - K):i]; b = X[i:i + K]
            if len(a) < 2 or len(b) < 2: continue
            d = np.linalg.norm(a.mean(0) - b.mean(0)) / (0.5 * (a.std(0).mean() + b.std(0).mean()) + 0.5)
            nov[i] += wt * d
    nov = nov / (np.percentile(nov[nov > 0], 90) + 1e-9)
    grid = np.array([1.0 if (i - o8) % 8 == 0 else .85 if (i - o8) % 4 == 0 else .45 for i in range(n)])
    g = nov * grid
    lam = LAM; best = np.full(n + 1, -1e9); prev = np.zeros(n + 1, int); best[0] = 0
    for e in range(1, n + 1):
        for L in range(2 if e == n else 4, 33):
            s0 = e - L
            if s0 < 0: break
            v = best[s0] + (g[s0] if s0 > 0 else 0) - lam - (0 if L % 8 == 0 or e == n or s0 == 0 else .25)
            if v > best[e]: best[e] = v; prev[e] = s0
    b = []; e = n
    while e > 0: s0 = prev[e]; b.append(s0); e = s0
    return sorted(int(x) for x in b), nov


# --- phrase changes, fifth version (21 Dec 2026) ---------------------------------------------------------------------
# Phrases are 8, 16, 32 or 64 bars long, with 4-bar (and, on strong evidence, 2-bar) fills, and nothing else: 24, 12,
# 20, 9 and the like are taken as a sign that a mark is in the wrong place, not as phrase lengths (24 becomes 8+16,
# 16+8 or a 32 with a moved mark, whichever the evidence supports). phrase_starts() finds the most likely split of the
# whole track into phrases of those lengths at once (dynamic programming over every possible split, a "semi-Markov"
# segmentation): each phrase start earns the evidence of a change there minus PH_LAM, each phrase pays PH_LEN for its
# length, and the clear changes in the middle of the track decide where the phrase grid falls.
# The edges are fitted to that grid instead of setting it: bars before the first full phrase (a bar of pickup audio
# before the first kick, a fade-in) are a lead-in, and bars after the last full phrase (a fade, a short outro) are a
# tail. Both are returned in `edges_out` and shown without a bar count. Before, a 1-bar pickup made the first phrase a 9.
# Subtle changes are found afterwards inside each phrase, on its 4-bar grid; they are drawn dashed and don't cut sections.
# Earlier versions and what was tried and not kept: see the project's phrase-detection folder (51 free test tracks).
PH_LAM, PH_WJ, PH_CAP, PH_WE, PH_SUB, PH_FLOOR, PH_TAIL, PH_MAXL = 1.0, .4, 3, 1.2, .9, 20, 12, 64
PH_LEN = {8: 0., 16: 0., 32: 0., 64: .3, 4: .6, 2: 2.5}   # 64: two 32s when anything marks the middle
PH_PICK = {1: .2, 2: .4, 3: .6, 4: .6, 5: .8, 6: .6, 7: .4}   # lead-in bars before the first full phrase: 1-3
                                  # pickup bars, or 5-7 = a first phrase that is cut short (the track starts mid-phrase)
PH_LAST = .3                      # the last phrase = a full phrase plus a tail under 8 bars
PH_FULL = (8, 16, 32, 64)


def _ph_novelty(X):
    """How different the bars after each bar line are from the bars before it: 2-, 4-, 8- and 16-bar windows each
    side (the 2-bar one puts the peak on the bar where the change starts, not in the middle of a fade)."""
    n = len(X); nov = np.zeros(n)
    for K, wt in ((2, .5), (4, 1.0), (8, 1.0), (16, .5)):
        for i in range(1, n):
            a = X[max(0, i - K):i]; b = X[i:i + K]
            if len(a) < 2 or len(b) < 2: continue
            nov[i] += wt * np.linalg.norm(a.mean(0) - b.mean(0)) / (0.5 * (a.std(0).mean() + b.std(0).mean()) + 0.5)
    pos = nov[nov > 0]
    return nov / (np.percentile(pos, 90) + 1e-9) if len(pos) else nov


def _ph_body(bf):
    """First and past-last bar of the track's body, so the track starting or ending doesn't count as a change: bars at
    the start more than PH_FLOOR dB below the median level (silence) and bars at the end more than PH_TAIL dB below it
    (silence and most of a fade-out) are left out. The start is stricter so a quiet intro still counts."""
    tot = np.log(np.exp(bf[:, -4:]).sum(1)) * 4.343; med = np.median(tot)
    head = np.where(tot > med - PH_FLOOR)[0]; tail = np.where(tot > med - PH_TAIL)[0]
    if not len(head) or not len(tail): return 0, len(bf)
    return int(head[0]), max(int(tail[-1]) + 1, int(head[0]) + 2)


def _ph_evidence(bc, be, bf):
    """Evidence of a phrase change at each bar line (0 outside the track's body): novelty of chroma, timbre and energy
    plus how much a band's level jumps (6 dB = 1, capped at PH_CAP)."""
    N = len(bc); s, e = _ph_body(bf); ev = np.zeros(N)
    bc, be, bf = bc[s:e], be[s:e], bf[s:e]; n = len(bc)
    if n < 2: return ev
    C = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9)
    F = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    E = np.log(be + 1e-4)[:, None]; E = (E - E.mean()) / (E.std() + 1e-9)
    nov = _ph_novelty(np.hstack([C * 2.5, F * 0.6, E * PH_WE]))
    band = bf[:, -4:]; jd = np.zeros(n)                          # natural log of band power
    for i in range(2, n - 1):
        k = min(4, i, n - i)
        if k >= 2: jd[i] = np.abs(band[i:i + k].mean(0) - band[i - k:i].mean(0)).max()
    ev[s:e] = nov + PH_WJ * np.clip(jd * 4.343 / 6, 0, PH_CAP)    # 4.343: natural log -> dB
    return ev


# --- the 16-beat grid, with anomalies (22 Dec 2026) -------------------------------------------------------------------
# A track has one main 16-beat (4-bar) grid. The grid's phase is followed bar by bar (Viterbi over the 4 phases: a
# strong change earns its evidence when it sits on a grid line, a phase change costs GR_SWITCH x the track's typical
# strong change; the first and last GR_EDGE bars of the body are ignored, and a new phase needs GR_NEED strong changes).
# Each phase change is then one of:
#   offset - the grid later comes back to the main phase (the shifts add up to whole 16-beat steps): a stretch off the
#            main grid (Mutsumi 2:00 to about 3:28, not yet checked by ear); the main grid is kept on both sides of it.
#   insert - no return: k = 1-3 extra bars (k x 4 beats) and the grid carries on after them. The extra bars sit just
#            before the first line of the new grid that best splits the strong changes into "on the old grid" before
#            and "on the new grid" after, plus the change on that line itself (Jam El Mar 5:07-5:11, Miss Kittin
#            3:40-3:43, both confirmed by ear). It needs twice the change evidence on the new grid as on the old
#            after the insert; otherwise the main grid is kept and the spot is reported as "unsure".
# Tried on the 14 tracks in the project's phrase-detection/stem-vs-filters/grid folder; no hand-marked tuning.
GR_SWITCH, GR_EDGE, GR_NEED = 1.5, 4, 2


def _gr_peaks(ev):
    n = len(ev)
    return [i for i in range(1, n - 1) if ev[i] > 0 and ev[i] >= ev[max(0, i - 2):i + 3].max()]


def _gr_viterbi(w, cost):
    n = len(w); score = np.zeros(4); back = np.zeros((n, 4), int)
    for b in range(n):
        gain = np.array([w[b] if b % 4 == o else 0. for o in range(4)])
        if b:
            j = int(np.argmax(score)); sw = score[j] - cost
            back[b] = [o if score[o] >= sw else j for o in range(4)]
            score = np.maximum(score, sw)
        score = score + gain
    o = int(np.argmax(score)); ph = np.zeros(n, int)
    for b in range(n - 1, -1, -1): ph[b] = o; o = back[b, o]
    return ph


def grid16(bc, be, bf):
    """The track's 16-beat grid: dict(phase=bar phase (0-3) of the grid line at every bar, main=main grid's phase
    per bar, inserts=[(first, end) bars of each insert], anomalies=[dict(kind, a, b, ...)])."""
    bc, be, bf = np.asarray(bc), np.asarray(be), np.asarray(bf)
    n = len(bc); ev = _ph_evidence(bc, be, bf); s, e = _ph_body(bf)
    e2 = ev.copy(); e2[:s + GR_EDGE] = 0; e2[max(0, e - GR_EDGE):] = 0
    pk = _gr_peaks(e2)
    if len(pk) < 2: return dict(phase=np.zeros(n, int), main=np.zeros(n, int), inserts=[], anomalies=[])
    w = np.zeros(n); w[pk] = e2[pk]
    ph = _gr_viterbi(w, GR_SWITCH * np.median(sorted(e2[pk])[-10:]))
    strong = sorted(sorted(pk, key=lambda i: -e2[i])[:max(10, len(pk) // 2)])
    runs = [0] + [b for b in range(1, n) if ph[b] != ph[b - 1]] + [n]
    for k in range(1, len(runs) - 1):                   # a run backed by too few strong changes keeps the phase before
        r0, r1 = runs[k], runs[k + 1]
        if sum(1 for i in strong if r0 - 2 <= i < r1 and (i - ph[r0]) % 4 == 0) < GR_NEED: ph[r0:r1] = ph[r0 - 1]
    cuts = [0] + [b for b in range(1, n) if ph[b] != ph[b - 1]] + [n]
    segs = [(cuts[k], cuts[k + 1], int(ph[cuts[k]])) for k in range(len(cuts) - 1)]
    cur = segs[0][2]; main = np.full(n, cur); phase = main.copy(); inserts = []; an = []; k = 1
    while k < len(segs):
        a, b, o = segs[k]
        back = next((j for j in range(k + 1, len(segs)) if segs[j][2] == cur), None)
        if back is not None:                           # comes back to the main grid: an offset stretch
            z = segs[back][0]; phase[a:z] = o; an.append(dict(kind='offset', a=a, b=z, phase=o))
            f = a + (o - a) % 4; g = z + (cur - z) % 4           # first line of the stretch, first main line after it
            for x, kk in ((f, (o - cur) % 4), (g, (cur - o) % 4)):
                if kk and 0 <= x - kk and x < n: inserts.append((x - kk, x))   # the short bits that shift it, as phrases
            k = back + 1; continue
        q0, q1, ins = _gr_place(ev, strong, cur, o, a, e)
        after = [i for i in strong if q1 <= i < e - GR_EDGE]
        new_w = sum(ev[i] for i in after if (i - o) % 4 == 0); old_w = sum(ev[i] for i in after if (i - cur) % 4 == 0)
        if new_w > 0 and new_w >= 2 * old_w:
            cur = o; main[q1:] = o; phase[q1:] = o; inserts.append((q0, q1))
            an.append(dict(kind='insert', a=q0, b=q1, bars=ins, phase=o))
        else:
            an.append(dict(kind='unsure', a=q0, b=q1, bars=ins, phase=o))
        k += 1
    return dict(phase=phase, main=main, inserts=inserts, anomalies=an)


def _gr_place(ev, strong, old, new, a, end):
    """Where the extra bars of a shift from phase `old` to `new` sit: just before the new-grid line q that best
    splits the strong changes into on-the-old-grid before q and on-the-new-grid from q on, plus the change at q."""
    k = (new - old) % 4
    last_old = max([i for i in strong if i < a + 4 and (i - old) % 4 == 0] or [a - 1])
    w = {i: ev[i] for i in strong if last_old < i < end}
    fit = lambda q: (sum(v for i, v in w.items() if i < q and (i - old) % 4 == 0)
                     + sum(v for i, v in w.items() if i >= q and (i - new) % 4 == 0) + ev[q])
    cands = [q for q in range(last_old + 1, end - GR_EDGE) if (q - new) % 4 == 0 and q - k >= 0]
    if not cands: return a, a + k, k
    q = max(cands, key=lambda q: (round(fit(q), 6), -q))
    return q - k, q, k


def phrase_starts(bc, be, bf, edges_out=None, grid=None):
    """Phrase changes from per-bar chroma `bc`, energy `be` and timbre + band levels `bf` (13 MFCCs, then log energy
    in 20-150, 150-600, 600-3000, 3000-11025 Hz). Returns (clear, subtle): start bars, clear starting with 0.
    Evidence at a bar line: its novelty plus how much a band's level jumps (6 dB = 1, capped at PH_CAP).
    The start bars of a lead-in and of a tail (sections that aren't phrases, see above) go to `edges_out`.
    Phrase starts (after a lead-in) only fall on the track's 16-beat grid from grid16() (pass `grid` to reuse one);
    the extra bars of a grid anomaly are a phrase of their own, at no cost."""
    N = len(bc); s, e = _ph_body(bf)
    if e - s < 2: return [0], []
    ev = _ph_evidence(bc, be, bf)[:e]
    n = e                                   # from here on, bars count from the track's start (the fade-in included)
    if grid is None: grid = grid16(bc, be, bf)
    gph, ins = grid['phase'], {(a, b) for a, b in grid['inserts']}
    allowed = lambda x: (x - gph[x]) % 4 == 0 or any(x in ab for ab in ins)    # a phrase starts on the 16-beat grid

    def cost(L, first, last):
        """(cost, lead-in bars, tail bars) of a phrase of L bars, or None if L can't be one."""
        if last:                                                  # a full phrase plus a tail; under 8 bars all tail
            q = max([x for x in PH_FULL if x <= L] or [0])
            if first: return 0., 0, L - q                         # the whole track is one stretch
            if L - q >= 8: return None
            return (0. if L - q == 0 or q < 8 else PH_LAST), 0, L - q
        if not first: return (PH_LEN[L], 0, 0) if L in PH_LEN else None
        # the first phrase may follow a lead-in: the faded-in head, plus up to 7 more bars
        opts = [(PH_LEN[L - p] + (0. if p <= s else PH_PICK[p - s]), p, 0)
                for p in range(0, s + 8) if L - p in PH_LEN and L - p >= 4]
        return min(opts) if opts else None

    best = np.full(n + 1, -1e9); prev = np.full(n + 1, -1); info = [None] * (n + 1); best[0] = 0
    for x in range(1, n + 1):
        for s0 in range(max(0, x - PH_MAXL - s - 8), x):
            if best[s0] < -1e8: continue
            if x < n and not allowed(x): break
            c = (0., 0, 0) if (s0, x) in ins else cost(x - s0, s0 == 0, x == n)
            if c is None: continue
            v = best[s0] - c[0] + (ev[x] - PH_LAM if x < n else 0)
            if v > best[x]: best[x] = v; prev[x] = s0; info[x] = c
    clear = []; x = n; lead = tail = 0
    while x > 0 and prev[x] >= 0:
        if prev[x] == 0: lead = info[x][1]
        if x == n: tail = info[x][2]
        x = int(prev[x]); clear.append(x)
    clear = sorted(c for c in clear if c > 0)
    marks = [lead] + clear; subtle = []
    for k, a in enumerate(marks):
        z = marks[k + 1] if k + 1 < len(marks) else n - tail
        for i in range(a + 1, z - 3):
            if i - a < 4 or (i - gph[i]) % 4: continue
            if ev[i] >= PH_SUB and ev[i] >= ev[max(0, i - 2):i + 3].max() - 1e-9: subtle.append(i)
    # lead-in and tail; one that is itself 8/16/32/64 bars long is shown as a phrase
    out = list(clear)
    if lead > 0:
        out.append(lead)
        if lead not in PH_FULL and edges_out is not None: edges_out.append(0)
    tb = n - tail
    if lead < tb < N and (tail or n < N):
        out.append(tb)
        if (N - tb) not in PH_FULL and edges_out is not None: edges_out.append(tb)
    return [0] + sorted(set(x for x in out if x > 0)), subtle


def phrases_score(t, lens=LENS_APP, fixed_grid=False, subtle_out=None, edges_out=None):
    """score.py's per-track loop: phrase boundaries at each length (chroma etc. are recomputed by merge below).

    Change from score.py (agreed 18 Dec 2026): the 4/8/16/32-bar sections are cut at the detected phrase changes
    first, then split into that length inside each phrase, so no section straddles two phrases. score.py laid a
    fixed grid over the whole track from one offset; fixed_grid=True keeps that, for comparison.
    The phrase changes come from phrase_starts() (20 Dec 2026); fixed_grid=True keeps score.py's segment() too.
    Only clear phrase changes cut sections; the subtle ones (drawn as a dashed mark) are added to `subtle_out`."""
    bars = np.array(t['bars']); bc = np.array(t['barC']); be = np.array(t['barE'])
    nov = np.zeros(len(bars))
    for i in range(4, len(bars) - 4):
        a = bc[i - 4:i].mean(0); b = bc[i:i + 4].mean(0)
        nov[i] = np.linalg.norm(a / (a.sum() + 1e-9) - b / (b.sum() + 1e-9)) * 3 + abs(np.log((be[i:i + 4].mean() + 1e-4) / (be[i - 4:i].mean() + 1e-4)))
    ph = {}
    bf = np.array(t['barF']); o8 = int(np.argmax([nov[o::8].sum() for o in range(8)]))
    edges = []
    if fixed_grid: found, subtle = segment(bc, be, bf, o8)[0], set()
    else:
        found, subtle = phrase_starts(bc, be, bf, edges)
        if subtle_out is not None: subtle_out.extend(int(x) for x in subtle)
        if edges_out is not None: edges_out.extend(int(x) for x in edges)
    lead_end = found[1] if 0 in edges and len(found) > 1 else 0
    tail_at = max([x for x in edges if x > 0] or [len(bars)])
    is_edge = lambda b: b < lead_end or b >= tail_at
    for L in lens:
        if L in ('auto', 'auto4') or not fixed_grid:
            SPL = 16 if L == 'auto' else 4 if L == 'auto4' else L
            det = found; starts = []
            for k, s0 in enumerate(det):
                e0 = det[k + 1] if k + 1 < len(det) else len(bars)
                x = s0
                while True:
                    starts.append(x)
                    if e0 - (x + SPL) >= min(4, SPL): x += SPL
                    else: break
            detset = set(det)
        else:
            off = int(np.argmax([nov[o::L].sum() for o in range(L)]))
            if L == 4: off = o8 % 4
            if L in (16, 32): off = max(range(o8, L, 8), key=lambda o: nov[o::L].sum())
            starts = ([0] if off > 0 else []) + list(range(off, len(bars), L))
        lst = []
        for k, s in enumerate(starts):
            e = starts[k + 1] if k + 1 < len(starts) else len(bars)
            if e - s < 2 and lst and not is_edge(s): lst[-1]['b1'] = e; continue
            w = be[s:e] + 1e-6
            c = (bc[s:e] * w[:, None]).sum(0) / w.sum()
            p = notes_score(c); r, sn, _ = scale_score(p)
            lst.append(dict(b0=s, b1=e, sub=int(L in ('auto', 'auto4') and s not in detset), edge=int(is_edge(s)), t0=float(bars[s]),
                            t1=float(bars[e]) if e < len(bars) else t['dur'],
                            chroma=[round(x, 3) for x in (c / (c.max() + 1e-9))], tonal=round(tonal(c), 2),
                            scale=N[r] + ' ' + sn, chord=chord(p), energy=round(float(be[s:e].mean()), 4)))
        ph[str(L)] = lst
    return ph


# --- merge_stable.py, unchanged ------------------------------------------------------------------------------------
SC_MERGE = SC_SCORE


def notes_merge(c):
    s = np.clip(c - np.median(c), 0, None); return s / (s.sum() + 1e-9)


def scale_merge(p):
    best = None
    for r in range(12):
        for n, iv in SC_MERGE.items():
            m = np.zeros(12); m[[(r + i) % 12 for i in iv]] = 1
            s = (p * m).sum() + .01 * (p[r] + .5 * p[(r + 7) % 12]) + .1 * PRIOR[n]
            if best is None or s > best[0]: best = (s, r, n)
    return N[best[1]] + ' ' + best[2]


def merge(phrases, v):
    """merge_stable.py's per-track step. `v` is the beats_stable record. Returns (R, phrases) with phrases updated in place."""
    R = np.array(v['R'], float)
    low = R[:, 0, :]; K = np.zeros(12)
    low = np.clip(low - K, 0, None)
    nb = np.maximum(np.roll(low, 1, 1), np.roll(low, -1, 1))
    keep = np.where(low >= nb, 1.0, np.clip((low / (nb + 1e-9) - 0.6) / 0.4, 0, 1))
    R[:, 0, :] = low * keep
    for L, ph in phrases.items():
        for p in ph:
            seg = R[p['b0'] * 4:p['b1'] * 4]
            if len(seg) == 0: continue
            c = np.clip(seg - np.median(seg, 2, keepdims=True), 0, None).sum((0, 1))
            p['chroma'] = [round(x, 3) for x in c / (c.max() + 1e-9)]
            pn = notes_merge(c); p['scale'] = scale_merge(pn); p['chord'] = chord(pn); cn = c / (c.max() + 1e-9)
            sm = np.zeros(12, int)
            sm[[(N.index(p['scale'].split(' ')[0]) + i) % 12 for i in SC_MERGE[p['scale'].split(' ', 1)[1]]]] = 1
            p['mask'] = np.maximum(sm, (cn >= .08).astype(int)).tolist()
    return np.round(R, 1).tolist(), phrases


# --- what the app stores ----------------------------------------------------------------------------------------------
def downsample_curve(curve, n=90):
    """The mockup draws ~90 bars per track. Mean of equal slices of the 0.5 s energy curve, one decimal."""
    c = np.asarray(curve, float)
    if len(c) == 0: return []
    edges = np.linspace(0, len(c), min(n, len(c)) + 1).astype(int)
    return [round(float(c[a:b].mean()), 1) for a, b in zip(edges[:-1], edges[1:]) if b > a]


def bands_overview(wf, n=120):
    """120 columns of [low, mid, high], each the mean of its frames (a max would sit at the top everywhere)."""
    if not wf: return None
    L = len(wf['lo']); edges = np.linspace(0, L, n + 1).astype(int)
    return [[int(round(float(np.mean(wf[k][a:max(b, a + 1)])))) for k in ('lo', 'mi', 'hi')] for a, b in zip(edges[:-1], edges[1:])]


def waveform_detail(wf):
    """Full-resolution bands (43 values a second each) as base64 bytes, for the zoomed now-playing waveform."""
    if not wf: return None
    import base64
    return dict(rate=round(float(wf['rate']), 4), **{k: base64.b64encode(np.asarray(wf[k], np.uint8).tobytes()).decode() for k in ('lo', 'mi', 'hi')})


def build(result):
    """result = one analyse_track() record from pipeline/djg_fast.py. Returns (summary, key_candidates, detail)."""
    raw, bst, en = result['raw'], result['beats_stable'], result['energy']
    keys = key_candidates(np.array(raw['G']))
    subtle = []
    phrases = phrases_score(raw, subtle_out=subtle)
    R, phrases = merge(phrases, bst)
    summary = dict(
        duration=round(raw['dur'], 2),
        bpm=round(raw['bpm'], 1),                 # beat-grid BPM (key pipeline), what bars and phrases are built on
        bpm_energy=round(float(en['bpm']), 1),    # energy model's own tempo vote (data model F2: both are kept)
        key=keys[0]['name'], camelot=keys[0]['camelot'],
        tuning=bst['tuning'], tconf=bst['tconf'],
        energy=en['energy'], energy_low=en['energy_low'], energy_peak=en['energy_peak'],
        ingredients=en['ingredients_0to1'],
        curve=downsample_curve(en['curve']),
        bands=bands_overview(result.get('waveform')),   # 120 columns of [low, mid, high] 0-255, for small waveforms
    )
    detail = dict(
        bars=[round(b, 3) for b in raw['bars']], beats=bst['beats'], peaks=raw['peaks'],
        phrases=phrases, phrase_subtle=subtle, R=R, kick_notes=bst['kick'],
        energy_curve=en['curve'], energy_step_s=en['curve_step_s'], kick=en['kick'], tension=en['tension'],
        waveform=waveform_detail(result.get('waveform')),
    )
    return summary, keys, detail
