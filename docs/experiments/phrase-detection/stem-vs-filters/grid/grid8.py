"""Grid of 8-beat units: the track is a chain of 16-beat blocks with an extra 8 (2 bars) allowed anywhere, at a cost.
A 16-beat block earns the change evidence at its first bar line; an extra 8 earns nothing and costs LAM x the track's
typical strong change (median of its 10 strongest, as grid16's switch cost). 4- and 12-beat pieces (1 or 3 bars) are
also allowed at twice that cost, to see whether any track needs them. The start (bar 0-3 of the body) and the end are free.
Experiment only; no tuning on hand-marked tracks."""
import sys, json, numpy as np
sys.path.insert(0, '/home/user/djg/app/backend')
import djg_backend.analysis.postprocess as P

NAMES = {'5e2d8df7': 'Austin Ato', 'bfa5f4ce': 'Blue Hawaii', '688044aa': 'Eden Burns', 'efced297': 'Enzo is Burning',
         'dc1da3ac': 'FJAAK', '6cf39823': 'Jam El Mar', '0bf5c893': 'Lazywax', '77205119': 'Masarima',
         'f892e413': 'Miss Kittin', 'ed2e3eff': 'Mutsumi', '4ba8e721': "O'Flynn", 'ca4a68fe': 'Plattenlieferant',
         'c9600174': 'Skee Mask', 'ed676072': 'Yere'}

def load(uid):
    t = json.load(open(f'/home/user/stemtest/raw/{uid}.json'))
    bc, be, bf = (np.array(t[k]) for k in ('barC', 'barE', 'barF'))
    return t, bc, be, bf

def evidence(bc, be, bf):
    ev = P._ph_evidence(bc, be, bf); s, e = P._ph_body(bf)
    e2 = ev.copy(); e2[:s + P.GR_EDGE] = 0; e2[max(0, e - P.GR_EDGE):] = 0
    pk = P._gr_peaks(e2); w = np.zeros(len(ev)); w[pk] = e2[pk]
    T = float(np.median(sorted(e2[pk])[-10:])) if len(pk) else 1.
    strong = sorted(sorted(pk, key=lambda i: -e2[i])[:max(10, len(pk) // 2)])
    return ev, w, T, strong, (s, e)

def grid8(w, T, body, lam=1.5, odd=2.0):
    """Best chain of blocks over the body. Returns list of (start, length_in_bars)."""
    s, e = body; n = e
    cost = {4: 0., 2: lam * T, 1: odd * lam * T, 3: odd * lam * T}
    best = np.full(n + 5, -np.inf); back = [None] * (n + 5)
    for b in range(s, min(s + 4, n)): best[b] = 0.; back[b] = (None, 0)
    for b in range(s, n):
        if best[b] == -np.inf: continue
        for L, c in cost.items():
            g = (w[b] if L == 4 else 0.) - c; x = min(b + L, n)
            if best[b] + g > best[x]: best[x] = best[b] + g; back[x] = (b, L)
    # end anywhere in the last 3 bars (a partial last block): take the best of best[n-3..n]
    endb = max(range(max(s, n - 3), n + 1), key=lambda x: best[x]); blocks = []; x = endb
    while back[x] and back[x][0] is not None: b, L = back[x]; blocks.append((b, L)); x = b
    return blocks[::-1], best[endb]

def lines(blocks):
    """16-beat lines (starts of 16-beat blocks) and the extras."""
    return [b for b, L in blocks if L == 4], [(b, L) for b, L in blocks if L != 4]

def extra_window(w, blocks, k, eps):
    """Where the k-th block (an extra piece) could sit with the score within eps of the best, keeping the rest."""
    b0, L0 = blocks[k]
    lo = blocks[k - 1][0] if k else blocks[0][0]          # it can slide over neighbouring 16s but not past other extras
    i = k - 1
    while i >= 0 and blocks[i][1] == 4: lo = blocks[i][0]; i -= 1
    j = k + 1; hi = b0 + L0
    while j < len(blocks) and blocks[j][1] == 4: hi = blocks[j][0] + blocks[j][1]; j += 1
    # positions p (on the grid before it) from lo to hi-L0 in steps of 4: lines before p keep old phase, after p shift
    def sc(p):
        return sum(w[x] for x in range(lo, p, 4)) + sum(w[x] for x in range(p + L0, hi - 3, 4))
    ps = list(range(lo + (b0 - lo) % 4, hi - L0 + 1, 4)); vals = {p: sc(p) for p in ps}
    top = max(vals.values()); ok = [p for p in ps if vals[p] >= top - eps]
    return min(ok), max(ok) + L0

if __name__ == '__main__':
    mmss = lambda x: f'{int(x // 60)}:{int(x % 60):02d}'
    for lam in (1.0, 1.5, 2.0):
        print(f'\n===== extra 8 costs {lam} x typical strong change =====')
        for uid, name in NAMES.items():
            t, bc, be, bf = load(uid); bars = np.append(np.array(t['bars']), t['dur'])
            ev, w, T, strong, body = evidence(bc, be, bf)
            blocks, sc = grid8(w, T, body, lam)
            L16, ex = lines(blocks)
            g = P.grid16(bc, be, bf); ph = g['phase']
            starts = {b for b, L in blocks}; on8 = np.mean([i in starts for i in strong])
            on16 = np.mean([(i - ph[i]) % 4 == 0 for i in strong])
            s, e = body
            agree = np.mean([(x - ph[x]) % 4 == 0 for x in L16])
            desc = []
            for k, (b, L) in enumerate(blocks):
                if L == 4: continue
                a, z = extra_window(w, blocks, k, 0.25 * T)
                desc.append(f'{L * 4}b at {mmss(bars[b])}-{mmss(bars[b + L])}' + (f' (anywhere {mmss(bars[a])}-{mmss(bars[z])})' if (a, z) != (b, b + L) else ''))
            gi = [f"{a_['kind']} {mmss(bars[a_['a']])}-{mmss(bars[a_['b']])}" for a_ in g['anomalies']]
            print(f'{name:17s} extras={len(ex)}  strong on grid: 8-model {on8:.0%} vs grid16 {on16:.0%}  16-lines agree w/ grid16 {agree:.0%}')
            for d_ in desc: print('     ', d_)
            if gi: print('      grid16:', '; '.join(gi))
