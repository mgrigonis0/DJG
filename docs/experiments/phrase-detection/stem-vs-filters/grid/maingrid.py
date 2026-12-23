"""One main 16-beat grid per track, with anomalies classified as:
  offset  - a stretch off the main grid that later comes back to it (shifts add up to a whole 16-beat step)
  switch  - a permanent change of the main grid: after it, strong changes AND phrase marks both favour the new grid
  unsure  - a shift the strong changes favour but the phrase marks don't (or the reverse): main grid kept
Built on piecewise2() from anomviz.py (Viterbi over the 4 bar phases, edges ignored, 2 supporting changes)."""
import numpy as np, json, os
exec(open('/home/user/stemtest/anomviz.py').read().split("if __name__")[0])

def strong_peaks(ev):
    pk = peaks(ev); return sorted(sorted(pk, key=lambda i: -ev[i])[:max(10, len(pk) // 2)])

def main_grid(t):
    ev, body = current_evidence(t); n = len(ev); ph, an = piecewise2(ev, body)
    sp = strong_peaks(ev)
    cl, _ = P.phrase_starts(np.array(t['barC']), np.array(t['barE']), np.array(t['barF']), []); cl = [c for c in cl if c > 0]
    hit = lambda L, o, a, b: sum(1 for i in L if a <= i < b and (i - o) % 4 == 0)
    cuts = [0] + an + [n]; segs = [(cuts[k], cuts[k + 1], int(ph[cuts[k]])) for k in range(len(cuts) - 1)]
    main = np.full(n, segs[0][2]); events = []; k = 1; cur = segs[0][2]
    while k < len(segs):
        a, b, o = segs[k]
        # does the grid come back to the current main phase later? -> offset stretch up to the return
        back = next((j for j in range(k + 1, len(segs)) if segs[j][2] == cur), None)
        if back is not None:
            events.append(dict(kind='offset', a=a, b=segs[back][0], phase=o)); main[a:] = cur; k = back + 1; continue
        # no return: compare the new grid with the current one over the rest of the track
        sn, so = hit(sp, o, a, n), hit(sp, cur, a, n); mn, mo = hit(cl, o, a, n), hit(cl, cur, a, n)
        info = dict(a=a, b=n, phase=o, strong_new=sn, strong_old=so, marks_new=mn, marks_old=mo)
        if sn > so and mn > mo:
            events.append(dict(kind='switch', **info)); cur = o; main[a:] = o
        else:
            events.append(dict(kind='unsure', **info)); main[a:] = cur
        k += 1
    return dict(ev=ev, body=body, main=main, events=events, strong=sp, marks=cl, n=n)

def scores(t, g):
    """share of strong changes and phrase marks on the main grid (offset stretches count on their own grid)"""
    n = g['n']; eff = g['main'].copy()
    for e in g['events']:
        if e['kind'] == 'offset': eff[e['a']:e['b']] = e['phase']
    on = lambda L: np.mean([(i - eff[i]) % 4 == 0 for i in L]) if L else 1.0
    return on(g['strong']), on(g['marks'])

UNSURE, OFFS = (255, 165, 40), (255, 0, 220)

def draw_main(d, img, x0, y0, W, H, t, z, g, b0, b1, label_bars):
    bars = np.append(np.array(t['bars']), t['dur']); n = g['n']; ev = g['ev']; main = g['main']
    T0, T1 = bars[b0], bars[min(b1, n)]; X = lambda tt: x0 + (tt - T0) / (T1 - T0) * W
    ft = z['ft']; m = (ft >= T0) & (ft < T1); cols = np.linspace(0, m.sum(), W + 1).astype(int)
    lo = z['cheap'][1][m] + z['cheap'][5][m]; mi = z['cheap'][2][m]; full = z['cheap'][4][m]; ref = np.percentile(z['cheap'][4], 98)
    offs = [e for e in g['events'] if e['kind'] == 'offset']
    for e in offs:                                    # shade the offset stretch
        xa, xb = max(x0, X(bars[e['a']])), min(x0 + W, X(bars[e['b']]))
        if xb > xa: d.rectangle([xa, y0, xb, y0 + H], fill=(60, 20, 55))
    for x in range(W):
        a, b = cols[x], max(cols[x] + 1, cols[x + 1]); f = full[a:b].mean() + 1e-12
        amp = min(1, np.sqrt(f / ref)) * H / 2; r = lo[a:b].mean() / f; gg = mi[a:b].mean() / f
        col = tuple(int(c) for c in np.clip(np.array(WAVE_HI) * (1 - r - gg) + np.array(WAVE_LO) * r * 1.4 + np.array(WAVE_MI) * gg, 0, 255))
        d.line([(x0 + x, y0 + H / 2 - amp), (x0 + x, y0 + H / 2 + amp)], fill=col)
    in_off = lambda b: any(e['a'] <= b < e['b'] for e in offs)
    def dashed(x, col, w=1):
        for yy in range(int(y0), int(y0 + H), 8): d.line([(x, yy), (x, yy + 4)], fill=col, width=w)
    for b in range(b0, min(b1, n)):
        if (b - main[b]) % 4 == 0:
            if in_off(b): dashed(X(bars[b]), GRID, 2)
            else: d.line([(X(bars[b]), y0), (X(bars[b]), y0 + H)], fill=GRID, width=2)
            if label_bars: d.text((X(bars[b]) + 2, y0 + H + 1), str(b + 1), fill=(150, 170, 220), font=F(10))
        for e in offs:
            if e['a'] <= b < e['b'] and (b - e['phase']) % 4 == 0:
                d.line([(X(bars[b]), y0), (X(bars[b]), y0 + H)], fill=OFFS, width=2)
        for e in g['events']:
            if e['kind'] == 'unsure' and b >= e['a'] and (b - e['phase']) % 4 == 0: dashed(X(bars[b]), UNSURE)
    pk = peaks(ev); emax = max(ev[pk].max(), 1e-9)
    eff = lambda b: next((e['phase'] for e in offs if e['a'] <= b < e['b']), main[b])
    for b in pk:
        if b0 <= b < b1:
            h = ev[b] / emax * (H * .55)
            d.line([(X(bars[b]), y0 + H), (X(bars[b]), y0 + H - h)], fill=ON if (b - eff(b)) % 4 == 0 else OFF, width=4)
    for c in g['marks']:
        if b0 <= c < b1: d.polygon([(X(bars[c]) - 5, y0 - 9), (X(bars[c]) + 5, y0 - 9), (X(bars[c]), y0 - 2)], fill=(235, 235, 235))
    for e in g['events']:
        if not (b0 <= e['a'] < b1): continue
        col = {'offset': OFFS, 'switch': OFFS, 'unsure': UNSURE}[e['kind']]
        k_ = e['kind']
        if k_ == 'offset': txt = f"OFFSET STRETCH {mmss(bars[e['a']])}-{mmss(bars[e['b']])}, then back on the main grid"
        elif k_ == 'switch':
            txt = f"{e.get('ins', '')} EXTRA BARS {mmss(bars[e['a']])}-{mmss(bars[e['b']])}, then the grid carries on from {mmss(bars[e['b']])}"
            d.rectangle([X(bars[e['a']]), y0, X(bars[e['b']]), y0 + H], outline=OFFS, width=2)
        else: txt = f"UNSURE at {mmss(bars[e['a']])}: change evidence after it, new grid {e.get('new_w')} vs old {e.get('old_w')}"
        d.line([(X(bars[e['a']]), y0 - 2), (X(bars[e['a']]), y0 + H + 2)], fill=col, width=3)
        tw = d.textlength(txt, font=F(12)); xt = X(bars[e['a']]) + 5
        if xt + tw > x0 + W: xt = X(bars[e['a']]) - 5 - tw
        d.rectangle([xt - 2, y0 + 1, xt + tw + 2, y0 + 16], fill=BG); d.text((xt, y0 + 2), txt, fill=col, font=F(12))

def sheet(uid, W=1400):
    t = json.load(open(f'/home/user/stemtest/raw/{uid}.json')); z = np.load(f'/home/user/stemtest/out2/{uid}.npz'); g = main_grid2(t)
    n = g['n']; H1, H2 = 70, 120; ev_ = g['events']
    img = Image.new('RGB', (W, 64 + H1 + 40 + len(ev_) * (H2 + 56)), BG); d = ImageDraw.Draw(img)
    d.text((10, 8), t['name'], fill=(235, 235, 235), font=F(16))
    d.text((10, 30), 'blue = main 16-beat grid (dashed where a stretch is off it)   pink = offset stretch / extra bars   orange dashed = the shift an unsure spot suggests   '
           'white triangles = phrase marks   green/red bars = strong changes on/off the grid', fill=(170, 170, 170), font=F(11))
    draw_main(d, img, 10, 64, W - 20, H1, t, z, g, 0, n, False); y = 64 + H1 + 44
    for e in ev_:
        b0, b1 = max(0, e['a'] - 20), min(n, e['b'] + (12 if e['kind'] == 'offset' else 24))
        d.text((10, y - 18), f'close-up: bars {b0 + 1}-{b1}', fill=(200, 200, 200), font=F(12))
        draw_main(d, img, 10, y, W - 20, H2, t, z, g, b0, b1, True); y += H2 + 56
    return img

# ---- where do the extra bars sit? ---------------------------------------------------------------------------------
# The Viterbi path switches phase as soon as the old grid stops earning evidence, which is the earliest possible
# point. The extra bars really sit just before the new grid's first clearly strong change: search the old grid's lines
# between the last strong change on the old grid and the first clearly strong change on the new grid, and put the
# insert where its start (an old grid line) and its end (k bars later, a new grid line) carry the most change.
def place_insert(ev, strong, old, new, a, end):
    """Change-point fit: the new grid starts at the new-grid line q that best splits the strong changes into
    'on the old grid' before q and 'on the new grid' from q on, plus the change at q itself (a phrase starts with
    a change). The k extra bars sit just before q."""
    k = (new - old) % 4
    last_old = max([i for i in strong if i < a + 4 and (i - old) % 4 == 0] or [a - 1])
    w = {i: ev[i] for i in strong if i > last_old and i < end}
    def F(q):
        return (sum(v for i, v in w.items() if i < q and (i - old) % 4 == 0) +
                sum(v for i, v in w.items() if i >= q and (i - new) % 4 == 0) + ev[q])
    cands = [q for q in range(last_old + 1, end - 4) if (q - new) % 4 == 0]
    if not cands: return a, a + k, k
    q = max(cands, key=lambda q: (round(F(q), 6), -q))         # ties: the earliest
    return q - k, q, k

def main_grid2(t):
    """main_grid(), then each non-offset shift is moved to where the extra bars sit, and the switch/unsure decision
    uses strong-change evidence after the insert only (phrase marks are reported, not used: they come from the same
    phrase finder that charges extra for 2-bar phrases, so they lean towards the old grid)."""
    g = main_grid(t); ev, n = g['ev'], g['n']; s, e = g['body']; out = []; cur = g['main'][0]
    for ev_ in g['events']:
        if ev_['kind'] == 'offset': out.append(ev_); continue
        p, q, k = place_insert(ev, g['strong'], cur, ev_['phase'], ev_['a'], n)
        after = [i for i in g['strong'] if q <= i < e - 4]
        new_w = sum(ev[i] for i in after if (i - ev_['phase']) % 4 == 0); old_w = sum(ev[i] for i in after if (i - cur) % 4 == 0)
        mk = lambda o: sum(1 for c in g['marks'] if c >= q and (c - o) % 4 == 0)
        kind = 'switch' if new_w >= 2 * old_w and new_w > 0 else 'unsure'
        out.append(dict(kind=kind, a=p, b=q, ins=k, phase=ev_['phase'], old=cur, new_w=round(new_w, 2), old_w=round(old_w, 2),
                        marks_new=mk(ev_['phase']), marks_old=mk(cur), moved_from=ev_['a']))
        if kind == 'switch': cur = ev_['phase']
    main = np.full(n, g['main'][0]); 
    for x in out:
        if x['kind'] == 'switch': main[x['b']:] = x['phase']
    g2 = dict(g); g2['events'] = out; g2['main'] = main; return g2
