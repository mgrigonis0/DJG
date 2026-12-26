"""Representation + grid -> intro, breakdowns, buildups and drops. Reads only those two files, never the audio.

    python sections.py representation.json grid.json [sections.json]

Everything is judged per 4-beat block, against what is usual in this track's own full groove (the blocks with both kick and bass).
    intro      from the start until the full groove, or the first breakdown, whichever comes first
    breakdown  at least 4 blocks without the kick, that end with kick and bass back
    buildup    the last 2 to 16 blocks before kick and bass are back together, if drums or highs clearly grow in them,
               or if the drums are already back and only the bass is held back. Where nothing grows, no buildup is written down
    drop       the first block with kick and bass back together. A moment, not a stretch
    outro      from where layers that normally play leave and do not come back
Less sure, for what is left between those:
    breakdown  at least 4 blocks where kick, bass, snare or hats are missing or much quieter, and a drop where they come back
    buildup    2 or 3 blocks without a kick while the snare gets busier, if another part starts after it, and a drop there
Not written down: other short gaps in the kick (a fill).
The thresholds were set on eight tracks; the added marks have not been checked by ear."""
import base64, json, sys, zlib
import numpy as np

FEWEST = 4                                                               # blocks without a kick to be a breakdown
LONGEST = 16                                                             # blocks a buildup can last
P = lambda d: 10 ** (np.asarray(d, float) / 10)
dB = lambda p: 10 * np.log10(np.maximum(p, 1e-9))
HITS = ('kick', 'snare', 'hat', 'perc')


def kind(i):
    return 'kick' if i.startswith('kick') else 'snare' if i.startswith('snare') else 'hat' if 'hat' in i or 'cymbal' in i else 'perc'


def blocks(R, grid):
    """what each block holds"""
    if len(grid) != 1: raise SystemExit('one steady grid only, for now')
    T, beat = grid[0]['time'], 60 / grid[0]['bpm']; bar = 4 * beat; n = int((R['duration'] - T) / bar + .1); edge = T + np.arange(n + 1) * bar
    lv = {s['id']: s['level_db'] for s in R['drums']['sounds']}; at = lambda t: int((t - T + beat / 8) // bar)
    count, power = {k: np.zeros(n) for k in HITS}, {k: np.zeros(n) for k in HITS}; bass, voice = np.zeros(n), np.zeros(n)
    K = [(t, lv[i] + g) for t, i, g in R['drums']['hits'] if kind(i) == 'kick']; loud = np.median(sorted(v for _, v in K)[len(K) // 3:]) if K else 0.
    beats = [set() for _ in range(n)]
    for t, i, g in R['drums']['hits']:
        b, k, v = at(t), kind(i), lv[i] + g
        if 0 <= b < n:
            count[k][b] += 1; power[k][b] += P(v)
            if k == 'kick' and v > loud - 6: beats[b].add(int((t - T + beat / 8 - b * bar) / beat * 2))      # places in half beats, so a roll does not count for more
    def spread(out, a, z, v):
        for b in range(max(0, at(a)), min(n, at(z) + 1)): out[b] += max(0., min(z, edge[b + 1]) - max(a, edge[b])) / bar * v
    for q in R['notes']:
        if q['pitch'] < 48: spread(bass, q['time'], q['time'] + q['held'], P(q['db']))
    notes = np.zeros(n)
    for q in R['notes']:
        if q['pitch'] >= 48: spread(notes, q['time'], q['time'] + q['held'], P(q['db']))
    for v in R['vocals']: spread(voice, v['time'], v['time'] + v['length'], 1.)
    s = R['background']; raw = np.frombuffer(zlib.decompress(base64.b64decode(s['captures'])), np.uint8).reshape(-1, s['bands']); C = np.where(raw == 0, 0, P(s['db_zero'] + s['db_grain'] * raw))
    hz = 440 * 2 ** ((np.arange(s['bands']) + s['lowest_pitch'] - 69) / 12); ix = ((np.arange(len(C)) + .5) * s['step'] - T) // bar
    part = lambda lo, hi: np.array([C[ix == b][:, (hz >= lo) & (hz < hi)].sum(1).mean() if (ix == b).any() else 0 for b in range(n)])
    return dict(n=n, edge=edge, kicks=np.array([len(b) for b in beats], float), count=count, power=power, bass=bass, notes=notes, voice=voice, mids=part(250, 2500), highs=part(2500, 20000))


def close(on, gap):
    """fill holes of up to `gap` blocks inside a stretch"""
    on = on.copy()
    for a, b in runs(~on):
        if a > 0 and b < len(on) and b - a <= gap: on[a:b] = True
    return on


def runs(on):
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); return [[int(a), int(b)] for a, b in zip(e[::2], e[1::2])]


def measure(B):
    n = B['n']; usual = np.median(B['kicks'][B['kicks'] > 1]) if (B['kicks'] > 1).any() else 4.
    kick = B['kicks'] >= .6 * usual
    pair = np.array([B['bass'][b:b + 2].max() for b in range(n)])                    # bass lines often rest every other block
    ref = np.percentile(B['bass'][kick] if kick.any() else B['bass'], 80); bass = (pair > ref * P(-9)) & (B['bass'] > ref * P(-14))
    full = kick & bass
    if full.sum() < 8: full = kick
    tops = B['power']['snare'] + B['power']['hat'] + B['power']['perc']; cnt = B['count']['snare'] + B['count']['hat'] + B['count']['perc']
    rel = lambda x, lo: np.clip(dB(x) - np.median(dB(x)[full]), lo, 6)
    drums = rel(tops, -20); highs = rel(B['highs'], -20); dense = np.clip(cnt / max(1, np.median(cnt[full])), 0, 2) - 1
    snare = rel(B['power']['snare'], -20)
    k_rel = dB(B['power']['kick']) - np.median(dB(B['power']['kick'])[full])
    kick = kick & ~((close(drums < -6, 1)) & (k_rel < -1) & (B['kicks'] < usual + .5) & (np.array([k_rel[max(0, b - 1):b + 2].mean() for b in range(n)]) < -2))      # with the drums stripped, weak 'kicks' are bass notes taken for kicks
    kick = kick & ~close(~bass & (drums < -8), 1)                                     # the kick alone, with bass and other drums gone, is no groove either
    full = full & kick
    # how much is missing against the full groove, in dB over the layers that normally play in this track. 3 dB less is nothing, over 12 dB more is no worse
    short = {}
    for name, x in (('kick', B['power']['kick']), ('bass', B['bass']), ('snare or clap', B['power']['snare']), ('hats', B['power']['hat'])):
        v = dB(x) - np.median(dB(x)[full]) if full.any() else np.zeros(n)
        if (v[full] > -7).mean() >= .75: short[name] = np.clip(-v - 3, 0, 12)
    if 'kick' in short: short['kick'][~kick] = 12
    if 'bass' in short: short['bass'] = np.minimum(short['bass'], np.r_[short['bass'][1:], 12])                # a bass line that rests every other block
    return dict(short=short, kick=kick, bass=bass, full=full, drums=drums, highs=highs, dense=dense, snare=snare, low=dB(B['bass']) - dB(ref), active=drums / 10 + highs / 10 + dense)


def buildup(A, a, b, least=.7):
    """where, in the blocks a to b before a drop, activity steps up and stays up"""
    best = None
    for s in range(max(a + 2, b - LONGEST), b - 1):
        before, after = A[max(a, s - 8):s].mean(), A[s:b].mean(); step = after - before
        w = step * np.sqrt((s - max(a, s - 8)) * (b - s) / (b - max(a, s - 8)))
        if step > least and A[s:b].min() > before and (best is None or w > best[0]): best = (w, s, step)
    return best


def thin(short, n):
    """stretches where layers that normally play are missing: clearly at the core, its edges a little less clearly"""
    t = sum(short.values()) if short else np.zeros(n); out = []
    for a, b in runs(close(t >= 7, 1)):
        while a and (t[a - 1] >= 4.5 or (a > 1 and t[a - 2] >= 4.5 and t[a - 1] >= 1.5)): a -= 1
        while b < n and (t[b] >= 5 or any(b + k < n and t[b + k] >= 5 and t[b:b + k].min() >= 1.5 for k in (1, 2))): b += 1
        if out and a <= out[-1][1] + 1: out[-1][1] = max(b, out[-1][1])
        else: out.append([a, b])
    return out


def sections(R, grid):
    B = blocks(R, grid); M = measure(B); n = B['n']; kick, bass, A = M['kick'], M['bass'], M['active']; out = []; edge = B['edge']
    solid = lambda b: b + 4 <= n and kick[b] and bass[b] and kick[b:b + 4].sum() >= 3 and bass[b:b + 4].sum() >= 3
    whole = [b for b in range(n) if solid(b) and M['drums'][b:b + 4].mean() > -6 and M['drums'][b] > -8 and M['low'][b] > -7 and dB(P(M['low'][b:b + 4]).mean()) > -6]
    add = lambda what, a, b, **k: out.append(dict(what=what, block=a + 1, start=round(float(edge[a]), 2), **({} if b is None else dict(blocks=b - a, end=round(float(edge[b]), 2))), **k))
    def came(b, a=None):
        """what is there after b that was not before"""
        lo = max(0, b - 2 if a is None else a); r = []
        for name, x, need in (('kick', B['power']['kick'], 6), ('bass', B['bass'], 8), ('snare or clap', B['power']['snare'], 6), ('hats', B['power']['hat'], 6), ('percussion', B['power']['perc'], 8)):
            u, v = dB(x[lo:b].mean()) if b > lo else -90, dB(x[b:b + 4].mean())
            if v - u >= need and v > -30: r.append(name)
        return r
    first = whole[0] if whole else 0
    if first and M['drums'][first - 1] > -3 and B['kicks'][first - 1] == 2: first -= 1                # it starts with a gap in the kick
    # stretches without the kick
    gone = [r for r in runs(~kick)]; joined = []
    for a, b in gone:                                                    # one block of kick inside a breakdown is a hit or a roll, not the groove
        if joined and a - joined[-1][1] <= 1 and (b - a >= 2 or joined[-1][1] - joined[-1][0] >= 4) and b - joined[-1][0] >= 5: joined[-1][1] = b
        else: joined.append([a, b])
    lead = 0
    while lead < n and not kick[lead]: lead += 1
    last_full = max([b for b in range(n) if solid(b)], default=0)
    breaks = [(a, b) for a, b in joined if a > lead and b - a >= FEWEST and b <= last_full]
    if breaks and 0 <= breaks[0][0] - first < 16: first = breaks[0][0]                                # the groove starts and stops again: still the intro
    intro_end = min([first] + [a for a, _ in breaks]) if whole else 0
    if intro_end >= 2: add('intro', 0, intro_end, why=f"until {'the first breakdown' if breaks and intro_end == breaks[0][0] else 'kick, bass and the other drums are all in'}")
    drops = {}
    if lead >= 8 and solid(lead):                                        # a track that opens without a kick: its first kick can be a drop
        u = buildup(A, 0, lead) or buildup(M['highs'] / 10, 0, lead, .5); first = lead; out[:] = []
        s = u[1] if u else lead; add('intro', 0, s, why='no kick yet')
        if u: add('buildup', s, lead, why='more drums or highs')
        drops[lead] = 'the kick comes in after ' + ('the buildup' if u else 'the intro'); intro_end = -1
    def fill(a, b):
        """a break often starts with a block or two of drum fill: it begins where the drums really thin out"""
        D = M['drums']; return next((a + k for k in (1, 2) if b - a - k >= FEWEST and D[a:a + k].min() > -8 and D[a:a + k].min() - D[a + k:a + k + 4].max() >= 6), a)
    for a, b in breaks:
        a = fill(a, b); d = next((x for x in range(b, min(n, b + LONGEST + 1)) if solid(x)), None)                  # kick and bass both back
        later = d is not None and d > b
        if d is None: d = b
        rest = M['drums'][a:b].mean() > -4 and bass[a:b].mean() > .6                                    # only the kick is held back
        u = None if rest else buildup(A, a, b)
        busier = bool(rest and B['count']['snare'][a:b].mean() >= 1.4 * max(1, B['count']['snare'][max(0, a - 8):a].mean()))
        s = (a if busier else b) if rest else (u[1] if u else b)
        tail = next((k for k in range(s - a) if B['kicks'][s - 1 - k] < 3), s - a)
        if rest and not busier: add('breakdown', a, b, why='only the kick is out or halved, and nothing builds', sure=False)
        elif s - a >= 2: add('breakdown', a, s, why=('only the kick is left' if B['kicks'][a:s].mean() >= 3 and M['drums'][a:s].mean() < -8 and bass[a:s].mean() < .3 else 'no kick') + ('' if bass[a:s].mean() > .5 else ', no bass') + ('' if M['drums'][a:s].mean() > -8 else ', hardly any other drums') + (f', the kick alone is back for the last {tail} blocks' if 2 <= tail < s - a and s == b and B['kicks'][a] < 3 else ''))
        elif s > a: s = a
        if later: add('buildup', s, d, why='drums come back, bass still held back')
        elif busier: add('buildup', s, d, why='only the kick is held back, and the snare gets busier')
        elif u: add('buildup', s, d, why='more ' + (' and '.join([w for w, x in (('drums', M['drums']), ('highs', M['highs'])) if x[s:b].mean() - x[max(a, s - 8):s].mean() > 4]) or 'drum hits'))
        drops[d] = 'back after ' + ('the buildup' if later or busier or u else 'the breakdown, without a buildup')
    if whole and first == intro_end and first >= 2 and not any(abs(first - d) < 4 for d in drops) and not any(a == first for a, _ in breaks): drops[first] = 'the full groove starts'
    # what is left between those: thinner stretches, short buildups into a new part, and the ending. All less sure
    near = lambda b: next((q for q in (b, b + 1, b - 1) if q % 4 == 0), b)                                # parts usually start 4 blocks apart
    taken = np.zeros(n + 1, bool); taken[:max(first, 0)] = True
    for o in out: taken[o['block'] - 1:o['block'] - 1 + o['blocks']] = True
    weak = {}; T = thin(M['short'], n); end = n
    while end and B['kicks'][end - 1] == 0 and B['mids'][end - 1] < 1e-4 * np.median(B['mids']): end -= 1            # silence
    tail = next((a for a, b in T if b >= end - 1 and b - a >= FEWEST and a > last_full - 24 and not taken[a:b].any()), None)
    if tail is not None: tail = near(tail)
    for a, b in T:
        if tail is not None and b > tail: b = tail
        while a < b and taken[a]: a += 1
        while b > a and taken[b - 1]: b -= 1
        if b - a < FEWEST or taken[a:b].any(): continue
        a, b = (a if a and taken[a - 1] else near(a)), (b if taken[b] else near(b))
        if b - a < FEWEST or any(abs(a - d) <= 1 for d in drops): continue
        miss = [k for k, v in M['short'].items() if v[a:b].mean() >= 4]
        if not miss: continue
        add('breakdown', a, b, why='thinner, with less ' + ' and '.join(miss), sure=False); taken[a:b] = True
        if b < n and not taken[b] and b != tail: weak[b] = 'back after a thinner part'
    layer = lambda b, k: dB(k[b:b + 4].mean())
    for a, b in gone:
        if b - a not in (2, 3) or a < 8 or b + 4 > n or taken[max(0, a - 1):b + 1].any() or not solid(b): continue
        busier = B['count']['snare'][a:b].mean() >= 1.4 * max(1, B['count']['snare'][a - 8:a].mean())
        new = [k for k, x in (('bass', B['bass']), ('snare or clap', B['power']['snare']), ('hats', B['power']['hat']), ('percussion', B['power']['perc']), ('notes', B['notes'])) if max(layer(a - 4, x), layer(b, x)) > -30 and abs(layer(b, x) - layer(a - 4, x)) >= 6]
        if busier and new: add('buildup', a, b, why='a short one: the kick is out and the snare gets busier', sure=False); weak[b] = 'a new part starts, with other ' + ' and '.join(new)
    if tail is not None and tail < n: add('outro', tail, end, why='layers leave and do not come back: ' + ', '.join(k for k, v in M['short'].items() if v[tail:end].mean() >= 4))
    drops.update({b: w for b, w in weak.items() if not any(abs(b - d) <= 1 for d in drops)})
    for d, why in sorted(drops.items()):
        c = came(d)
        j = dB((B['power']['kick'] + B['bass'])[d:d + 4].mean()) - dB((B['power']['kick'] + B['bass'])[max(0, d - 2):d].mean()) if d else 0.
        add('drop', d, None, why=why, comes_in=c, sure=bool(d not in weak and 'after' in why and not any('blocks' in o and o.get('sure') is False and o['block'] + o['blocks'] == d + 1 for o in out) and (j >= 6 or len(c) >= 2)))
    for o in out: o.setdefault('sure', True)
    return sorted(out, key=lambda o: (o['block'], o['what'] != 'drop')), B, M


if __name__ == '__main__':
    S, B, M = sections(json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))); mm = lambda t: f'{int(t // 60)}:{t % 60:04.1f}'
    for s in S: print(f"{s['what']:10} {mm(s['start']):>7} {'-' + mm(s['end']) if 'end' in s else '':8} block {s['block']:3} {str(s.get('blocks', '')):>3}  {'' if s['sure'] else 'less sure; '}{s['why']}{'; in: ' + ', '.join(s['comes_in']) if s.get('comes_in') else ''}")
    if len(sys.argv) > 3: json.dump(S, open(sys.argv[3], 'w'), indent=1)
