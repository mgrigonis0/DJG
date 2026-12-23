import sys, json, glob, os, numpy as np
sys.path.insert(0, '/home/user/djg/app/backend'); import djg_backend.analysis.postprocess as P
fs = sorted(glob.glob('/home/user/fmatest/raw/*.json')) + sorted(glob.glob('/home/user/stemtest/raw/*.json'))
mm = lambda x: f'{int(x//60)}:{int(x%60):02d}'; rows = []
for f in fs:
    t = json.load(open(f)); bc, be, bf = (np.array(t[k]) for k in ('barC','barE','barF')); bars = np.array(t['bars'])
    g = P.grid16(bc, be, bf); ph = g['phase']; ev = P._ph_evidence(bc, be, bf); s, e = P._ph_body(bf)
    lvl = 10*np.log10(be+1e-9); m0 = int(np.argmax(lvl > np.median(lvl) - 20))      # first bar with music
    off = int((m0 - ph[m0]) % 4)                                                      # bars from the first grid line before it
    first_line = m0 + (4 - off) % 4
    pk = [i for i in P._gr_peaks(ev) if i >= m0]
    T = np.median(sorted(ev[pk])[-10:]) if pk else 1
    firststrong = next((i for i in pk if ev[i] >= .7 * T), None)
    cl, _ = P.phrase_starts(bc, be, bf, [], grid=g)
    name = t.get('name') or os.path.basename(f)[:8]
    rows.append((name, m0, off, first_line, firststrong, s))
    if off:
        print(f"{name[:34]:34s} music from bar {m0} ({mm(bars[m0])}), {(4-off)%4} bar(s) before the first grid line {mm(bars[first_line])}; "
              f"first strong change bar {firststrong} ({mm(bars[firststrong]) if firststrong is not None else '-'}) {'on grid' if firststrong is not None and (firststrong-ph[firststrong])%4==0 else 'OFF grid'}; body from bar {s}; first marks {[mm(bars[c]) for c in cl[:3]]}")
print(len(rows), 'tracks;', sum(1 for r in rows if r[2]), 'start off the grid')
