exec(open('/home/user/stemtest/grid8.py').read().split("if __name__")[0])
mmss = lambda x: f'{int(x // 60)}:{int(x % 60):02d}'
import sys
mode = sys.argv[1]
for lam in (0.25, 0.5, 1.0, 1.5):
    print(f'\n== {mode} lam={lam}')
    for uid, name in NAMES.items():
        t, bc, be, bf = load(uid); bars = np.append(np.array(t['bars']), t['dur'])
        ev, w, T, strong, body = evidence(bc, be, bf)
        if mode == 'strong': w = np.zeros(len(ev)); w[strong] = ev[strong]
        blocks, sc = grid8(w, T, body, lam)
        starts = {b for b, L in blocks}; on8 = np.mean([i in starts for i in strong])
        ex = []
        for k, (b, L) in enumerate(blocks):
            if L == 4: continue
            a, z = extra_window(w, blocks, k, 0.25 * T)
            ex.append(f'{L*4}b {mmss(bars[b])}' + (f' [{mmss(bars[a])}-{mmss(bars[z])}]' if (a, z) != (b, b + L) else ''))
        print(f'{name:17s} n={len(ex)} on={on8:.0%} ' + ', '.join(ex))
