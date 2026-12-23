exec(open('/home/user/stemtest/grid8.py').read().split("if __name__")[0])
mmss = lambda x: f'{int(x // 60)}:{int(x % 60):02d}'
for lam in (0.25, 0.5, 1.0):
    print(f'\n== strong, 8s only, lam={lam}')
    for uid, name in NAMES.items():
        t, bc, be, bf = load(uid); bars = np.append(np.array(t['bars']), t['dur'])
        ev, w, T, strong, body = evidence(bc, be, bf)
        w = np.zeros(len(ev)); w[strong] = ev[strong]
        blocks, sc = grid8(w, T, body, lam, odd=1e9)
        starts = {b for b, L in blocks}; half = starts | {b + 2 for b, L in blocks if L == 4}
        on = np.mean([i in starts for i in strong]); on8 = np.mean([i in half for i in strong])
        ex = []
        for k, (b, L) in enumerate(blocks):
            if L == 4: continue
            a, z = extra_window(w, blocks, k, 0.25 * T)
            ex.append(f'{mmss(bars[a])}-{mmss(bars[z])}' if (a, z) != (b, b + L) else f'{mmss(bars[b])}-{mmss(bars[b+L])}')
        print(f'{name:17s} n={len(ex)} on16={on:.0%} on8={on8:.0%} ' + ', '.join(ex))
        if name == 'Mutsumi' and lam == 1.0:
            print('   Mutsumi strong changes not on a 16 line:', [mmss(bars[i]) + ('(8)' if i in half else '') for i in strong if i not in starts])
