"""Round 3: the per-grid work of pair_harmony fused into one numba function (no small numpy ops), and the 2-bar window
roughness computed lazily, only for the window pairs the Strict search actually visits."""
import numpy as np
from numba import njit
import fast2t as fast2
from fast2t import P, PRV, Track, jround

@njit(cache=True, fastmath=False)
def _relc(M, x, y, prop):
    # M: 12 x nx x ny
    m = M[0, x, y] / 12; r0 = M[1, x, y]
    if m == 0: c = prop * (m - r0)
    else: c = prop * (m - r0) / m
    return min(1.0, max(-1.0, c))

@njit(cache=True)
def _wcell(MA, WB, r, c, prop):
    # roughness of window r of A against window c of B, all 12 transpositions -> rel c
    m = 0.0; r0 = 0.0
    for z in range(36):
        w = WB[c, z]; m += MA[0, r, z] * w; r0 += MA[1, r, z] * w
    m /= 12
    cc = prop * (m - r0) / (m if m != 0 else 1.0)
    return min(1.0, max(-1.0, cc))

@njit(cache=True)
def _kth(buf, n, k):
    lo = 0; hi = n - 1
    while True:
        if lo == hi: return buf[lo]
        p = buf[(lo + hi) // 2]; i = lo; j = hi
        while i <= j:
            while buf[i] < p: i += 1
            while buf[j] > p: j -= 1
            if i <= j:
                t = buf[i]; buf[i] = buf[j]; buf[j] = t; i += 1; j -= 1
        if k <= j: hi = j
        elif k >= i: lo = i
        else: return buf[k]

@njit(cache=True)
def grid_harm(Msec, aeA, aeB, QA, QB, QAo, QBmin, POA, POB, oA, oB, fA, fB, chA, chB, smA, smB, sfA, sfB, PRV,
              MA, WBT, eA, eB, Wc, ra0, ran, cols, cofs, e0, mid, span, safe, pct, prop, km, ks):
    nx = aeA.shape[0]; ny = aeB.shape[0]
    s = np.empty((nx, ny)); kf = np.empty((nx, ny))
    for x in range(nx):
        for y in range(ny):
            C = _relc(Msec, x, y, prop)
            te = min(1.0, min(aeA[x], aeB[y]) / e0)
            bi = 0; bv = 1e18; mB = QBmin[y]
            for t in range(96):
                q = QAo[x, t]; qa = QA[x, q]
                if qa + mB > bv: break
                v = qa + QB[y, q]
                if v < bv or (v == bv and q < bi): bv = v; bi = q
            extra = max(0.0, .5 * (POA[x, bi] + POB[y, bi]) - .5 * (oA[x] + oB[y]))
            mb = 0.0; ma = 0.0
            for z in range(12):
                mb += fA[x, z] * chB[y, z]
                ma += chA[x, z] * fB[y, z]
            mis = max(0.0, ((mb - sfB[y]) + .5 * (ma - sfA[x])) / 1.5)
            k = max(0.0, 1 - km * mis) * max(0.0, 1 - ks * extra)
            kf[x, y] = k; s[x, y] = te * (mid + span * C) * k + (1 - te) * safe
    buf = np.empty(Wc.shape[0] * Wc.shape[1] + 1); done = np.zeros(nx, np.bool_)
    sumN = 0.0; sumS = 0.0
    for y in range(ny):
        mxN = -1e18
        for x in range(nx):
            v = np.floor(s[x, y] + .5)
            if v > mxN: mxN = v
        sumN += mxN
        b = -1.0
        for x in range(nx): done[x] = False
        for it in range(nx):
            x = -1; bs = -1e18
            for xx in range(nx):
                if not done[xx] and s[xx, y] > bs: bs = s[xx, y]; x = xx
            done[x] = True
            sr = np.floor(s[x, y] + .5)
            if sr <= b: break
            if ran[x] == 0 or cofs[y + 1] == cofs[y]: v = s[x, y]
            else:
                n = 0
                for r in range(ra0[x], ra0[x] + ran[x]):
                    for qq in range(cofs[y], cofs[y + 1]):
                        c = cols[qq]
                        if eA[r] >= e0 * .5 and eB[c] >= e0 * .5:
                            w = Wc[r, c]
                            if np.isnan(w):
                                w = _wcell(MA, WBT, r, c, prop); Wc[r, c] = w
                            tw = min(1.0, min(eA[r], eB[c]) / e0)
                            buf[n] = tw * (mid + span * w) * kf[x, y] + (1 - tw) * safe; n += 1
                lo = _kth(buf, n, int(n * pct)) if n else s[x, y]
                v = min(s[x, y], (s[x, y] + lo) / 2)
            v = np.floor(v + .5)
            if v > b: b = v
        sumS += b
    return sumN / ny, sumS / ny

def prep(T):
    """sum over the 12 transpositions and transposition 0: all rel_c needs (sum_k a.K_k.b = a.(sum_k K_k).b)"""
    if hasattr(T, 'M2'): return
    T.WB = np.ascontiguousarray(T.WBT.T)
    T.M2 = np.ascontiguousarray(np.stack([T.MA.sum(0), T.MA[0]]))
    for D in T.sec.values():
        D['M2'] = np.ascontiguousarray(np.stack([D['Ma'].sum(0), D['Ma'][0]]))
        D['Q2'] = np.ascontiguousarray(D['QO'] - PRV)
        D['Qo'] = np.ascontiguousarray(np.argsort(D['Q2'], axis=1, kind='stable')); D['Qmin'] = D['Q2'].min(1)          # argmin of .5*(QA+QB)-PRV == argmin of (QA-PRV)+(QB-PRV)
        D['chn'] = np.ascontiguousarray(D['ch'] / D['sm'][:, None]); D['f1'] = np.ascontiguousarray(1 - D['f'])

def _old_prep(T):
    """extra per-track arrays for round 3 (made once per track)"""
    if hasattr(T, 'r3'): return
    T.r3 = {}
    for g, D in T.sec.items():
        T.r3[g] = dict(Ma=np.ascontiguousarray(D['Ma']), aT=D['aT'], ch=np.ascontiguousarray(D['ch']), f=np.ascontiguousarray(D['f']))

def pair_harmony(A, B, grids=(4, 8, 16, 32)):
    prep(A); prep(B); e0 = P['e0']; res = {}
    Wc = np.full((A.MA.shape[1], B.WBT.shape[1]), np.nan)        # lazily filled window cache, shared by grids
    for g in grids:
        DA = A.sec[g]; DB = B.sec[g]; cols, cofs = B.cols[g]
        Msec = DA['M2'] @ DB['aT']
        res[g] = grid_harm(Msec, DA['e'], DB['e'], DA['Q2'], DB['Q2'], DA['Qo'], DB['Qmin'], DA['PO'], DB['PO'], DA['o'], DB['o'], DA['f1'], DB['f1'],
                           DA['chn'], DB['chn'], DA['sm'], DB['sm'], DA['self_fit'], DB['self_fit'], PRV,
                           A.M2, B.WB, A.eA, B.eB, Wc, DA['ra0'], DA['ran'], cols, cofs,
                           e0, P['mid'], P['span'], P['safe'], P['pct'], P['prop'], P['km'], P['ks'])
    return res

def _rel2(M2, prop):
    m = M2[0] / 12; R0 = M2[1]
    with np.errstate(divide='ignore', invalid='ignore'):
        c = prop * (m - R0) / np.where(m == 0, 1, m)
    return np.clip(c, -1, 1)

def pair_scores(A, B, grids=(4, 8, 16, 32)):
    """full section-by-section matrices {grid: (Normal, Strict)}, for the strips under the waveforms (on demand)"""
    prep(A); prep(B); e0 = P['e0']; mid, span, safe = P['mid'], P['span'], P['safe']
    Cw = _rel2(A.M2 @ B.WBT, P['prop'])
    TW = np.minimum(1, np.minimum(A.eA[:, None], B.eB[None, :]) / e0)
    OK = (A.eA[:, None] >= e0 * .5) & (B.eB[None, :] >= e0 * .5)
    base = TW * (mid + span * Cw); res = {}
    for g in grids:
        DA = A.sec[g]; DB = B.sec[g]; cols, cofs = B.cols[g]
        s, kf = grid_s(DA['M2'] @ DB['aT'], DA['e'], DB['e'], DA['Q2'], DB['Q2'], DA['Qo'], DB['Qmin'], DA['PO'], DB['PO'], DA['o'], DB['o'], DA['f1'], DB['f1'],
                       DA['chn'], DB['chn'], DA['self_fit'], DB['self_fit'], e0, mid, span, safe, P['prop'], P['km'], P['ks'])
        st = fast2.strict(base, OK, TW, kf, s, DA['ra0'], DA['ran'], cols, cofs, safe, P['pct'])
        res[g] = (jround(s), st)
    return res

@njit(cache=True)
def grid_s(Msec, aeA, aeB, QA, QB, QAo, QBmin, POA, POB, oA, oB, fA, fB, chA, chB, sfA, sfB, e0, mid, span, safe, prop, km, ks):
    nx = aeA.shape[0]; ny = aeB.shape[0]
    s = np.empty((nx, ny)); kf = np.empty((nx, ny))
    for x in range(nx):
        for y in range(ny):
            C = _relc(Msec, x, y, prop)
            te = min(1.0, min(aeA[x], aeB[y]) / e0)
            bi = 0; bv = 1e18; mB = QBmin[y]
            for t in range(96):
                q = QAo[x, t]; qa = QA[x, q]
                if qa + mB > bv: break
                v = qa + QB[y, q]
                if v < bv or (v == bv and q < bi): bv = v; bi = q
            extra = max(0.0, .5 * (POA[x, bi] + POB[y, bi]) - .5 * (oA[x] + oB[y]))
            mb = 0.0; ma = 0.0
            for z in range(12):
                mb += fA[x, z] * chB[y, z]
                ma += chA[x, z] * fB[y, z]
            mis = max(0.0, ((mb - sfB[y]) + .5 * (ma - sfA[x])) / 1.5)
            k = max(0.0, 1 - km * mis) * max(0.0, 1 - ks * extra)
            kf[x, y] = k; s[x, y] = te * (mid + span * C) * k + (1 - te) * safe
    return s, kf
