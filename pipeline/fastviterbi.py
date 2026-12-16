"""Exact replacement for librosa.sequence._viterbi when the feasible transitions lie on a few diagonals
(pYIN: local pitch moves within and across the voiced/unvoiced blocks). Each step is computed
diagonal by diagonal, vectorised over target states. Same additions, and the same tie-breaking as
librosa (predecessors visited in ascending order, strict '>' keeps the first maximum).
Infeasible transitions are skipped exactly as librosa skips them: they can never pass a strict '>'
test because they are given -inf."""
import numpy as np, numba
import librosa.sequence as _seq

_orig = _seq._viterbi

@numba.njit(cache=True)
def _viterbi_diag(lpT, offs, JLO, JHI, LTd, log_p_init):
    # lpT is log_prob transposed, (n_states, n_steps), read without copying.
    # Memory: only two rows of 'value' are kept, and back-pointers are int16 when they fit.
    n, n_steps = lpT.shape
    state = np.zeros(n_steps, dtype=np.int32)
    ptr = np.zeros((n_steps, n), dtype=np.int16)
    prev = np.empty(n, np.float64); cur = np.empty(n, np.float64)
    for j in range(n):
        prev[j] = lpT[j, 0] + log_p_init[j]
    best = np.empty(n, np.float64); arg = np.empty(n, np.int32)
    for t in range(1, n_steps):
        for j in range(n):
            best[j] = -np.inf; arg[j] = 0
        for oi in range(offs.shape[0]):
            o = offs[oi]
            jlo = JLO[oi]; jhi = JHI[oi]
            p = prev[jlo + o:jhi + o]; l = LTd[oi, jlo:jhi]; bb = best[jlo:jhi]; aa = arg[jlo:jhi]
            base = np.int32(jlo + o)
            for i in range(jhi - jlo):         # contiguous slices: LLVM vectorises this select loop
                c = p[i] + l[i]
                b = bb[i]
                m = c > b
                bb[i] = c if m else b
                aa[i] = (base + np.int32(i)) if m else aa[i]
        for j in range(n):
            cur[j] = lpT[j, t] + best[j]
            ptr[t, j] = arg[j]
        tmp = prev; prev = cur; cur = tmp
    state[-1] = np.argmax(prev)
    for t in range(n_steps - 2, -1, -1):
        state[t] = ptr[t + 1, state[t + 1]]
    logp = np.empty(1, np.float64); logp[0] = prev[state[-1]]
    return state, logp

_cache = {}
def _viterbi(log_prob, log_trans, log_p_init, log_trans_threshold):
    n = log_trans.shape[0]
    key = (log_trans.shape, float(log_trans_threshold), log_trans.tobytes().__hash__())
    if key not in _cache:
        feas = log_trans >= log_trans_threshold          # [k, j]
        if not feas.any(axis=0).all():
            return _orig(log_prob, log_trans, log_p_init, log_trans_threshold)
        k, j = np.nonzero(feas)
        offs = np.unique(k - j)                           # ascending: ascending k for every j
        if len(offs) > n // 2 or n >= 32768:
            _cache[key] = None
        else:
            LTd = np.full((len(offs), n), -np.inf)
            JLO = np.zeros(len(offs), np.int64); JHI = np.zeros(len(offs), np.int64)
            for oi, o in enumerate(offs):
                jf = j[(k - j) == o]; JLO[oi] = jf.min(); JHI[oi] = jf.max() + 1
                jj = np.arange(max(0, -o), min(n, n - o)); kk = jj + o
                v = log_trans[kk, jj]
                LTd[oi, jj] = np.where(feas[kk, jj], v, -np.inf)
            _cache[key] = (offs.astype(np.int64), JLO, JHI, LTd)
    c = _cache[key]
    if c is None:
        return _orig(log_prob, log_trans, log_p_init, log_trans_threshold)
    return _viterbi_diag(log_prob.T, c[0], c[1], c[2], c[3], log_p_init)

def install():
    _seq._viterbi = _viterbi
