"""Scores a version of the trial detector: python bench.py MODULE dev|test CACHE JOINS [show]
Right = every true change found within 60 ms on its "1", with the BPM within 0.3% (half and double count), and nothing else found."""
import glob, importlib, json, os, pickle, sys
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '../../../pipeline')]
import grid as G, points as P, beatthis as B


NET, NETS = os.environ.get('NET'), os.environ.get('NETS', '/home/user/big')
PREP = os.environ.get('PREP')
SET = json.loads(os.environ.get('SET', '{}'))
REAL = G.find_grid


class Read(G.Listener):
    """a listener that reads the saved network output"""
    def __init__(s, y, beat, down):
        super().__init__(y); s.b, s.d = beat, down
    def net(s, st):
        a, e = max(0, st), min(len(s.b), st + B.FR); p = np.full(B.FR, -50., np.float32); q = p.copy()
        p[a - st:e - st], q[a - st:e - st] = s.b[a:e], s.d[a:e]; return p, q


def heard(f):
    """the saved network output; NET=s30, big or both takes the variants made by nets.py"""
    z = dict(np.load(f + '.npz'))
    if NET:
        q = np.load(f'{NETS}/{os.path.basename(f)}.npz'); n = len(z['beat'])
        for k in ('beat', 'down'):
            v = {'s30': q['s30' + k[0]], 'big': q['big' + k[0]], 'both': (q['s30' + k[0]] + q['big' + k[0]]) / 2}[NET]
            z[k] = np.pad(v, (0, max(0, n - len(v))), constant_values=-50.)[:n]
    return z


def one(job):
    mod, f = job
    z = heard(f); y = np.load(f + '.y.npy', mmap_mode='r').astype(np.float32) / 32767
    def whole():
        o = f + ('.one.json' if not NET else f'.one.{NET}.json')
        if not os.path.exists(o):
            g = REAL(y, Read(y, z['beat'], z['down']))
            json.dump(g and dict(first=g['first'], bpm=g['bpm'], sure=g['sure']), open(o, 'w'))
        return json.load(open(o))
    M = importlib.import_module(mod)
    kw = dict(whole=whole) if 'whole' in M.find_points.__code__.co_varnames else {}
    if not kw:
        old = G.find_grid; G.find_grid = lambda *a, **k: whole()
    try:
        if PREP and hasattr(M, 'prepare'):                                               # the slow part is kept, to try settings fast
            o = f'{PREP}/{os.path.basename(f)}.pkl'
            if not os.path.exists(o): pickle.dump(M.prepare(y, P.Heard(z['beat'], z['down']), z['on'], **kw), open(o, 'wb'))
            r = M.decide(pickle.load(open(o, 'rb')), dict(M.C, **SET))
        else: r = M.find_points(y, P.Heard(z['beat'], z['down']), z['on'], **kw)
    except Exception as e: r = repr(e)
    if not kw: G.find_grid = old
    return f, r, len(y) / G.SR


def judge(truth, pts, kind):
    got = [p for p in pts if p['bpm']] if isinstance(pts, list) else []
    if truth is None: return dict(near=len(got) <= 1, right=len(got) <= 1 and not any(p['sure'] for p in got), one=len(got) <= 1, false=max(0, len(got) - 1), missed=0, n=0, on=0)
    used, on, near, missed = set(), 0, 0, 0
    for i, (t, b) in enumerate(truth):
        hit = None
        for j, p in enumerate(got):
            if j in used or not (abs(p['time'] - t) < 4 * 240 / b if i else True): continue
            if min(abs(p['bpm'] * m / b - 1) for m in (.5, 1, 2)) > .003: continue
            if not i and j: continue
            hit = j; break
        if hit is None: missed += 1; continue
        used.add(hit); d = got[hit]['time'] - t; on += abs(d) < .06 if i else abs(d / (240 / b) - round(d / (240 / b))) * 240 / b < .06
        near += not i or abs(d) < 1.05 * 240 / b
    return dict(right=on == len(truth) and len(got) == len(truth), one=False, false=len(got) - len(used), missed=missed, n=len(truth), on=on, near=near == len(truth) and len(got) == len(truth))


if __name__ == '__main__':
    mod, side, cache, joins = sys.argv[1:5]; show = len(sys.argv) > 5
    from joins import sources
    S = sources(cache)
    J = sorted(f[:-4] for f in glob.glob(f'{joins}/{side}*.npz'))
    st = [(f'{cache}/{k}', [(a, b)]) for k, a, b, d in S[side]]
    T = {f: v for f, v in st}; K = {f: 'steady' for f, _ in st}
    for f in J: q = json.load(open(f + '.json')); T[f], K[f] = q['truth'], q['kind']
    if NET: T = {f: v for f, v in T.items() if os.path.exists(f'{NETS}/{os.path.basename(f)}.npz')}
    with Pool(4) as p: R = p.map(one, [(mod, f) for f in T], chunksize=4)
    tab = {}
    for f, r, d in R:
        j = judge(T[f], r, K[f]); tab.setdefault(K[f], []).append(j)
        if show and not j['right']: print(K[f], os.path.basename(f), 'truth', T[f] and [(round(a, 2), round(b, 2)) for a, b in T[f]], 'got', [(p['time'], p['bpm']) for p in r] if isinstance(r, list) else r)
    tot = [0, 0, 0]
    for k in ('step', 'bend', 'cut', 'patch', 'drift', 'steady'):
        v = tab.get(k, [])
        if not v: continue
        print(f"{k:7s} right {sum(q['right'] for q in v):3d}/{len(v):3d}  within a bar {sum(q['near'] for q in v):3d}  false points {sum(q['false'] for q in v):3d}  missed {sum(q['missed'] for q in v):3d}  on the 1: {sum(q['on'] for q in v)}/{sum(q['n'] for q in v)}")
        if k != 'steady': tot[0] += sum(q['right'] for q in v); tot[1] += sum(q['near'] for q in v); tot[2] += len(v)
    print('changes, all kinds: right, within a bar, of:', tot)
