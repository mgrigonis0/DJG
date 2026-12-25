"""Beat network variants on whole tracks: python nets.py PART N CACHE JOINS OUT which...    (which: dev test steady real)
Saves <name>.npz with beat and down for: small0 hearing 30 s at a time (s30) and the large final0 (big). small0.onnx and final0.onnx
(both MIT) are the exports jenila-ai/beat-this-small0-onnx and musetric/beat-this-onnx on Hugging Face."""
import glob, os, sys, time
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np, onnxruntime as ort, librosa
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '../../../pipeline')]
import beatthis as B
MODELS = os.environ.get('MODELS', '/home/user/models')


def spect(y):
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=441, window=B._WIN, center=True, pad_mode='reflect')) / np.float32(32)
    return np.log1p(1000 * (S.T @ B._fb())).astype(np.float32)


def windows(m, fn, L=1500, bd=6):
    n = len(m); b = np.full(n, -50., np.float32); d = b.copy(); st = -bd
    while True:
        x = np.zeros((L, 128), np.float32); a = max(0, st); e = min(n, st + L); x[a - st:e - st] = m[a:e]
        ob, od = fn(x); a2 = a + (bd if st > 0 else 0); e2 = e - (bd if e < n else 0)
        b[a2:e2], d[a2:e2] = ob[a2 - st:e2 - st], od[a2 - st:e2 - st]
        if e >= n: return b, d
        st += L - 2 * bd


def net(name):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.log_severity_level = 3
    s = ort.InferenceSession(f'{MODELS}/{name}.onnx', so, providers=['CPUExecutionProvider']); i = s.get_inputs()[0].name
    def f(x): r = s.run(None, {i: x[None]}); return r[0].reshape(-1), r[1].reshape(-1)
    return f


if __name__ == '__main__':
    from joins import sources
    a, n, cache, joins, out = int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:6]; J = []
    for w in sys.argv[6:]:
        if w in ('dev', 'test'): J += sorted(f[:-4] for f in glob.glob(f'{joins}/{w}*.npz'))
        if w == 'steady': J += [f'{cache}/{k[0]}' for s in ('dev', 'test') for k in sources(cache)[s]]
        if w == 'real': J += sorted(f[:-4] for f in glob.glob(f'{cache}/*.npz'))
        if w.isdigit(): J += [f'{cache}/{w}']
    small, big = net('small0'), net('final0')
    for f in J[a::n]:
        o = f'{out}/{os.path.basename(f)}.npz'
        if os.path.exists(o): continue
        m = spect(np.load(f + '.y.npy').astype(np.float32) / 32767); t = time.time(); s = windows(m, small); t1 = time.time(); b = windows(m, big); t2 = time.time()
        np.savez(o, s30b=s[0], s30d=s[1], bigb=b[0], bigd=b[1]); print(os.path.basename(f), len(m) // 50, round(t1 - t, 1), round(t2 - t1, 1), flush=True)
