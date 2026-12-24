"""python judge.py d/c found.json background.wav : was what got removed really there?"""
import sys, json, numpy as np, soundfile as sf
p, v = sys.argv[1].rsplit('/', 1); S = np.load(f'{p}/stems_{v}.npz'); A = json.load(open(f'{p}/truth_{v}.json')); B = json.load(open(sys.argv[2])) if sys.argv[2].endswith('.json') else (lambda d: dict(notes=[dict(time=q['t'], pitch=q['p'], held=q['e'] - q['t']) for q in d['N']], drums=dict(hits=d['hits'])))(__import__('pickle').load(open(sys.argv[2], 'rb'))); z = sf.read(sys.argv[3], dtype='float32')[0]
bg = S['background']; n = min(len(bg), len(z)); E = lambda x: float((x[:n].astype(np.float64) ** 2).sum()); sounds = sum(S[k] for k in S.files if k != 'background')
dB = lambda v: float(10 * np.log10(v + 1e-20))
o = dict(sounds_left_db=round(dB(E(z[:n] - bg[:n]) / E(sounds)), 1), background_level_error_db=round(dB(E(z) / E(bg)), 1))
from scipy.signal import stft                                        # did the true background itself survive? its bins, where it is the loudest thing
Z = lambda x: abs(stft(x[:n].mean(1), 44100, nperseg=2048)[2]) ** 2
b, s, q = Z(bg), Z(sounds), Z(z); m = b > 4 * s; o['background_kept_db'] = round(dB(q[m].sum() / Z(bg + sounds)[m].sum()), 1)
def match(T, F, tol):
    used = set(); k = 0
    for t in T:
        c = [(abs(t[0] - f[0]), i) for i, f in enumerate(F) if i not in used and f[1] == t[1] and abs(t[0] - f[0]) < tol]
        if c: used.add(min(c)[1]); k += 1
    return k, len(F) - len(used)
for s in ('bass', 'pad', 'lead', 'pluck', 'quiet'):
    T = [(q['time'], q['pitch']) for q in A['notes'] if q['sound'] == s]; o[s] = f"{match(T, [(q['time'], q['pitch']) for q in B['notes']], .08)[0]}/{len(T)}"
T = [(q['time'], q['pitch'], q['held']) for q in A['notes']]; k, ex = match(T, [(q['time'], q['pitch']) for q in B['notes']], .08); inv = 0; pc = 0
for q in B['notes']:
    c = [t for t in T if t[1] == q['pitch'] and t[0] - .1 < q['time'] < t[0] + t[2] + .1]
    if not c: inv += 1; pc += any((q['pitch'] - t[1]) % 12 == 0 and t[0] - .1 < q['time'] < t[0] + t[2] + .1 for t in T)
o.update(notes_found=f'{k}/{len(T)}', invented=inv, invented_right_name_wrong_octave=pc, pieces=ex - inv, reported=len(B['notes']))
H = sorted({round(h[0], 3) for h in A['hits']}); F = sorted({round(h[0], 3) for h in B['drums']['hits']}); k = sum(min(abs(h - f) for f in F) < .03 for h in H); o.update(hit_times=f'{k}/{len(H)}', invented_hits=sum(min(abs(h - f) for h in H) > .03 for f in F))
print(json.dumps(o, default=float))
