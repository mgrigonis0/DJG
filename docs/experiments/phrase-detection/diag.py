import sys; sys.path.insert(0,'/tmp/ph/src'); sys.path.insert(0,'/home/user/djg/app/backend')
from evalph import *
import djg_backend.analysis.postprocess as P
T = load()
def diag(nm, bars_to_check, K=4):
    t = T[nm]; bc, be, bf = (np.array(t[k]) for k in ('barC','barE','barF')); n = len(bc)
    L = bar_levels(t)  # lo mi hi dB per bar
    print('==', nm, 'bars', n, 'bar len s', round(t['bars'][1]-t['bars'][0],2), 'new', P.phrase_starts(bc,be,bf), 'old', old(t))
    C = bc/(np.linalg.norm(bc,axis=1,keepdims=True)+1e-9)
    for b in bars_to_check:
        a0, a1 = max(0,b-K), min(n,b+K)
        dl = L[b:a1].mean(0) - L[a0:b].mean(0)
        cs = float(C[a0:b].mean(0) @ C[b:a1].mean(0) / (np.linalg.norm(C[a0:b].mean(0))*np.linalg.norm(C[b:a1].mean(0))))
        mf = np.linalg.norm(bf[b:a1,:13].mean(0) - bf[a0:b,:13].mean(0)) / (bf[:,:13].std(0).mean())
        print(f'  bar {b:3d} t={t["bars"][b]:6.1f}s  lo/mid/hi dB change {dl.round(1)}  chroma similarity {cs:.3f}  timbre change {mf:.2f}')
    print('  per-bar lo/mid/hi dB:', ' '.join(f'{i}:{L[i,0]:.0f}/{L[i,1]:.0f}/{L[i,2]:.0f}' for i in range(max(0,min(bars_to_check)-6), min(n, max(bars_to_check)+6))))
diag('Broke For Free - Hella [37906]', [128, 130, 132, 134, 136, 137])
diag('Minus - Neptun (Heading for Something) [33256]', [8,9,10,11,12,13,16,17])
diag('Broke For Free - High School Snaps [37905]', [4,6,8,10,12,16])
diag('Broke For Free - At The Count [37904]', [48,52,56,60,64])
