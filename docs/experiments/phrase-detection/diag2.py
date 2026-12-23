import sys; sys.path.insert(0,'/tmp/ph/src'); sys.path.insert(0,'/home/user/djg/app/backend')
from evalph import *
import djg_backend.analysis.postprocess as P
T = load()
def g_of(t):
    bc, be, bf = (np.array(t[k]) for k in ('barC','barE','barF')); n=len(bc)
    C = bc / (np.linalg.norm(bc, axis=1, keepdims=True) + 1e-9)
    F = (bf - bf.mean(0)) / (bf.std(0) + 1e-9)
    E = np.log(be + 1e-4)[:, None]; E = (E - E.mean()) / (E.std() + 1e-9)
    nov = P._ph_novelty(np.hstack([C * 2.5, F * 0.6, E * 1.2]))
    band = bf[:, -4:]; j = np.zeros(n)
    for i in range(1, n):
        k = min(4, i, n - i); j[i] = np.abs(band[i:i + k].mean(0) - band[i - k:i].mean(0)).max()
    return nov, P.PH_WJ*np.clip(j*4.343/6,0,3)
for nm, rng in (('Broke For Free - Hella [37906]', range(126,141)), ('Minus - Neptun (Heading for Something) [33256]', range(2,20)),
                ('Broke For Free - High School Snaps [37905]', range(2,24)), ('Broke For Free - At The Count [37904]', range(30,92))):
    nov, jw = g_of(T[nm]); print(nm); print('  ', ' '.join(f'{i}:{nov[i]:.2f}+{jw[i]:.2f}' for i in rng))
