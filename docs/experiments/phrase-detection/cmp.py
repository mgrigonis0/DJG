import sys; sys.path.insert(0,'/tmp/ph/src')
from evalph import *; from seg2 import segment2
T = load(); print(len(T), 'tracks')
f = lambda **k: (lambda t: segment2(np.array(t['barC']), np.array(t['barE']), np.array(t['barF']), **k)[0])
report({'old': old, 'new': f(), 'new-nosnap': f(snap=0), 'new-lam.7': f(lam=.7), 'new-lam1.1': f(lam=1.1)}, T)
