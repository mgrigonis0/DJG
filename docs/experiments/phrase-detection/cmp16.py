import sys; sys.path.insert(0,'/tmp/ph/src'); sys.path.insert(0,'/home/user/djg/app/backend')
from opt6 import *
import importlib.util
sp = importlib.util.spec_from_file_location('pp16', '/tmp/ph/old16/pp16.py'); pp16 = importlib.util.module_from_spec(sp)
sys.modules['pp16'] = pp16
src = open('/tmp/ph/old16/pp16.py').read()
from collections import Counter
import djg_backend.analysis.postprocess as P
exec(compile(src.replace('from .', 'from djg_backend.analysis.'), 'pp16', 'exec'), pp16.__dict__)
fn = lambda t: pp16.phrase_starts(*arr(t))
print('A', fmt6(ev6(fn, A))); print('B', fmt6(ev6(fn, B)))
c = Counter()
for k in A + B:
    t = T[k]; cl, so = fn(t); b = cl + [len(t['bars'])]
    for a, z in zip(b[1:-1], b[2:-1]): c[z - a] += 1
print(sorted(c.items()))
