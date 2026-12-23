import sqlite3,json,zlib,numpy as np,pickle,os
from proto import *
def load():
    f='/tmp/theory/tracks.pkl'
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    c=sqlite3.connect('/tmp/e2e/data/analysis.db')
    DET={r[0]:json.loads(zlib.decompress(r[1])) for r in c.execute('SELECT a.track_id,a.detail FROM analysis a JOIN (SELECT track_id,MAX(id) m FROM analysis WHERE ok=1 GROUP BY track_id) z ON a.id=z.m')}
    T={}
    for tid,d in DET.items():
        V=H.vecs(d['R']);nb=len(V)//4
        Bv=V[:nb*4].reshape(nb,4,36).mean(1)
        secs=[(p['b0'],min(p['b1'],nb)) for p in d['phrases']['8']]
        T[tid]=dict(det=d,V=V,Bv=Bv,secs=secs,chords=[p.get('chord') for p in d['phrases']['8']],scales=[p.get('scale') for p in d['phrases']['8']])
    pickle.dump(T,open(f,'wb'));return T
