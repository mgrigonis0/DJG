import sys;sys.path.insert(0,'/tmp/theory');sys.path.insert(0,'/home/user/djg/app/backend')
import warnings;warnings.filterwarnings('ignore')
import rdata,numpy as np
from scipy.stats import pearsonr,spearmanr
from consonance import *
from djg_backend.harmony import scorer as H
df=rdata.conversion.convert(rdata.parser.parse_file('/tmp/theory/bowl18.rda'))['bowl18']
# app's pitch-class roughness (score2.js kernel, k=0 transposition, all notes as one register at middle C, octave averaged)
import math
def app_rough(pcs):
    # use kernel K0 mid-vs-mid block, self pairs; note set against itself counting each unordered pair once
    K=H.kernels()[1][12:24,12:24];w=pcw(pcs);return float(w@K@w)/2/ max(1,w.sum())
rows=[]
for _,r in df.iterrows():
    fr=list(r.fr_chord);pc=[int(round(p)) for p in r.pi_chord_int]
    rows.append(dict(n=r.chord_size,rating=r.rating,hk=hk(fr),hur=huron(pc),har=harmonicity(pcw(pc)),app=app_rough(pc)))
import pandas as pd;R=pd.DataFrame(rows)
R.to_csv('/tmp/theory/bowl_feats.csv',index=False)
def z(v): return (v-v.mean())/v.std()
for n in (None,2,3,4):
    S=R if n is None else R[R.n==n]
    out=[f"n={n or 'all'} ({len(S)})"]
    for f in ('hk','app','hur','har'):
        out.append(f"{f} r={pearsonr(S[f],S.rating)[0]:+.2f}")
    # composite (incon weights on z)
    comp=-1.62*z(S.hk)+1.78*z(S.har);out.append(f"hk+har r={pearsonr(comp,S.rating)[0]:+.2f}")
    comp2=-1.62*z(S.app)+1.78*z(S.har);out.append(f"app+har r={pearsonr(comp2,S.rating)[0]:+.2f}")
    print('  '.join(out))
# fit best ratio for app+har (least squares with chord size)
X=np.c_[np.ones(len(R)),z(R.app),z(R.har),R.n];b=np.linalg.lstsq(X,R.rating,rcond=None)[0];print('fit app,har,n:',b.round(3),'r',pearsonr(X@b,R.rating)[0].round(3))
X=np.c_[np.ones(len(R)),z(R.app),R.n];b=np.linalg.lstsq(X,R.rating,rcond=None)[0];print('fit app,n:',b.round(3),'r',pearsonr(X@b,R.rating)[0].round(3))
