"""Listener-validated test of the PAIR score: each Bowling chord is split into two 'tracks' (A, B); the rating of the
whole chord is what you hear when A and B are layered."""
import warnings;warnings.filterwarnings('ignore')
import rdata,pandas as pd
from scipy.stats import pearsonr,spearmanr
from proto import *
df=rdata.conversion.convert(rdata.parser.parse_file('/tmp/theory/bowl18.rda'))['bowl18']
def vec(pcs):
    v=np.zeros(36)
    for p in pcs: v[12+p%12]+=1
    return v/v.sum()
rho=lambda w:w@K0@w/w.sum()**2
rows=[]
for _,r in df.iterrows():
    pc=[int(round(p)) for p in r.pi_chord_int]
    if len(pc)<3: continue
    for split in ('low|rest','half'):
        k=1 if split=='low|rest' else len(pc)//2
        a=vec(pc[:k]);b=vec(pc[k:]);m=(a+b)/2
        rows.append(dict(split=split,n=len(pc),rating=r.rating,cur=cur_s(a,b),relc=rel_c(a,b),
            dR=rho(m)-.5*(rho(a)+rho(b)),dH=harmonicity(fold(m))-.5*(harmonicity(fold(a))+harmonicity(fold(b))),
            Rmix=rho(m),Hmix=harmonicity(fold(m))))
R=pd.DataFrame(rows);z=lambda v:(v-v.mean())/v.std()
for sp in ('low|rest','half'):
  for n in (3,4):
    S=R[(R.split==sp)&(R.n==n)]
    line=[f'{sp:8s} n={n} ({len(S)})']
    for f,sg in (('cur',1),('relc',1),('dR',-1),('dH',1),('Rmix',-1),('Hmix',1)):
        line.append(f'{f} {sg*pearsonr(S[f],S.rating)[0]:+.2f}')
    line.append(f"-dR+dH {pearsonr(-z(S.dR)+.8*z(S.dH),S.rating)[0]:+.2f}")
    line.append(f"-Rmix+Hmix {pearsonr(-z(S.Rmix)+.8*z(S.Hmix),S.rating)[0]:+.2f}")
    print('  '.join(line))
print('(values: correlation with listener rating, sign flipped so + = agrees)')
R.to_csv('/tmp/theory/split_feats.csv',index=False)
