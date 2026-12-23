import pandas as pd,warnings;warnings.filterwarnings('ignore')
from scipy.stats import pearsonr
from proto import *
import rdata
df=rdata.conversion.convert(rdata.parser.parse_file('/tmp/theory/bowl18.rda'))['bowl18']
def vec(pcs):
    v=np.zeros(36)
    for p in pcs: v[12+p%12]+=1
    return v/v.sum()
rows=[]
for _,r in df.iterrows():
    pc=[int(round(p)) for p in r.pi_chord_int]
    if len(pc)<3: continue
    for k in range(1,len(pc)):
        a=vec(pc[:k]);b=vec(pc[k:])
        rows.append(dict(n=len(pc),k=k,rating=r.rating,Dx=a@K0@b,relc=rel_c(a,b),cur=cur_s(a,b)))
R=pd.DataFrame(rows)
for n in (3,4):
    S=R[R.n==n];print(n,{f:round(s*pearsonr(S[f],S.rating)[0],2) for f,s in (('Dx',-1),('relc',1),('cur',1))})
