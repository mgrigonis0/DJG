import pandas as pd,warnings,pickle;warnings.filterwarnings('ignore')
from scipy.stats import pearsonr
from feats import *
import rdata
df=rdata.conversion.convert(rdata.parser.parse_file('/tmp/theory/bowl18.rda'))['bowl18']
def vec(pcs):
    v=np.zeros(36)
    for p in pcs: v[12+p%12]+=1
    return v
rows=[]
for ci,r in df.iterrows():
    pc=[int(round(p)) for p in r.pi_chord_int]
    if len(pc)<3: continue
    for k in range(1,len(pc)):
        f=feats(vec(pc[:k]),vec(pc[k:]));f.update(ci=ci,n=len(pc),rating=r.rating);rows.append(f)
R=pd.DataFrame(rows);R.to_csv('/tmp/theory/bowl_split_feats.csv',index=False)
sets={'relc (today)':['relc'],'Dx':['Dx'],'Dx+own':['Dx','own'],'Dx+own+Hmix':['Dx','own','Hmix'],'Dx+own+Hmix+peak':['Dx','own','Hmix','peak'],'Dx+peak':['Dx','peak'],'Dx+dH+peak':['Dx','dH','peak']}
chords=R.ci.unique()
for name,cols in sets.items():
    # leave-one-chord-out CV, n as covariate (chord size), within size 4 and 3 reported
    pred=np.zeros(len(R))
    for c in chords:
        tr=R.ci!=c;X=np.c_[np.ones(tr.sum()),R.loc[tr,cols].values,R.loc[tr,'n']];b=np.linalg.lstsq(X,R.loc[tr,'rating'],rcond=None)[0]
        te=~tr;pred[te.values]=np.c_[np.ones(te.sum()),R.loc[te,cols].values,R.loc[te,'n']]@b
    X=np.c_[np.ones(len(R)),R[cols].values,R.n];b=np.linalg.lstsq(X,R.rating,rcond=None)[0]
    print(f'{name:20s} CV r: size3 {pearsonr(pred[R.n==3],R.rating[R.n==3])[0]:.2f} size4 {pearsonr(pred[R.n==4],R.rating[R.n==4])[0]:.2f}   coef {dict(zip(cols,b[1:-1].round(2)))}')
