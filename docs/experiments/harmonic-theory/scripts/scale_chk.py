from load import *
import pandas as pd
T=load()
rho=lambda w:w@K0@w/w.sum()**2
vals=[];H_=[];nn=[]
for t in T.values():
    for v in t['Bv'][::2]:
        if v.sum()<.12: continue
        vals.append(rho(v));H_.append(harmonicity(fold(v)));f=fold(v);nn.append((f>=.08*f.sum()).sum())
vals=np.array(vals);print('real bars: rho pct 10/50/90:',np.percentile(vals,[10,50,90]).round(3),' harmonicity:',np.percentile(H_,[10,50,90]).round(3),' notes>=8%:',np.percentile(nn,[10,50,90]))
import rdata,warnings;warnings.filterwarnings('ignore')
df=rdata.conversion.convert(rdata.parser.parse_file('/tmp/theory/bowl18.rda'))['bowl18']
def vec(pcs):
    v=np.zeros(36)
    for p in pcs: v[12+p%12]+=1
    return v/v.sum()
for name in ['major triad','minor triad','major 7th','dominant 7th','minor 7th','major 2nd','minor 2nd','perfect 5th','octave','tritone']:
    m=df[df.name.str.lower()==name]
    if len(m): pc=[int(round(p)) for p in m.iloc[0].pi_chord_int];v=vec(pc);print(f'{name:14s} rating {m.iloc[0].rating:.2f} rho {rho(v):.3f} H {harmonicity(fold(v)):.3f}')
print(df.name.head(40).tolist())
