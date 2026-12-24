import sys; sys.path.insert(0,'/home/user/w/v5')
from learn2 import *; import pickle
from pick import pick
ms=pickle.load(open('/home/user/w/v5/m_r4big.pk','rb')); D={}
for n in SETS['VAL']+SYNV+['made_f','made_h']: D[n]=(G(n),apply2(ms,n)[1],truth(n))
def there(d,T,k):
    tt=np.array([q['t'] for q in T]); te=np.array([q['e'] for q in T]); tp=np.array([q['p'] for q in T]); return [((tt<d['t'][i]+.06)&(te+.2>d['t'][i])&((tp-d['p'][i])%12==0)).any() for i in k]
for nm,S in dict(real=SETS['VAL'],house=SYNV,fh=['made_f','made_h']).items():
    for lo,hi in((0,48),(48,200)):
        o=[]
        for a,b in((.12,.2),(.2,.3),(.3,.45),(.45,.6),(.6,1)):
            r=[]
            for n in S:
                d,P,T=D[n]; k=pick(d['t'],d['p'],P,.12,.5); k=k[(d['p'][k]>=lo)&(d['p'][k]<hi)&(P[k,2]>=a)&(P[k,2]<b)]; r+=list(zip(d['y'][k]>0,there(d,T,k)))
            r=np.array(r) if r else np.zeros((1,2)); o.append(f'{a}-{b}: n{len(r)} start {100*r[:,0].mean():.0f}% there {100*r[:,1].mean():.0f}%')
        print(nm,'bass ' if hi==48 else 'above',' | '.join(o))
