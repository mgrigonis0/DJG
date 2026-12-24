import sys; sys.path.insert(0,'/home/user/w/v5')
from learn2 import *; import pickle,collections
ms=pickle.load(open(f'/home/user/w/v5/m_{sys.argv[1]}.pk','rb')); R=[]
for n in SETS['VAL']:
    d=G(n); P=apply2(ms,n)[1]; k=pick(d['t'],d['p'],P,.45,.6); t,p=d['t'][k],d['p'][k]; T=truth(n); tt=np.array([q['t'] for q in T]); te=np.array([q['e'] for q in T]); tp=np.array([q['p'] for q in T]); lv=np.array([q['lv'] for q in T]); idx={w:i for i,w in enumerate(d['w']) if w>=0}
    for j,q in enumerate(T):
        ok=((abs(t-q['t'])<.06)&((p-q['p'])%12==0)).any(); tog=abs(tt-q['t'])<.04; tog[j]=0; on=(tt<q['t']+.03)&(te>q['t']+.05); on[j]=0; ov=on&np.isin(q['p']-tp,(12,19,24,28,31,34,36)); same=on&((tp-q['p'])%12==0); again=((tp==q['p'])&(abs(te-q['t'])<.05)).any(); i=idx.get(j)
        R.append((ok,q['lv'],q['p'],q['e']-q['t'],on.sum(),ov.any(),same.any(),again,P[i,1]+P[i,2] if i is not None else -1,n,q['s']))
ok=np.array([r[0] for r in R]); f=lambda nm,c:print(f'{nm:44} {c.sum():5} heard {100*ok[c].mean() if c.any() else 0:.0f}%')
g=lambda i:np.array([r[i] for r in R])
for a,b in((-6,9),(-10,-6),(-14,-10),(-20,-14),(-99,-20)): f(f'its instrument at {a}..{b} dB of the mix',(g(1)>=a)&(g(1)<b))
for a,b in((0,36),(36,48),(48,60),(60,72),(72,84),(84,120)): f(f'key {a}..{b}',(g(2)>=a)&(g(2)<b))
for a,b in((0,.08),(.08,.15),(.15,.4),(.4,99)): f(f'held {a}..{b} s',(g(3)>=a)&(g(3)<b))
for a in range(0,7): f(f'{a} other notes sounding',g(4)==a)
f('sits on an overtone of a sounding note',g(5)); f('same name sounding already',g(6)); f('struck again right after itself',g(7)); f('none of these',~g(5)&~g(6)&~g(7))
s=g(8)[~ok]; print('model opinion on the missed (name)',np.round(np.percentile(s,(10,25,50,75,90)),2),'no candidate',(s<0).mean().round(3))
c=collections.defaultdict(list); [c[r[9][:10],r[10]].append(r[0]) for r in R]; print({k:f'{100*np.mean(v):.0f}% of {len(v)}' for k,v in c.items()})
