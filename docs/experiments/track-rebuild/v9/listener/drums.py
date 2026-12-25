"""drums of the whole program against the written drums of the 21 songs that have any: python3 own/drums.py TAG"""
import json,sys,numpy as np; from collections import Counter
f=sys.argv[1]; S={}; F=[0,0]; mix=Counter()
for k in range(900,937):
    H=json.load(open(f'syn/syn{k}.truth.json'))['hits']
    if len(H)<=10: continue
    D=json.load(open(f'v5/out/{f}_syn{k}.json'))['drums']; nm={s['id']:s for s in D['sounds']}; ours=D['hits']; g=lambda q:(q[0],q[1]) if isinstance(q,list) else (q['time'],q.get('sound',q.get('id'))); O=[g(q) for q in ours]; t=np.array([a for a,_ in O] or [-9.]); T=np.array([h[0] for h in H]); d=np.array([t[abs(t-a).argmin()]-a for a in T]); lag=np.median(d[abs(d)<.06]) if (abs(d)<.06).any() else 0
    near=lambda a:abs(t-a-lag)<.04; r={}
    for a,n in H:
        ok=near(a).any(); s=S.setdefault(n,[0,0]); s[0]+=ok; s[1]+=1; q=r.setdefault(n,[0,0]); q[0]+=ok; q[1]+=1
        same={m for b,m in H if abs(b-a)<.03}
        if n in('kick','snare') : l=[x for (u,x) in O if abs(u-a-lag)<.04]; mix[n,'written as kick' if any(x.startswith('kick') for x in l) else 'other sound' if l else 'nothing']+=1
    N=json.load(open(f'syn/syn{k}.truth.json'))['notes']; tn=np.array([q['time'] for q in N]); bad=[u for u in t if t[0]>=0 and abs(T+lag-u).min()>.05]; onnote=sum(abs(tn-u).min()<.05 for u in bad); F[0]+=len(bad); F[1]+=len(O)
    print(k,f'lag {1000*lag:.0f}ms',{n:f'{100*a/b:.0f}% of {b}' for n,(a,b) in r.items()},'written',len(O),dict(Counter(x for _,x in O)),'extra',len(bad),'of these on a note',onnote)
print({n:f'{100*a/b:.0f}% of {b}' for n,(a,b) in S.items()},'extra',F); print(dict(mix))
