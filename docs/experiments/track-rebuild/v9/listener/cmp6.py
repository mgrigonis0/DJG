"""compares mixes of listeners on the 37 songs: python3 own/cmp6.py 'a2:.3,a5:.7' 'a5:.5,a6:.5' ..."""
import sys,numpy as np; sys.path.insert(0,'/home/user/w/own'); import score,vs
L=lambda g,k:np.load(f'own/{g}_{k}.npy')[0].T.astype(np.float32); T={k:score.truth(k) for k in range(900,937)}
for m in sys.argv[1:]:
    W=[(a,float(b)) for a,b in(x.split(':') for x in m.split(','))]; P={k:score.peaks(sum(w*L(g,k) for g,w in W)) for k in T}
    for h in(.72,.75,.78,.81):
        r=[]
        for S in(score.DEV,score.FINAL):
            for bass in(0,1):
                n=f=x=w=e=0
                for k in S:
                    t,p,s=P[k]; g=(s>h)&((p<48)|(not bass)); q=T[k][(T[k][:,1]<48)|(not bass)]
                    if not len(q) : w+=g.sum(); e+=g.sum(); continue
                    ok,u=score.match(q[:,0],q[:,1],t[g],p[g],1); nm=[((abs(t[g]-a[0])<.06)&((p[g]-a[1])%12==0)).any() for a in q]; full=T[k]; bad=[not((abs(full[:,0]-a)<.06)&((full[:,1]-b)%12==0)).any() for a,b in zip(t[g],p[g])]
                    n+=len(q); x+=ok.sum(); f+=np.sum(nm); w+=g.sum(); e+=np.sum(bad)
                r.append(f"{'bass' if bass else 'all '} exact {100*x/n:.0f} name {100*f/n:.0f} wrong {100*e/max(1,w):.1f}")
        print(f'{m:28}{h} | DEV',' ; '.join(r[:2]),'| FINAL',' ; '.join(r[2:]),flush=True)
