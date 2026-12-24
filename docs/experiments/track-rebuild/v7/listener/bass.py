import sys,numpy as np; sys.path.insert(0,'/home/user/w/own'); import score,vs
L=lambda g,k:np.load(f'own/{g}_{k}.npy')[0].T.astype(np.float32)
P=[(k,score.truth(k),*score.peaks(.3*L('a2',k)+.7*L('a5',k))) for k in score.DEV+score.FINAL]
for lo,hi in((21,36),(36,48),(48,60),(60,72),(72,109)):
    for a,b in((.4,.5),(.5,.6),(.6,.7),(.7,.78),(.78,.9),(.9,1.01)):
        n=w=e=0
        for k,T,t,p,s in P:
            g=(s>a)&(s<=b)&(p>=lo)&(p<hi); r=vs.st(T,t[g],p[g]) if g.any() else np.zeros(6); n+=r[1]; w+=r[4]; e+=r[5]
        print(f'keys {lo}-{hi} clear {a}-{b}: {n:.0f} candidates, right name {100*(1-w/max(1,n)):.0f} right key {100*(1-e/max(1,n)):.0f}')
for B in(.78,.7,.6,.5,.4):
    for S in('DEV','FINAL'): vs.sh(f'{S} bass from {B}',sum(vs.st(T,t[g],p[g]) for k,T,t,p,s in P if k in getattr(score,S) for g in[s>np.where(p<48,B,.78)]))
