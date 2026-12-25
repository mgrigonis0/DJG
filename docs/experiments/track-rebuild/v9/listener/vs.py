"""the listener alone, one threshold, by the program's own measure: python3 vs.py tag set"""
import sys,numpy as np; A=sys.argv[1:]; sys.path.insert(0,'/home/user/w/own'); import score
def st(T,t,p):
    tt,tp,te=T[:,0],T[:,1],T[:,0]+T[:,2]; D=abs(tt[:,None]-t[None])<.06; E=tp[:,None]==p[None]; C=(tp[:,None]-p[None])%12==0
    return np.array([len(tt),len(t),(D&C).any(1).sum(),(D&E).any(1).sum(),(~(D&C).any(0)).sum(),(~(D&E).any(0)).sum()])
def sh(n,r): print(f'{n:22} written {r[1]:5.0f} | found: name {100*r[2]/r[0]:.0f} exact key {100*r[3]/r[0]:.0f} | wrong: name {100*r[4]/r[1]:.1f} exact key {100*r[5]/r[1]:.1f}')
if __name__=='__main__':
    S=getattr(score,A[1])
    for f in A[2:]:
        import json; sys.path.insert(0,'/home/user/w/v5'); from score import peaks
        import importlib.util as u; q=u.spec_from_file_location('s5','/home/user/w/v5/score.py'); m=u.module_from_spec(q); q.loader.exec_module(m); r=0
        for k in S: B=m.load(f'/home/user/w/v5/out/{f}_syn{k:03d}.json'); r=r+st(score.truth(k),np.array([b['t'] for b in B]),np.array([b['p'] for b in B]))
        sh(f,r)
    P={k:(score.truth(k),*score.peaks((np.load(f'/home/user/w/own/{A[0]}_{k}.npy')[0].T if A[0]!='bp' else np.load(f'/home/user/w/own/bp_{k}.npy')))) for k in S}
    for h in(.3,.4,.5,.6,.7,.8,.9): sh(f'{A[0]} alone at {h}',sum(st(T,t[s>h],p[s>h]) for T,t,p,s in P.values()))
