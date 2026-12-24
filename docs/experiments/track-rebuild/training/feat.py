import sys; sys.path.insert(0,'/home/user/w/v5')
from truths import *; from weigh import *; from concurrent.futures import ProcessPoolExecutor
def label(n,t,p):
    """2 the note starts here, 1 its name does, 0 neither; and which true note it is"""
    T=truth(n); y=np.zeros(len(t),int); w=np.full(len(t),-1); tt=np.array([q['t'] for q in T]); tp=np.array([q['p'] for q in T])
    for k in range(len(t)):
        near=abs(tt-t[k])<.06
        if ((tp-p[k])%12==0)[near].any(): y[k]=1
    for j in range(len(T)):                    # each true note takes its nearest candidate
        c=np.flatnonzero((p==tp[j])&(abs(t-tt[j])<.06))
        if len(c): k=c[abs(t[c]-tt[j]).argmin()]; y[k]=2; w[k]=j
    return y,w
def one(n):
    Z=np.load(f'/home/user/w/v5/c/{n}.npz'); t,p,X,names=weigh(np.load(f'/home/user/w/v5/c/net_{n}.npz'),Z['yn'],Z['hits'],float(Z['ib'])); y,w=label(n,t,p); np.savez(f'/home/user/w/v5/c/feat_{n}.npz',t=t,p=p,X=X,y=y,w=w,names=names); return n,len(t),(y==2).sum(),(y==1).sum(),len(truth(n))
if __name__=='__main__':
    with ProcessPoolExecutor(4) as x:
        for r in x.map(one,sys.argv[1:] or SETS['DEV']+SETS['VAL']+MADE): print(*r)
