"""of the true notes that were missed: does anything in the sound come up at that key at that moment? Compared with keys where nothing starts"""
import sys,numpy as np; sys.path.insert(0,'/home/user/w/own'); import score
tag,h=sys.argv[1],float(sys.argv[2]); rg=np.random.default_rng(0)
def rise(X,f,k):
    o=[]
    for hh in(0,36,57,72):
        c=3*k+13+hh
        if c+1>=348: break
        x=X[1:3,c-1:c+2].astype(float).max(1)*.4; a=x[:,max(0,f-7):max(1,f-2)].mean(1); b=x[:,f:f+5].max(1); lv=x[:,f:f+5].max(1); o.append((b-a).max() if lv.max()>25 else 0)
    return np.sort(o)[-2] if len(o)>1 else o[0]
tot=[];bg=[]
for k in score.DEV:
    if k==934: continue
    X=np.load(f'own/x/syn{k}.npz')['X']; T=score.truth(k); t,p,s=score.peaks(np.load(f'own/{tag}_{k}.npy')[0].T); g=s>h; ok,_=score.match(T[:,0],T[:,1],t[g],p[g],1); r=np.array([rise(X,min(int(round(a[0]*score.FPS)),X.shape[2]-6),int(a[1])-21) for a in T]); near=np.array([rise(X,min(int(round(a[0]*score.FPS))+int(rg.integers(8,16)),X.shape[2]-6),int(a[1])-21) for a in T]); tot+=list(zip(r,ok)); bg+=list(near); print(k,'found: rises',round(100*(r[ok]>4).mean()) if ok.any() else '-','| missed: rises',round(100*(r[~ok]>4).mean()) if (~ok).any() else '-',f'({(~ok).sum()} missed) | same key a moment later',round(100*(near>4).mean()))
r,ok=np.array(tot).T; ok=ok>0; print('ALL found',(r[ok]>4).mean().round(2),'missed',(r[~ok]>4).mean().round(2),'moment later',(np.array(bg)>4).mean().round(2))
