"""how long a note is held: for every note, step by step after its start, does it still sound? Learned from true lengths"""
import sys; sys.path.insert(0,'/home/user/w/v5')
from learn2 import *; import lightgbm as l; from holds import *; from concurrent.futures import ProcessPoolExecutor
def data(n):
    Z=np.load(f'/home/user/w/v5/c/{n}.npz'); N=np.load(f'/home/user/w/v5/c/net_{n}.npz'); d=G(n); T=truth(n); k=np.flatnonzero(d['w']>=0); rng=np.random.default_rng(0); t,p=d['t'][k],d['p'][k]; o=np.argsort(t); k,t,p=k[o],t[o],p[o]
    F,ix,st=measure(Curves(N,Z['yn'].astype(np.float32)),t,p); te=np.array([T[j]['e'] for j in d['w'][k]]); y=(t[ix]+st*STEP_S<te[ix]).astype(int); return n,F,ix,st,y,t,p,te
if __name__=='__main__':
    TR=SETS['DEV']+B+['made_c','made_d','made_e','made_g']+SYN[:20]; TE=SETS['VAL']+SYNV+['made_f']
    with ProcessPoolExecutor(4) as x: R={r[0]:r[1:] for r in x.map(data,TR+TE)}
    X=np.concatenate([R[n][0] for n in TR]); y=np.concatenate([R[n][3] for n in TR]); w=np.concatenate([1/np.bincount(R[n][1])[R[n][1]] for n in TR]); print(X.shape,y.mean())
    m=l.train(dict(objective='binary',learning_rate=.06,num_leaves=15,min_data_in_leaf=100,lambda_l2=5.,feature_fraction=.5,bagging_fraction=.6,bagging_freq=1,verbose=-1,num_threads=4,max_bin=63),l.Dataset(X,y,weight=w),250); m.save_model('/home/user/w/v5/model_held.txt')
    from ends import end_of; import scipy.ndimage as nd
    for nm,S in dict(real=SETS['VAL'],house=SYNV,f=['made_f']).items():
        a=[];b=[]
        for n in S:
            F,ix,st,y_,t,p,te=R[n]; e=lengths(m.predict,F,ix,st,len(t)); L=te-t; a+=list(np.c_[e,L]); A=nd.median_filter(np.load(f'/home/user/w/v5/c/net_{n}.npz')['yn_note'].astype(np.float32),(3,1)); f=np.round(t*22050/256).astype(int)
            for i in range(len(t)): nx=f[(p==p[i])&(f>f[i])]; b.append([(end_of(A,f[i],p[i]-21,.12,.6,1,nx.min() if len(nx) else 10**9)-f[i])*256/22050,L[i]])
        for q,v in(('old rule',b),('learned',a)): v=np.array(v); r=v[:,0]-v[:,1]; print(f'{nm:6}{q:9} within 25% or 60 ms: {100*(abs(r)<np.maximum(.06,.25*v[:,1])).mean():.0f}%  typical error {1000*np.median(abs(r)):.0f} ms  bias {1000*np.median(r):.0f} ms')
