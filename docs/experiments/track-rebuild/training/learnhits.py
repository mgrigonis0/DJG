import sys,json,os,time,pickle; sys.path.insert(0,'/home/user/w/v5')
import numpy as np, soundfile as sf, lightgbm as l; from hits import *; from truths import SETS,SYN,SYNV; from drumeval import true_hits; from concurrent.futures import ProcessPoolExecutor
def path(n): return '/home/user/w/'+('syn/' if n[:3]=='syn' else 'ref/ex/')+n
def hits_of(n):
    if n[:3]=='syn':
        H=json.load(open(path(n)+'.truth.json'))['hits']; return np.array(sorted({h[0] for h in H})),np.array(sorted({h[0] for h in H if h[1]=='kick'}))
    if not os.path.exists(path(n)+'.drums.wav'): return np.array([]),np.array([])
    o=true_hits(n); lo,mid,hi=[v[1] for v in o]; al=np.sort(np.concatenate([lo,mid,hi])); u=[]
    for t in al:
        if not u or t-u[-1]>.035: u.append(t)
    return np.array(u),lo
def prep(n):
    f=f'/home/user/w/v5/c/hit_{n}.npz'
    if os.path.exists(f): return n
    y=sf.read(path(n)+'.wav',dtype='float32')[0]; y=np.stack([y,y]) if y.ndim==1 else y.T; ib=60/json.load(open(path(n)+'.grid.json'))[0]['bpm']; t,X=measure(y,ib); A,K=hits_of(n); lab=[]
    for T in(A,K):
        z=np.zeros(len(t),int)
        for u in T:
            j=abs(t-u).argmin()
            if abs(t[j]-u)<.035: z[j]=1
        lab.append(z)
    np.savez(f,t=t,X=X,hit=lab[0],kick=lab[1],A=A,K=K,ib=ib); return n
D=lambda n:np.load(f'/home/user/w/v5/c/hit_{n}.npz')
def tr(X,y,w,it=250): return l.train(dict(objective='binary',learning_rate=.05,num_leaves=15,min_data_in_leaf=40,lambda_l2=5.,feature_fraction=.2,bagging_fraction=.7,bagging_freq=1,verbose=-1,num_threads=4,max_bin=63),l.Dataset(X,y,weight=w),it)
def train(N,it=250):
    d={n:{k:D(n)[k] for k in('t','X','hit','kick','ib')} for n in N}; W={n:np.full(len(d[n]['t']),(1. if n[:3]=='syn' else 2.)) for n in N}; cat=lambda M,k:np.concatenate([d[n][k] for n in M]); gr={n:(int(n[3:])%4 if n[:3]=='syn' else SETS['DEV'].index(n.replace('_nd','').replace('_b',''))%4 if n.replace('_nd','').replace('_b','') in SETS['DEV'] else hash(n)%4) for n in N}; O={}
    for h in range(4):
        M=[n for n in N if gr[n]!=h]; m=[tr(cat(M,'X'),cat(M,k),np.concatenate([W[n] for n in M]),it) for k in('hit','kick')]
        for n in N:
            if gr[n]==h: O[n]=np.stack([q.predict(d[n]['X']) for q in m],1)
    w=np.concatenate([W[n] for n in N]); m1=[tr(cat(N,'X'),cat(N,k),w,it) for k in('hit','kick')]; C=np.concatenate([np.c_[d[n]['X'],around(d[n]['t'],O[n],float(d[n]['ib']))] for n in N]); return m1+[tr(C,cat(N,k),w,it) for k in('hit','kick')]
def ev(title,ms,S,ths=(.3,.5,.7),verbose=False):
    for q,nm in((0,'hit'),(1,'kick')):
        s=[]
        for th in ths:
            tot=np.zeros(4)
            for n in S:
                d=D(n); P=opinion([m.predict for m in ms],d['t'],d['X'],float(d['ib'])); k=choose(d['t'],P[:,q],th); T=d['A'] if q==0 else d['K']; t=d['t'][k]; r=np.array([sum(abs(t-u).min()<.035 for u in T) if len(t) else 0,len(T),sum(abs(T-u).min()>.04 for u in t) if len(T) else len(t),len(t)]); tot+=r
                if verbose and th==ths[1]: print('    ',nm,n[:18],f'{r[0]:.0f}/{r[1]:.0f} false {r[2]:.0f}/{r[3]:.0f}')
            s.append(f'>{th}: found {100*tot[0]/max(1,tot[1]):.0f}% false {100*tot[2]/max(1,tot[3]):.1f}%')
        print(f'{title:12}{nm:5}',' | '.join(s),flush=True)
if __name__=='__main__':
    R6=SETS['DEV']+[n+'_b' for n in SETS['DEV']]; TR=R6+[n+'_nd' for n in R6]+SYN+[f'syn{k:03d}' for k in range(32,96)]
    with ProcessPoolExecutor(4) as x: print(len(list(x.map(prep,TR+SETS['VAL']+SYNV))))
    for n in SETS['DEV'][:3]+SYNV[:3]: d=D(n); print(n,len(d['t']),d['hit'].sum(),len(d['A']),d['kick'].sum(),len(d['K']))
    t=time.time(); ms=train(TR); print('trained',round(time.time()-t)); pickle.dump(ms,open('/home/user/w/v5/m_hits.pk','wb')); ev('real',ms,SETS['VAL'],verbose=True); ev('house',ms,SYNV)
