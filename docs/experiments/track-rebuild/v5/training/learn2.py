"""second look: the first model's opinion about the neighbours becomes evidence. Scores leave a whole song out"""
import sys; sys.path.insert(0,'/home/user/w/v5')
from learn import *; import learn
from joblib import Parallel,delayed
INT=(-36,-31,-28,-24,-19,-12,-7,-5,-4,-3,-2,-1,1,2,3,4,5,7,12,19,24,28,31,36)
def context(t,p,P,ib):
    """what the first look says at the same moment on other keys, just before and after on this key, and in the same place of other bars"""
    fr=np.round(t*50).astype(int); n=fr.max()+60; k_=0; A=np.zeros((n,88+80),np.float32); B=A.copy(); s=P[:,1]+P[:,2]
    np.maximum.at(A,(fr+4,p-21+40),P[:,2]); np.maximum.at(B,(fr+4,p-21+40),s); W=np.maximum.reduce([np.roll(A,d,0) for d in(-2,-1,0,1,2)]); WB=np.maximum.reduce([np.roll(B,d,0) for d in(-2,-1,0,1,2)]); i,k=fr+4,p-21+40; F=[P[:,2],s]
    for d in INT: F.append(W[i,k+d])
    F+=[W[i].sum(1),(W[i]>.5).sum(1).astype(float),np.stack([W[i,k%12+12*o] for o in range(14)],1).max(1),(W[i]*(np.arange(168)<k[:,None])).sum(1)]
    for d in(-12,-9,-6,-4,4,6,9,12): F.append(A[np.clip(i+d,0,n-1),k])
    for b in(1,2,4,8,16):
        v=[]
        for m in(-3,-2,-1,1,2,3):
            j=np.round(i+m*b*ib*50).astype(int); ok=(j>=0)&(j<n-8); v.append(np.where(ok,W[np.clip(j,0,n-1),k],np.nan))
        v=np.array(v); F.append(np.nan_to_num(np.nanmean(v,0),nan=-1.)); 
    bz=np.array([A[:,q].sum() for q in range(168)]); F+=[bz[k],bz[k]/(bz.max()+1e-9),(bz[k]/(1e-9+np.array([bz[q%12::12].sum() for q in k]))),np.array([bz[q%12::12].sum() for q in range(168)])[k]/(bz.sum()+1e-9)]
    import warnings; warnings.simplefilter('ignore'); return np.stack(F,1)
def one_per_key(t,p,s,gap=.07):
    """of several candidates on one key in the same moment, the best"""
    keep=np.zeros(len(t),bool)
    for k in np.unique(p):
        ix=np.flatnonzero(p==k); taken=[]
        for i in ix[np.argsort(-s[ix])]:
            if all(abs(t[i]-u)>gap for u in taken): keep[i]=True; taken.append(t[i])
    return keep
def curve(n,P,targets=(.02,.05,.10),w1=.4):
    d=G(n); T=truth(n); t0,p0,y0,w0=d['t'],d['p'],d['y'],d['w']; s=P[:,2]+w1*P[:,1]; hot=s>.15; k=np.flatnonzero(hot); k=k[one_per_key(t0[k],p0[k],s[k])]; o=k[np.argsort(-s[k])]; y=y0[o]; wr=np.cumsum(y==0)/np.arange(1,len(y)+1); tt=np.array([q['t'] for q in T]); tp=np.array([q['p'] for q in T]); r=[]
    for g in targets:
        ok=np.flatnonzero(wr<=g); q=o[:ok[-1]+1 if len(ok) else 0]; t,p=t0[q],p0[q]; ex=len(set(w0[q])-{-1}); nm=sum(((abs(t-a)<.06)&((p-b)%12==0)).any() for a,b in zip(tt,tp)); r+=[100*nm/len(T),100*ex/len(T),float(s[q[-1]]) if len(q) else 1]
    return r
def ib(n): return float(np.load(f'/home/user/w/v5/c/{n}.npz')['ib'])
song=lambda n:n.replace('_b','').replace('_v1','')
def train2(names,**k):
    """first model, its opinion on each training song from models that never saw it, second model"""
    u=sorted({song(n) if 'made' not in n else 'made' for n in names if n[:3]!='syn'}); K=k.pop('folds',5); g=lambda n:(int(n[3:]) if n[:3]=='syn' else u.index(song(n) if 'made' not in n else 'made'))%K; gr=range(K); O={}
    def inner(h):
        m=fit([n for n in names if g(n)!=h],**k)
        return {n:m.predict_proba(G(n)['X']) for n in names if g(n)==h}
    for h in gr: O.update(inner(h))
    m1=fit(names,**k); X=[];y=[];w=[]
    for n in names:
        d=G(n); hot=O[n][:,1]+O[n][:,2]>.03; X.append(np.c_[d['X'],context(d['t'],d['p'],O[n],ib(n))][hot]); y.append(d['y'][hot]); w.append(np.full(hot.sum(),1/np.sqrt((d['y']==2).sum())))
    X,y,w=map(np.concatenate,(X,y,w)); m2=Lgb(k.get('it2',300),k.get('leaf',15),60,5.,.3,.05).fit(X,y,w/w.mean()); return m1,m2
def apply2(ms,n):
    d=G(n); P=ms[0].predict_proba(d['X']); hot=P[:,1]+P[:,2]>.03; Q=P*0; Q[:,0]=1; Q[hot]=ms[1].predict_proba(np.c_[d['X'],context(d['t'],d['p'],P,ib(n))][hot]); return P,Q

def at(n,P,ths=(.3,.4,.5,.6),w1=.4):
    """found by name, exact, false starts (counts) with one threshold for all songs"""
    d=G(n); T=truth(n); s=P[:,2]+w1*P[:,1]; k=np.flatnonzero(s>min(ths)); k=k[one_per_key(d['t'][k],d['p'][k],s[k])]; tt=np.array([q['t'] for q in T]); tp=np.array([q['p'] for q in T]); r=[]
    for h in ths: q=k[s[k]>h]; t,p=d['t'][q],d['p'][q]; r.append([sum(((abs(t-a)<.06)&((p-b)%12==0)).any() for a,b in zip(tt,tp)),len(set(d['w'][q])-{-1}),(d['y'][q]==0).sum(),len(q),len(T)])
    return np.array(r)
def report(title,ms,sets=None,ths=(.3,.4,.5,.6),verbose=False):
    for nm,S in (sets or dict(real=SETS['VAL'],house=SYNV,made=['made_f'])).items():
        S=[n for n in S if __import__('os').path.exists(f'/home/user/w/v5/c/feat_{n}.npz')]
        if not S: continue
        R=[at(n,apply2(ms,n)[1],ths) for n in S]
        for n,r in zip(S,R) if verbose else (): print('   ',f'{n[:16]:16}',' | '.join(f'{100*a/N:3.0f} {100*b/N:3.0f} false {100*c/max(1,m):4.1f}' for a,b,c,m,N in r))
        r=sum(R); print(f'{title:18}{nm:6}',' | '.join(f'>{h} name {100*a/N:3.0f} exact {100*b/N:3.0f} false {100*c/max(1,m):4.1f}%' for h,(a,b,c,m,N) in zip(ths,r)),flush=True)
from pick import pick
def written(n,Q,a,b):
    d=G(n); T=truth(n); k=pick(d['t'],d['p'],Q,a,b); t,p,y=d['t'][k],d['p'][k],d['y'][k]; tt=np.array([q['t'] for q in T]); te=np.array([q['e'] for q in T]); tp=np.array([q['p'] for q in T])
    nm=sum(((abs(t-a_)<.06)&((p-b_)%12==0)).any() for a_,b_ in zip(tt,tp)); ex=len(set(d['w'][k])-{-1}); gone=[not((tt<u+.06)&(te+.2>u)&((tp-v)%12==0)).any() for u,v in zip(t,p)]
    return np.array([nm,ex,(y==0).sum(),(y==1).sum(),sum(gone),len(k),len(T)])
def table(title,ms,S,ab=((.3,.45),(.4,.55),(.5,.65),(.6,.75)),verbose=False):
    Q={n:apply2(ms,n)[1] for n in S}
    for a,b in ab:
        R=[written(n,Q[n],a,b) for n in S]
        for n,(nm,ex,f,o,g,m,N) in zip(S,R) if verbose else (): print(f'     {n[:16]:16} name {100*nm/N:3.0f} exact {100*ex/N:3.0f} | false start {100*f/max(1,m):4.1f}% not there {100*g/max(1,m):4.1f}% octave {100*o/max(1,m):4.1f}%')
        nm,ex,f,o,g,m,N=sum(R); print(f'{title:14} {a} {b} name {100*nm/N:3.0f} exact {100*ex/N:3.0f} | false start {100*f/max(1,m):4.1f}% not there {100*g/max(1,m):4.1f}% octave {100*o/max(1,m):4.1f}%',flush=True)
def frontier(title,ms,S,fs=(3,5,10)):
    """found by name and exactly, at the threshold where a given share of the written notes has no true start"""
    Q={n:apply2(ms,n)[1] for n in S}; R=[]
    for a in np.arange(.14,.86,.06):
        nm,ex,f,o,g,m,N=sum(written(n,Q[n],a,min(.95,a+.15)) for n in S); R.append((100*f/max(1,m),100*nm/N,100*ex/N,100*g/max(1,m)))
    R=np.array(R)[::-1]; x=np.maximum.accumulate(R[:,0]); print(f'{title:14}',' | '.join(f'at {v}% false: name {np.interp(v,x,R[:,1]):.0f} exact {np.interp(v,x,R[:,2]):.0f} not there {np.interp(v,x,R[:,3]):.1f}%' for v in fs),flush=True)
def trio(nm,ms): frontier(nm+' real',ms,SETS['VAL']); frontier(nm+' house',ms,SYNV,(5,10,20)); frontier(nm+' f',ms,['made_f'],(1,2,3))
B=[n+'_b' for n in SETS['DEV']]; ALL=SETS['DEV']+B+MADE+SYN
if __name__=='__main__':
    import time,pickle
    for nm,S in dict(real_made=SETS['DEV']+B+MADE,all=ALL,syn_only=SYN+MADE).items(): t=time.time(); ms=train2(S); pickle.dump(ms,open(f'/home/user/w/v5/m_{nm}.pk','wb')); print(nm,'seconds',round(time.time()-t)); report(nm,ms)
