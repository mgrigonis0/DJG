import pickle,json,numpy as np,pandas as pd,sys
from scipy.stats import spearmanr,percentileofscore
exec(open('/tmp/v4/base.py').read().split('TIMBRE=')[0])
T=pickle.load(open('/tmp/cache/timbre.pkl','rb')); HF=pickle.load(open('/tmp/cache/hf.pkl','rb')); H2=pickle.load(open('/tmp/cache/hf2.pkl','rb'))
for k in F:
    f,b=F[k]; n=len(f['loud'])
    for src in (T[k],HF[k],H2[k]):
        for a,v in src.items():
            v=np.asarray(v)[:n]; f[a]=np.pad(v,(0,n-len(v)),mode='edge')
allk=list(F)
def pooled(a): return np.concatenate([F[k][0][a] for k in allk])
# anchors for new features: same percentiles of the 114-track pool that the old anchors sit at
A=dict(en.ANCHORS)
def match(new,old):
    po,pn=pooled(old),pooled(new); lo,hi=en.ANCHORS[old]
    return tuple(np.percentile(pn,[percentileofscore(po,lo),percentileofscore(po,hi)]))
A['flat_hi']=match('flat_hi','flat'); A['flat_floor']=match('flat_floor','flat')
A['bright_hi']=match('bright_hi','bright'); A['full_hi']=match('full_hi','full')
for a in ('hf_rate','hf_flux','hf2_rate','hf2_flux'): A[a]=tuple(np.percentile(pooled(a),[5,95]))
def raw2(k,w):
    f,b=F[k]; e=sum(w[a]*en.scale(f[a],*A[a]) for a in w)/sum(w.values())
    c=en._smooth(e,en.SMOOTH_S); return 1+9*np.sort(c)[len(c)//2:].mean()
def ev(km,kf,w):
    sm=[raw2(k,w) for k in km]; r1=spearmanr(sm,[merp[k[5:]]['people'] for k in km])[0]
    ids=[int(k[4:]) for k in kf]; sf=[raw2(k,w) for k in kf]
    r2=spearmanr(sf,mk.echonest_energy.loc[ids])[0]; r4=spearmanr(sf,mk.mik.loc[ids])[0]
    ca=[(s_,i) for s_,i in zip(sf,ids) if agree.loc[i]]
    r3=spearmanr([a for a,_ in ca],cons.loc[[i for _,i in ca]])[0]
    return r1,r2,r3,r4
W=dict(en.WEIGHTS)
def sub(w,**kw):
    w=dict(w)
    for old,new in kw.items():
        if new is None: w.pop(old)
        elif isinstance(new,str): w[new]=w.pop(old)
        else: w[old]=new
    return w
V={'v3 (now)':W,
   'floor flatness (MP3 fix only)':sub(W,flat='flat_floor'),
   'timbre from 150 Hz up':sub(W,flat='flat_hi',bright='bright_hi',full='full_hi'),
   'timbre 150Hz+, no loudness':sub(sub(W,flat='flat_hi',bright='bright_hi',full='full_hi'),loud=None),
   'v3, no loudness':sub(W,loud=None)}
base5=V['timbre from 150 Hz up']
for hfk in ('hf_rate','hf_flux'):
    for wt in (0.05,0.10,0.15): V[f'150Hz+ & {hfk} {wt}']=dict(base5,**{hfk:wt})
if __name__=='__main__':
    print('anchors',{a:np.round(A[a],2) for a in ('flat_hi','flat_floor','bright_hi','full_hi','hf_rate','hf_flux')})
    for n,w in V.items(): print(f'{n:34s}',np.round(ev(merpk,fmak,w),2))
    # crate vs MIK
    for n,w in V.items(): print(f'{n:34s} crate vs MIK', round(spearmanr([raw2(k,w) for k in crk],[CR[k[6:]] for k in crk])[0],2))
    rng=np.random.default_rng(1); names=list(V); picks=dict.fromkeys(names,0); held={n:[] for n in names}
    for it in range(200):
        pm_=rng.permutation(merpk); pf_=rng.permutation(fmak)
        a=(list(pm_[:25]),list(pf_[:26])); b=(list(pm_[25:]),list(pf_[26:]))
        tr={n:np.nanmean(ev(*a,V[n])[:3]) for n in names}; best=max(tr,key=tr.get); picks[best]+=1
        for n in names: held[n].append(np.nanmean(ev(*b,V[n])[:3]))
    print('chosen on training half:',picks)
    for n in names: print(f'{n:34s} held-out mean {np.mean(held[n]):.3f}  beats v3 in {np.mean(np.array(held[n])>np.array(held["v3 (now)"])):.2f} of splits')
    pickle.dump(A,open('/tmp/cache/anchors_v5.pkl','wb'))
