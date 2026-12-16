import numpy as np,sys
sys.argv=['x']; exec(open('/tmp/v3/variants.py').read().split("if __name__=='__main__':")[0])
rng=np.random.default_rng(1); names=list(V); picks={n:0 for n in names}; held={n:[] for n in names}; chosen=[]
cache={}
for it in range(200):
    pm_=rng.permutation(merpk); pf_=rng.permutation(fmak)
    A=(list(pm_[:25]),list(pf_[:26])); B=(list(pm_[25:]),list(pf_[26:]))
    trainsc={n:np.nanmean(evaluate(A[0],A[1],*V[n])[:3]) for n in names}
    best=max(trainsc,key=trainsc.get); picks[best]+=1
    tests={n:np.nanmean(evaluate(B[0],B[1],*V[n])[:3]) for n in names}
    for n in names: held[n].append(tests[n])
    chosen.append(tests[best]-tests['A v2.1 (now)'])
print('times each variant chosen on training half:',picks)
for n in names: print(f"{n:28s} held-out mean of 3 refs {np.mean(held[n]):.2f}")
print('held-out gain of the chosen variant over v2.1: mean',round(np.mean(chosen),3),' share of splits where it helps',round(np.mean(np.array(chosen)>0),2))
# bootstrap C - A on full data, each ref
for ri,rn in enumerate(['listeners','echonest','consensus','mik']):
    d=[]
    for it in range(300):
        km=list(rng.choice(merpk,len(merpk))); kf=list(rng.choice(fmak,len(fmak)))
        a=evaluate(km,kf,*V['A v2.1 (now)'])[ri]; c=evaluate(km,kf,*V['C B + wide beat salience'])[ri]; d.append(c-a)
    print(rn,'C minus A: mean',round(np.nanmean(d),3),'95% CI',np.nanpercentile(d,[2.5,97.5]).round(3))
