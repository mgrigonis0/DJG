exec(open('/tmp/v4/base.py').read())
keys=fmak+crk
x=np.array([raw(k) for k in keys]); y=np.array([mk.mik.loc[int(k[4:])] if k.startswith('fma') else CR[k[6:]] for k in keys],float)
print('ours mean/sd',x.mean().round(2),x.std().round(2),' range',x.min().round(1),x.max().round(1),'| MIK mean/sd',y.mean().round(2),y.std().round(2),' range',y.min(),y.max())
rng=np.random.default_rng(3); res={'none':[],'moment':[]}; w1={'none':[],'moment':[]}; slopes=[]
for it in range(500):
    p=rng.permutation(len(keys)); a,b=p[:32],p[32:]
    sl=y[a].std()/x[a].std(); ic=y[a].mean()-sl*x[a].mean(); slopes.append((sl,ic))
    for nm,pred in [('none',np.round(x[b])),('moment',np.clip(np.round(ic+sl*x[b]),1,10))]:
        res[nm].append(np.mean(np.abs(pred-y[b]))); w1[nm].append(np.mean(np.abs(pred-y[b])<=1))
for nm in res: print(nm,'held-out mean abs error',round(np.mean(res[nm]),2),' within 1 point',round(np.mean(w1[nm]),2))
sl=np.median([s for s,_ in slopes]); ic=np.median([i for _,i in slopes]); print('median slope/intercept',round(sl,2),round(ic,2))
cal=lambda v: np.clip(ic+sl*v,1,10)
m=np.array([raw(k) for k in merpk]); print('MERP raw range',m.min().round(1),m.max().round(1),'-> calibrated',cal(m).min().round(1),cal(m).max().round(1))
print('dance calibrated range',cal(x).min().round(1),cal(x).max().round(1))
