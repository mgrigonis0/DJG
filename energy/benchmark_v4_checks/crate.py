exec(open('/tmp/v4/base.py').read())
x=np.array([raw(k) for k in crk]); y=np.array([CR[k[6:]] for k in crk])
rng=np.random.default_rng(0); bs=[]
for i in range(3000):
    idx=rng.integers(0,len(x),len(x))
    if len(set(y[idx]))>1: bs.append(spearmanr(x[idx],y[idx])[0])
print('crate rho',round(spearmanr(x,y)[0],2),'95% CI',np.nanpercentile(bs,[2.5,97.5]).round(2))
# what does a random ranking of 13 give vs MIK? spread of rho under null
null=[spearmanr(rng.permutation(x),y)[0] for _ in range(3000)]; print('random ranking rho 95% range',np.percentile(null,[2.5,97.5]).round(2))
for k,v in sorted(zip(crk,x),key=lambda t:-t[1]): print(k[6:][:24].ljust(24),round(v,1),CR[k[6:]])
