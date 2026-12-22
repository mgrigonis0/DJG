import json,time,numpy as np,sys
sys.path.insert(0,'/tmp/opt');import fast
m=json.load(open('/tmp/mockdata2.json'));ref=json.load(open('ref.json'))
t0=time.perf_counter();TR={i:fast.Track(m['det'][i]) for i in ref['ids']};t1=time.perf_counter()
res={};tp=time.perf_counter()
for a in ref['ids']:
    for b in ref['ids']:
        if a!=b: res[(a,b)]=fast.pair_scores(TR[a],TR[b])
tq=time.perf_counter()
ds=[];dst=[];nan=0
for a,b,g,i,j,s,st in ref['out']:
    S,ST=res[(a,b)][g];ds.append(S[i,j]-s)
    v=ST[i,j]
    if np.isnan(v):nan+=1;continue
    dst.append(int(np.floor(v+.5))-st)
ds=np.abs(ds);dst=np.abs(dst)
print('prep s',round(t1-t0,2),'pairs',len(res),'s/pair',round((tq-tp)/len(res),4))
print('Normal: exact',np.mean(ds==0).round(4),'max diff',ds.max(),' Strict: exact',np.mean(dst==0).round(4),'max diff',dst.max(),'left to exact scorer',nan)
