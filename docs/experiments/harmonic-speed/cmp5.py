import json,time,sys,os,numpy as np
sys.path.insert(0,'/tmp/opt');import fast5 as fast
m=json.load(open('/tmp/mockdata2.json'));ref=json.load(open('ref.json'))
TR={i:fast.Track(m['det'][i]) for i in ref['ids']}
a,b=ref['ids'][:2];fast.pair_scores(TR[a],TR[b]);fast.pair_harmony(TR[a],TR[b])
res={}
for a in ref['ids']:
    for b in ref['ids']:
        if a!=b: res[(a,b)]=fast.pair_scores(TR[a],TR[b])
ds=[];dst=[];nan=0
for a,b,g,i,j,s,st in ref['out']:
    S,ST=res[(a,b)][g];ds.append(S[i,j]-s);v=ST[i,j]
    if np.isnan(v):nan+=1;continue
    dst.append(int(np.floor(v+.5))-st)
ds=np.abs(ds);dst=np.abs(dst)
print('Normal exact',np.mean(ds==0).round(4),'max',ds.max(),'Strict exact',np.mean(dst==0).round(4),'max',dst.max(),'nan',nan)
# harmony aggregates from the reference vs pruned
from collections import defaultdict
R=defaultdict(dict)
for a,b,g,i,j,s,st in ref['out']:
    d=R[(a,b,g)];d.setdefault(j,[0,0]);d[j][0]=max(d[j][0],s);d[j][1]=max(d[j][1],st)
diff=[]
for a in ref['ids']:
    for b in ref['ids']:
        if a==b: continue
        h=fast.pair_harmony(TR[a],TR[b])
        for g in (4,8,16,32):
            v=np.array(list(R[(a,b,g)].values()));diff.append([abs(h[g][0]-v[:,0].mean()),abs(h[g][1]-v[:,1].mean())])
diff=np.array(diff);print('harmony avg diff: max Normal',diff[:,0].max().round(3),'max Strict',diff[:,1].max().round(3))
ids=list(m['det']);TR={i:fast.Track(m['det'][i]) for i in ids}
for fn in ('pair_scores','pair_harmony'):
    f=getattr(fast,fn);n=0;t=time.perf_counter()
    for a in ids:
        for b in ids:
            if a!=b: f(TR[a],TR[b]);n+=1
    print(fn,'ms/pair',round((time.perf_counter()-t)/n*1000,2))
t=time.perf_counter();[fast.Track(m['det'][i]) for i in ids];print('per track ms',round((time.perf_counter()-t)/len(ids)*1000,1))
