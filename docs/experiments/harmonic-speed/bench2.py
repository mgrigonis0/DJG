import json,time,sys,numpy as np
sys.path.insert(0,'/tmp/opt');import fast
m=json.load(open('/tmp/mockdata2.json'));ids=list(m['det'])
t0=time.perf_counter();TR={i:fast.Track(m['det'][i]) for i in ids}
for t in TR.values():
    for g in (4,8,16,32): t.sec(g)
t1=time.perf_counter();print('per-track prep ms',round((t1-t0)/len(ids)*1000,1))
fast.pair_scores(TR[ids[0]],TR[ids[1]])
n=0;t0=time.perf_counter()
for a in ids:
    for b in ids:
        if a!=b: fast.pair_scores(TR[a],TR[b]);n+=1
dt=(time.perf_counter()-t0)/n;print('pairs',n,'ms/pair',round(dt*1000,2))
import os;print('cpu',os.cpu_count())
