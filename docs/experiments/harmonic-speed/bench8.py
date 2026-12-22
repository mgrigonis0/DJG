import json,time,sys,numpy as np
sys.path.insert(0,'/tmp/opt');import fast8 as fast
m=json.load(open('/tmp/mockdata2.json'));ids=list(m['det'])
t=time.perf_counter();TR={i:fast.Track(m['det'][i]) for i in ids}
for x in TR.values(): fast.prep(x)
print('per track prep ms',round((time.perf_counter()-t)/len(ids)*1e3,1))
fast.pair_scores(TR[ids[0]],TR[ids[1]]);fast.pair_harmony(TR[ids[0]],TR[ids[1]])
for rep in range(3):
  for fn in ('pair_harmony','pair_scores'):
    f=getattr(fast,fn);n=0;t=time.perf_counter()
    for a in ids:
        for b in ids:
            if a!=b: f(TR[a],TR[b]);n+=1
    print(rep,fn,'ms/pair',round((time.perf_counter()-t)/n*1e3,3),'pairs',n)
