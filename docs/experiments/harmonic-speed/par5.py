import json,time,sys,numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/tmp/opt');import fast2,fast8
m=json.load(open('/tmp/mockdata2.json'));ids=list(m['det'])
TR=None
def init():
    global TR;TR={i:fast2.Track(m['det'][i]) for i in ids}
    for t in TR.values(): fast8.prep(t)
    fast8.pair_harmony(TR[ids[0]],TR[ids[1]])
def row(a):
    return [fast8.pair_harmony(TR[a],TR[b]) for b in ids if b!=a]
if __name__=='__main__':
    for w in (1,2):
        with ProcessPoolExecutor(w,initializer=init) as ex:
            list(ex.map(row,ids[:w]))
            t=time.perf_counter();
            for _ in range(3): list(ex.map(row,ids))
            n=3*len(ids)*(len(ids)-1);print(w,'workers ms/pair',round((time.perf_counter()-t)/n*1e3,3))
