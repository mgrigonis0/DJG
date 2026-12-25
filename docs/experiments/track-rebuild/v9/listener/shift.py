import sys,json,numpy as np; sys.path.insert(0,'/home/user/w/own'); import lag; from concurrent.futures import ProcessPoolExecutor; W='/home/user/w/syn/'
def job(k):
    lag_=np.arange; import re
    r=lag.job(k); return k,r[1]
if __name__=='__main__':
    with ProcessPoolExecutor(2) as x: L=dict(x.map(job,range(900,937)))
    for k,v in L.items():
        s=(v+4)/1000; T=json.load(open(f'{W}before_shift/syn{k}.truth.json')); G=json.load(open(f'{W}before_shift/syn{k}.grid.json'))
        for a in T['notes']: a['time']=round(a['time']+s,4)
        for h in T['hits']: h[0]=round(h[0]+s,4)
        for g in G: g['time']+=s
        json.dump(T,open(f'{W}syn{k}.truth.json','w')); json.dump(G,open(f'{W}syn{k}.grid.json','w'))
    print({k:round(v+4) for k,v in L.items()})
