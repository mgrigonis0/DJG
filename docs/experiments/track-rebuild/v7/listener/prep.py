import sys,json,os,numpy as np,soundfile as sf,librosa; sys.path.insert(0,'/home/user/w/own'); from front import *; from concurrent.futures import ProcessPoolExecutor
W='/home/user/w/'; path=lambda n:f'{W}syn/{n}'
def job(n):
    o=f'{W}own/x/{n}.npz'
    if os.path.exists(o) or not os.path.exists(path(n)+'.truth.json'): return
    try: y=sf.read(path(n)+'.wav',dtype='float32')[0]; T=json.load(open(path(n)+'.truth.json'))
    except Exception: return
    X=front(librosa.resample(y.mean(1),orig_sr=44100,target_sr=SR)); k=X.shape[2]; ons=np.zeros((88,k),np.uint8); note=np.zeros((88,k),np.uint8)
    for q in T['notes']:
        p=q['pitch']-21
        if not 0<=p<88: continue
        a=q['time']*SR/HOP; i=int(round(a)); j=min(k,max(i+2,int(round((q['time']+q['held'])*SR/HOP))))
        if i>=k: continue
        i=max(i,0); note[p,i:j]=1
        for d,v in((0,255),(-1,110),(1,150),(2,40)):
            if 0<=i+d<k: ons[p,i+d]=max(ons[p,i+d],v)
    np.savez(o,X=X,ons=ons,note=note)
if __name__=='__main__':
    os.makedirs(W+'own/x',exist_ok=True); a,b=map(int,sys.argv[1:3])
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv)>3 else 4) as x: list(x.map(job,[f'syn{k:03d}' for k in range(a,b)],chunksize=4))
