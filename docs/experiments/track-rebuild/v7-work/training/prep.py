"""per song: the program up to the notes (drums taken out), what the listener hears in it, and every candidate measured and labelled. prep.py names..."""
import sys,os,subprocess,json,numpy as np,librosa; W='/home/user/w/'; sys.path.insert(0,W+'v7'); sys.path.insert(1,W+'v5'); N=sys.argv[1:]; sys.argv=['x']
from concurrent.futures import ProcessPoolExecutor; from listener import listen; from tuning import tuning,in_tune; from weigh import weigh; from truths import truth; SR=44100; C=W+'v7/c/'
def label(n,t,p):
    """2 the note starts here, 1 its name does, 0 neither; and which true note it is"""
    T=truth(n); y=np.zeros(len(t),int); w=np.full(len(t),-1); tt=np.array([q['t'] for q in T]); tp=np.array([q['p'] for q in T])
    for k in range(len(t)):
        if ((tp-p[k])%12==0)[abs(tt-t[k])<.06].any(): y[k]=1
    for j in range(len(T)):
        c=np.flatnonzero((p==tp[j])&(abs(t-tt[j])<.06))
        if len(c): k=c[abs(t[c]-tt[j]).argmin()]; y[k]=2; w[k]=j
    return y,w
def nets(Z):
    yc=Z['yc'].astype(np.float32); M=np.mean([abs(librosa.stft(v,n_fft=8192,hop_length=2048,window=np.hanning(8192)))**2 for v in yc],0).mean(1); tune=tuning(M,SR/8192); net=in_tune(listen,tune); O={}; mono=np.allclose(yc[0],yc[1],atol=1e-4)
    for k in('yc','yn','ya'):
        y=Z[k].astype(np.float32); r=[librosa.resample(c,orig_sr=SR,target_sr=22050) for c in(y[:1] if mono else y)]; o=[net(c) for c in(r if mono else [r[0],r[1],(r[0]+r[1])/2])]
        for i,m in enumerate(('note','ons')): O[f'{k}_{m}']=np.max([v[i] for v in o],0).astype(np.float16)
    return O,tune
def one(n):
    if os.path.exists(f'{C}feat_{n}.npz'): return n,'there'
    try:
        if not os.path.exists(f'{C}{n}.npz'):
            t=f'/tmp/keep/{n}.npz'; os.makedirs('/tmp/keep',exist_ok=True); subprocess.run([sys.executable,W+'v7/analyse.py',f'{W}syn/{n}.wav',f'{W}syn/{n}.grid.json','/dev/null'],env=dict(os.environ,CACHE=t),stderr=subprocess.DEVNULL,stdout=subprocess.DEVNULL); Z=dict(np.load(t)); O,tune=nets(Z); np.savez(f'{C}{n}.npz',yn=Z['yn'],hits=Z['hits'],ib=Z['ib'],tune=tune,**O); os.remove(t)
        Z=np.load(f'{C}{n}.npz'); t,p,X,names=weigh(Z,Z['yn'],Z['hits'],float(Z['ib']),tune=float(Z['tune'])); y,w=label(n,t,p); np.savez(f'{C}feat_{n}.npz',t=t,p=p,X=X,y=y,w=w,names=names); return n,len(t),(y==2).sum(),(y==1).sum(),len(truth(n)),round(float(Z['tune']),2)
    except Exception as e: return n,'failed',repr(e)[:200]
if __name__=='__main__':
    os.makedirs(C,exist_ok=True)
    with ProcessPoolExecutor(4) as x:
        for r in x.map(one,N): print(*r,flush=True)
