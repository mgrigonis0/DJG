"""python3 drm/kits.py a b : drum-only tracks from generated kits, as the listener's picture plus hit times. They are laid over generated music while training"""
import sys,os,numpy as np; A=sys.argv[1:]; sys.argv=['x']; sys.path[:0]=['/home/user/w/v5','/home/user/w/v9']; from concurrent.futures import ProcessPoolExecutor
import librosa,scipy.signal as ss; from cc0_songs import kit,beat,noise,SR; from listener import WINDOWS,BANDS,HOP
db=lambda x:10**(x/20); CLS=('kick','snare','hat','open','tom','perc')
def job(k):
    r=np.random.default_rng(90000+k); L=30.; ib=60/float(np.exp(r.uniform(np.log(65),np.log(185)))); out=np.zeros(int((L+1.5)*SR)); H=[]; t0=r.uniform(0,.5); K=None
    for part in range(2):                      # two kits per track
        a,b=t0+part*(L/2),(part+1)*L/2; K=kit(r); X=np.zeros(len(out)); loose=r.choice([0,0,.08]); send={}
        for t,nm,w,g in beat(r,b-a,ib,0.):
            t+=a; x=K[nm][w%len(K[nm])]*db(max(-32,g)); i=int(t*SR)
            if loose: v=1+r.normal(0,loose)*.3; x=np.interp(np.arange(0,len(x),v),np.arange(len(x)),x)
            n=min(len(x),len(out)-i); X[i:i+n]+=x[:n]; H.append((t,CLS.index(nm)))
        z=r.random()
        if z<.25: g=r.uniform(1,6)/(abs(X).max()+1e-9); X=np.tanh(X*g)/g
        elif z<.4: q=int(r.integers(2,6)); X=np.repeat(X[::q],q)[:len(X)]; X=np.round(X*2**r.uniform(4,8))/2**r.uniform(4,8) if r.random()<.3 else X
        elif z<.5: X=ss.sosfilt(ss.butter(2,r.uniform(4000,9000),fs=SR,output='sos'),X)
        if r.random()<.45: n=int(1.2*SR); ir=noise(r,n,200,8000)*np.exp(-np.arange(n)/SR/r.uniform(.05,.5)); X=X+ss.fftconvolve(X,ir/np.sqrt((ir**2).sum()))[:len(X)]*db(r.uniform(-22,-8))
        out+=X[:len(out)]
    y=librosa.resample(out[:int(L*SR)].astype(np.float32),orig_sr=SR,target_sr=22050); X=np.stack([10*np.log10(B@(abs(librosa.stft(y,n_fft=n,hop_length=HOP))**2/(n*n/4*.375))+1e-12) for n,B in zip(WINDOWS,BANDS)]); X-=np.percentile(X[1].max(0),99)
    np.save(f'/home/user/w/drm/x/{k}.npy',np.clip((X+100)/.45,0,255).astype(np.uint8)); np.save(f'/home/user/w/drm/x/{k}h.npy',np.array([h for h in H if h[0]<L-.1],np.float32))
if __name__=='__main__':
    with ProcessPoolExecutor(4) as x: list(x.map(job,range(int(A[0]),int(A[1])),chunksize=4))
