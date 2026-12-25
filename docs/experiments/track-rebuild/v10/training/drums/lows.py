"""python3 drm/lows.py a b : generated bass parts alone, many with a hard, kick-like attack. They are not drums and must not be heard as drums"""
import sys,numpy as np; A=sys.argv[1:]; sys.argv=['x']; sys.path[:0]=['/home/user/w/v9']; from concurrent.futures import ProcessPoolExecutor
import librosa,scipy.signal as ss; from listener import WINDOWS,BANDS,HOP
SR=22050; db=lambda x:10**(x/20)
def job(k):
    r=np.random.default_rng(70000+k); L=30.; out=np.zeros(int((L+2)*SR))
    for part in range(2):
        a,b=part*L/2,(part+1)*L/2; ib=60/float(np.exp(r.uniform(np.log(65),np.log(185)))); root=int(r.integers(26,46)); st=int(r.choice([1,2,4,4])); on=[i for i in range(4*st) if r.random()<r.uniform(.4,1)] or [0]; pat=r.choice([0,0,0,12,7,5,3,-2,10],4*st); H=int(r.integers(1,24)); tilt=r.uniform(.6,3); odd=r.random()<.3; dec=float(np.exp(r.uniform(np.log(.08),np.log(3)))); gate=r.uniform(.3,1); att=r.choice([.0005,.002,.008]); click=r.choice([0,0,r.uniform(.05,.5)]); swoop=r.choice([0,0,0,r.uniform(2,14)]); damp=r.uniform(0,.5); sync=r.uniform(-20,0); X=np.zeros(len(out)); keep={}
        for bar in range(int((b-a)/(4*ib))+1):
            tr=int(r.choice([0,0,0,5,7,-2]))
            for i in on:
                t=a+(4*bar+i/st)*ib
                if t>=b: break
                p=root+tr+int(pat[i])
                if p not in keep:
                    d=max(.05,ib/st*gate*r.choice([1,1,2])); n=int((d+.08)*SR); u=np.arange(n)/SR; f=440*2**((p+swoop*np.exp(-u/.02)-69)/12); ph=2*np.pi*np.cumsum(f)/SR; x=sum(h**-tilt*np.sin(ph*h)*np.exp(-u/dec*(1+damp*(h-1))) for h in range(1,H+1,2 if odd else 1) if h*f[-1]<9000)
                    x=x*np.minimum(1,u/att)*np.minimum(1,np.maximum(0,(d+.08-u)/.08)); x=x/(abs(x).max()+1e-9); m=int(.012*SR); x[:m]+=click*r.normal(0,1,m)*np.exp(-np.arange(m)/SR/.003); keep[p]=x
                x=keep[p]*db(r.uniform(-4,0)); j=int(t*SR); n=min(len(x),len(X)-j); X[j:j+n]+=x[:n]
        if r.random()<.3: g=r.uniform(1,8); X=np.tanh(X*g)/g
        out+=X
    X=np.stack([10*np.log10(B@(abs(librosa.stft(out[:int(L*SR)].astype(np.float32),n_fft=n,hop_length=HOP))**2/(n*n/4*.375))+1e-12) for n,B in zip(WINDOWS,BANDS)]); X-=np.percentile(X[1].max(0),99); np.save(f'/home/user/w/drm/low/{k}.npy',np.clip((X+100)/.45,0,255).astype(np.uint8))
if __name__=='__main__':
    with ProcessPoolExecutor(4) as x: list(x.map(job,range(int(A[0]),int(A[1])),chunksize=4))
