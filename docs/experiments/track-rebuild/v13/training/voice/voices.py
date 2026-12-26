"""python3 voices.py voice|lead a b : 30 s of practice singing alone (from CC0 speech), or of an instrument that slides and trembles like a singer but is none"""
import sys,os,glob,subprocess,warnings,numpy as np; warnings.filterwarnings('ignore'); A=sys.argv[1:]; sys.argv=['x']; sys.path[:0]=['/home/user/w/v10','/home/user/w/voc']; from concurrent.futures import ProcessPoolExecutor
import librosa,scipy.signal as ss; from listener import WINDOWS,BANDS,HOP; from sing import *; import sing
R2=22050; V='/home/user/w/voc/'; FS=sorted(glob.glob(V+'sp/*.mp3')); VAL=[f for f in FS if '/ta_' in f or '/sw_' in f]; TRAIN=[f for f in FS if f not in VAL]
def picture(y): 
    X=np.stack([10*np.log10(B@(abs(librosa.stft(y.astype(np.float32),n_fft=n,hop_length=HOP))**2/(n*n/4*.375))+1e-12) for n,B in zip(WINDOWS,BANDS)]); return X-np.percentile(X[1].max(0),99)
def load(f): return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f,'-ac','1','-ar','24000','-f','f32le','-'],capture_output=True).stdout,np.float32)
def voice(k):
    sing.HIGH=1000<=k<5000; r=np.random.default_rng(90000+k); fs=VAL if k>=5000 else TRAIN; L=30; N=L*SR; out=np.zeros(N); lab=np.zeros(N,bool); t=int(r.uniform(0,3)*SR); f=fs[r.integers(len(fs))]; one=r.random()<.8
    while t<N-SR:
        if not one or r.random()<.25: f=fs[r.integers(len(fs))]
        try: y,on,_=sung(load(f),r,24000,r.uniform(1.5,8))
        except Exception: f=fs[r.integers(len(fs))]; continue
        if r.random()<.2: a=int(r.uniform(.08,.6)*SR); i=int(r.integers(0,max(1,len(y)-a))); m=int(r.integers(2,9)); g=int(a*r.uniform(1,2.5)); z=np.zeros(g*m+a); o=np.zeros(len(z),bool); [(z.__setitem__(slice(j*g,j*g+len(y[i:i+a])),y[i:i+a]),o.__setitem__(slice(j*g,j*g+len(on[i:i+a])),on[i:i+a])) for j in range(m)]; y,on=z,o      # a chopped voice
        if r.random()<.2:
            try: y2,o2,_=sung(load(f),r,24000,len(y)/SR); m=min(len(y),len(y2)); y=y[:m]+y2[:m]*r.uniform(.3,1); on=on[:m]|o2[:m]
            except Exception: pass
        m=min(len(y),N-t,len(on)); out[t:t+m]+=y[:m]/(abs(y).max()+1e-9)*10**(r.uniform(-8,0)/20); lab[t:t+m]|=on[:m]; t+=m+int(r.choice([.15,.6,2,5],p=[.4,.3,.2,.1])*r.uniform(.6,1.4)*SR)
    y,_=treat(out,lab,r); X=picture(ss.resample_poly(y,1,2)); T=X.shape[2]; i=(np.arange(T)*HOP*2).clip(0,N-1); np.savez(f'{V}x/{k}.npz',X=np.clip((X+100)/.45,0,255).astype(np.uint8),Y=lab[i])
def pitch(k):
    """the same track again, now writing down which pitch the one or two voices are on, one value per frame"""
    sing.HIGH=1000<=k<5000 or k>=5040; r=np.random.default_rng(90000+k); fs=VAL if k>=5000 else TRAIN; L=30; N=L*SR; out=np.zeros(N); lab=np.zeros(N,bool); PI=np.full((2,N),np.nan,np.float32); at=lambda p,n:p[np.minimum(np.round(np.arange(n)/SR/STEP).astype(int),len(p)-1)]; t=int(r.uniform(0,3)*SR); f=fs[r.integers(len(fs))]; one=r.random()<.8
    while t<N-SR:
        if not one or r.random()<.25: f=fs[r.integers(len(fs))]
        try: y,on,p=sung(load(f),r,24000,r.uniform(1.5,8)); p=at(p,len(y))
        except Exception: f=fs[r.integers(len(fs))]; continue
        if r.random()<.2: a=int(r.uniform(.08,.6)*SR); i=int(r.integers(0,max(1,len(y)-a))); m=int(r.integers(2,9)); g=int(a*r.uniform(1,2.5)); z=np.zeros(g*m+a); o=np.zeros(len(z),bool); [(z.__setitem__(slice(j*g,j*g+len(y[i:i+a])),y[i:i+a]),o.__setitem__(slice(j*g,j*g+len(on[i:i+a])),on[i:i+a])) for j in range(m)]; w=np.full(len(z),np.nan); [w.__setitem__(slice(j*g,j*g+len(p[i:i+a])),p[i:i+a]) for j in range(m)]; y,on,p=z,o,w
        p2=None
        if r.random()<.2:
            try: y2,o2,p2=sung(load(f),r,24000,len(y)/SR); m=min(len(y),len(y2)); y=y[:m]+y2[:m]*r.uniform(.3,1); on=on[:m]|o2[:m]; p2=at(p2,m)
            except Exception: pass
        m=min(len(y),N-t,len(on)); out[t:t+m]+=y[:m]/(abs(y).max()+1e-9)*10**(r.uniform(-8,0)/20); lab[t:t+m]|=on[:m]; PI[0,t:t+m]=p[:m]; 
        if p2 is not None: PI[1,t:t+min(m,len(p2))]=p2[:m]
        t+=m+int(r.choice([.15,.6,2,5],p=[.4,.3,.2,.1])*r.uniform(.6,1.4)*SR)
    z=np.load(f'{V}x/{k}.npz')['Y']; i=(np.arange(len(z))*HOP*2).clip(0,N-1); assert (lab[i]==z).all(),k; np.save(f'{V}pi/{k}.npy',np.where(lab[i],PI[:,i],np.nan))
def both(k):
    """30 s of practice singing, and which pitch the one or two voices are on, one value per frame"""
    sing.HIGH=1000<=k<5000 or k>=5040; r=np.random.default_rng(90000+k); fs=VAL if k>=5000 else TRAIN; L=30; N=L*SR; out=np.zeros(N); lab=np.zeros(N,bool); PI=np.full((2,N),np.nan,np.float32); at=lambda p,n:p[np.minimum(np.round(np.arange(n)/SR/STEP).astype(int),len(p)-1)]; t=int(r.uniform(0,3)*SR); f=fs[r.integers(len(fs))]; one=r.random()<.8
    while t<N-SR:
        if not one or r.random()<.25: f=fs[r.integers(len(fs))]
        try: y,on,p=sung(load(f),r,24000,r.uniform(1.5,8)); p=at(p,len(y))
        except Exception: f=fs[r.integers(len(fs))]; continue
        if r.random()<.2: a=int(r.uniform(.08,.6)*SR); i=int(r.integers(0,max(1,len(y)-a))); m=int(r.integers(2,9)); g=int(a*r.uniform(1,2.5)); z=np.zeros(g*m+a); o=np.zeros(len(z),bool); [(z.__setitem__(slice(j*g,j*g+len(y[i:i+a])),y[i:i+a]),o.__setitem__(slice(j*g,j*g+len(on[i:i+a])),on[i:i+a])) for j in range(m)]; w=np.full(len(z),np.nan); [w.__setitem__(slice(j*g,j*g+len(p[i:i+a])),p[i:i+a]) for j in range(m)]; y,on,p=z,o,w
        p2=None
        if r.random()<.2:
            try: y2,o2,p2=sung(load(f),r,24000,len(y)/SR); m=min(len(y),len(y2)); y=y[:m]+y2[:m]*r.uniform(.3,1); on=on[:m]|o2[:m]; p2=at(p2,m)
            except Exception: pass
        m=min(len(y),N-t,len(on)); out[t:t+m]+=y[:m]/(abs(y).max()+1e-9)*10**(r.uniform(-8,0)/20); lab[t:t+m]|=on[:m]; PI[0,t:t+m]=p[:m]; 
        if p2 is not None: PI[1,t:t+min(m,len(p2))]=p2[:m]
        t+=m+int(r.choice([.15,.6,2,5],p=[.4,.3,.2,.1])*r.uniform(.6,1.4)*SR)
    y,_=treat(out,lab,r); X=picture(ss.resample_poly(y,1,2)); i=(np.arange(X.shape[2])*HOP*2).clip(0,N-1); np.savez(f'{V}x/{k}.npz',X=np.clip((X+100)/.45,0,255).astype(np.uint8),Y=lab[i]); np.save(f'{V}pi/{k}.npy',np.where(lab[i],PI[:,i],np.nan)); open(f'{V}new/{k}','w').close()
def lead(k):
    r=np.random.default_rng(190000+k); L=30; N=L*SR; p,cuts=melody(r,L); t=np.arange(N)/SR; f=440*2**((np.interp(t,np.arange(len(p))*STEP,p)-69)/12); ph=2*np.pi*np.cumsum(f)/SR; H=int(r.integers(1,40)); odd=r.random()<.3; tl=r.uniform(.4,2.2); y=sum(h**-tl*np.sin(ph*h+r.uniform(0,6)) for h in range(1,H+1,2 if odd else 1) if h*f.max()<16000)
    e=np.zeros(N); dec=float(np.exp(r.uniform(np.log(.1),np.log(6)))); at=r.uniform(.003,.15); b=[int(c*STEP*SR) for c in cuts]+[N]
    for a,z in zip(b,b[1:]):
        if r.random()<.85: u=np.arange(z-a)/SR; e[a:z]=np.minimum(1,u/at)*np.exp(-u/dec)*np.minimum(1,(z-a-np.arange(z-a))/SR/.02)
    y=y*e
    for _ in range(int(r.integers(0,4))): c=np.exp(r.uniform(np.log(300),np.log(4000))); y=y+ss.sosfilt(ss.butter(2,(c*.8,c*1.25),'band',fs=SR,output='sos'),y)*r.uniform(1,6)       # a body, or a fixed filter
    if r.random()<.35:                                                # a filter that moves: wah, acid
        q=.5+.5*np.sin(2*np.pi*r.uniform(.1,6)*t); a,b=[ss.sosfilt(ss.butter(2,(c*.7,c*1.4),'band',fs=SR,output='sos'),y) for c in (r.uniform(300,900),r.uniform(1000,3000))]; y=a*q+b*(1-q)*r.uniform(1,3)
    y=y+r.standard_normal(N)*e*y.std()*r.choice([0,.02,.1]); y,_=treat(y+1e-9*r.standard_normal(N),None,r); X=picture(ss.resample_poly(y,1,2)); np.save(f'{V}lead/{k}.npy',np.clip((X+100)/.45,0,255).astype(np.uint8))
if __name__=='__main__':
    with ProcessPoolExecutor(4) as x: list(x.map(dict(voice=voice,lead=lead,pitch=pitch,both=both)[A[0]],[k for k in range(int(A[1]),int(A[2])) if not os.path.exists(f'{V}x/{k}.npz' if A[0]=='voice' else f'{V}pi/{k}.npy' if A[0]=='pitch' else f'{V}new/{k}' if A[0]=='both' else f'{V}lead/{k}.npy')],chunksize=2))
