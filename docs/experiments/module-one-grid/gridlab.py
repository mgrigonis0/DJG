import numpy as np, librosa, scipy.signal as ss, scipy.fft as sf
SR=22050; H=32; FPS=SR/H
def flux(y,H=H,N=256,lag=3):
    """onset strength at 689 fps in 3 bands (low<200, mid, high) from log magnitudes"""
    w=np.hanning(N+1)[:-1].astype(np.float32); n=len(y)//H+1
    yp=np.pad(y.astype(np.float32),(N//2,N))
    fb=librosa.filters.mel(sr=SR,n_fft=N,n_mels=20,fmin=20,fmax=11000,norm=None).astype(np.float32)
    fb=fb[fb.sum(1)>0]; cf=np.array([(f*np.arange(N//2+1)).sum()/f.sum()*SR/N for f in fb])
    out=np.zeros((3,n),np.float32); C=8192; prev=None
    for a in range(0,n,C):
        b=min(n,a+C); a0=max(0,a-lag)
        idx=(np.arange(a0,b)*H)[:,None]+np.arange(N)
        X=np.abs(sf.rfft(yp[idx]*w,axis=1)); M=np.log1p(100*(X@fb.T))
        D=np.maximum(0,M[lag:]-M[:-lag]) if a0<a else np.vstack([np.zeros((lag,M.shape[1]),np.float32),np.maximum(0,M[lag:]-M[:-lag])])
        for j,sel in enumerate((cf<220,(cf>=220)&(cf<2500),cf>=2500)): out[j,a:b]=D[:,sel].mean(1)
    return out     # frame i = time i*H/SR
def rayleigh(t,w,cand):
    Z=np.empty(len(cand),complex)
    for i in range(0,len(cand),256): Z[i:i+256]=(w[None]*np.exp(-2j*np.pi*t[None]/cand[i:i+256,None])).sum(1)
    return Z/w.sum()
def peaks_net(b,thr=0.):
    i=np.where((b[1:-1]>thr)&(b[1:-1]>=b[:-2])&(b[1:-1]>b[2:]))[0]+1
    a,c,d=b[i-1],b[i],b[i+1]; den=a-2*c+d
    return (i+np.where(den<0,.5*(a-d)/np.where(den<0,den,-1),0))/50., 1/(1+np.exp(-c))
def spec(env):
    """long FFT of the whole-track onset envelope decimated by 4"""
    e=env[:len(env)//4*4].reshape(-1,4).mean(1); e=e-e.mean(); n=sf.next_fast_len(len(e)*4)
    return np.abs(sf.rfft(e,n)), FPS/4/n
def epoch(env,t0,ibi,k,nb=1,frac=.5,L=None):
    """mean envelope around the beats k (array of beat numbers): returns lags (s) and mean"""
    L=int(round(ibi*frac*FPS)); lag=np.arange(-L,L+1); c=(t0+k*ibi)*FPS
    i=np.round(c).astype(int); ok=(i-L>=0)&(i+L<len(env)); 
    if not ok.any(): return lag/FPS,np.zeros(len(lag)),0
    r=(i-c)[ok].mean()
    return (lag+r)/FPS, env[i[ok][:,None]+lag].mean(0), ok.sum()
def drift(env,t0,ibi,chunk=16,maxlag=.045,it=4,dur=None):
    """offset of every chunk of beats against the grid by cross-correlation with the track's mean beat profile;
    refits (t0, ibi) by weighted robust regression"""
    n=int((len(env)/FPS-t0)/ibi); M=int(maxlag*FPS)
    for _ in range(it):
        ks=np.arange(0,n); L=int(ibi*.5*FPS); lag=np.arange(-L-M,L+M+1)
        c=(t0+ks*ibi)*FPS; i=np.round(c).astype(int); ok=(i-L-M>=0)&(i+L+M<len(env)); ks=ks[ok]; i=i[ok]; r=(i-c[ok])
        if len(ks)<chunk: return t0,ibi,None
        E=env[i[:,None]+lag]; P=E.mean(0); T=P[M:-M]-P[M:-M].mean()
        nc=len(ks)//chunk; X=[];O=[];W=[]
        for j in range(nc):
            e=E[j*chunk:(j+1)*chunk].mean(0); cc=np.correlate(e-e.mean(),T,'valid'); m=int(np.argmax(cc))
            q=cc[m]/(np.linalg.norm(T)*np.linalg.norm(e-e.mean())+1e-9)
            d=0.
            if 0<m<len(cc)-1:
                den=cc[m-1]-2*cc[m]+cc[m+1]; d=.5*(cc[m-1]-cc[m+1])/den if den<0 else 0
            X.append(ks[j*chunk:(j+1)*chunk].mean()); O.append((m-M+d+r[j*chunk:(j+1)*chunk].mean())/FPS); W.append(max(q,0)**2 if 0<m<len(cc)-1 else 0)
        X,O,W=map(np.array,(X,O,W)); w=W.copy()
        for _ in range(8):
            A=np.vstack([np.ones_like(X),X]).T; sw=np.sqrt(w+1e-9)[:,None]
            co=np.linalg.lstsq(A*sw,O*sw[:,0],rcond=None)[0]; res=O-A@co; s=1.5*np.median(np.abs(res))+.0005; w=W/(1+(res/s)**2)
        t0+=co[0]; ibi+=co[1]
        if abs(co[0])<1e-5 and abs(co[1])<1e-8: break
    return t0,ibi,dict(x=X,o=res,w=W,s=float(np.median(np.abs(res))))
def load(k):
    y=np.load(f'/home/user/data/feat/{k}.y.npy').astype(np.float32)/32767; z=np.load(f'/home/user/data/feat/{k}.npz'); return y,z
def fit(y,b,ret=False):
    """b: network beat logits"""
    F=flux(y); env=F.sum(0)
    t,w=peaks_net(b); p0=np.median(np.diff(t))
    c=60/np.arange(55,215,.02)
    c=np.exp(np.arange(np.log(60/215),np.log(60/55),.05*.3/ (len(y)/SR)))   # step fine enough for the whole length
    Z=np.abs(rayleigh(t,w,c)); 
    top=np.argsort(-Z)[:1][0]; ibi=c[top]; z=Z[top]
    Zc=(w*np.exp(-2j*np.pi*t/ibi)).sum(); t0=(-np.angle(Zc)/(2*np.pi)*ibi)%ibi
    t1,i1,D=drift(env,t0,ibi)
    return dict(z=z,ibi0=ibi,t00=t0,t0=t1,ibi=i1,D=D,env=env,F=F,p0=p0,t=t,w=w)
