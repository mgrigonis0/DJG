from gridlab import *
import sys; sys.path.insert(0,'/home/user/djg/pipeline'); import beatthis as B
def mel50(y):
    S=np.abs(librosa.stft(y,n_fft=1024,hop_length=441,window=B._WIN,center=True))/np.float32(32); return np.log1p(1000*(S.T@B._fb()))
def attack(env,t0,ibi,lo=.05):
    n=int((len(env)/FPS-t0)/ibi); l,m,_=epoch(env,t0,ibi,np.arange(1,n-1)); a=np.where(np.abs(l)<lo,m,0); i=int(np.argmax(a))
    d=0
    if 0<i<len(m)-1:
        den=m[i-1]-2*m[i]+m[i+1]; d=.5*(m[i-1]-m[i+1])/den if den<0 else 0
    return l[i]+d/FPS, m[i]/np.median(m)
def beatfeat(M,t0,ibi,dur):
    """mean log-mel (32 bands) per beat, for beats k0.. covering the file"""
    k0=int(np.ceil(-t0/ibi-.02)); n=int((dur-t0)/ibi)-k0
    cs=np.vstack([np.zeros(M.shape[1]),np.cumsum(M,0,dtype=np.float64)]); e=np.clip((t0+np.arange(k0,k0+n+1)*ibi)*50,0,len(M)-1)
    ei=e.astype(int); C=cs[ei]+(e-ei)[:,None]*M[np.minimum(ei,len(M)-1)]
    X=(C[1:]-C[:-1])/np.maximum(1,(e[1:]-e[:-1]))[:,None]; return k0,X.reshape(n,32,-1).mean(2)
def novelty(X,w=4):
    n=len(X); c=np.vstack([np.zeros(X.shape[1]),np.cumsum(X,0)]); v=np.zeros(n)
    for k in range(w,n-w+1): v[k-0 if k<n else n-1]=np.linalg.norm((c[k+w]-c[k])-(c[k]-c[k-w]))/w
    return v
def struct(v,P=4,top=16):
    """strongest change points (peaks within +-3 beats) and their vote per phase"""
    n=len(v); pk=[k for k in range(n) if v[k]>0 and v[k]==v[max(0,k-3):k+4].max()]; base=np.median(v[v>0]) if (v>0).any() else 0
    pk=sorted(pk,key=lambda k:-v[k])[:top]; s=np.zeros(P)
    for k in pk: s[k%P]+=max(0,v[k]-base)
    return s,pk
def netphase(d,t0,ibi,k0,n):
    f=np.round((t0+(k0+np.arange(n))*ibi)*50).astype(int); f=np.clip(f,2,len(d)-3)
    p=1/(1+np.exp(-np.max([d[f+j] for j in(-2,-1,0,1,2)],0))); return p
def soundstart(y,db=-50):
    r=np.sqrt(np.convolve(y**2,np.ones(110)/110,'same')); th=np.percentile(r,95)*10**(db/20); i=np.where(r>th)[0]; return i[0]/SR
