"""Practice singing. `made(rng)` builds a voice from nothing: a buzzing source through moving formants, with consonants. `sung(speech, rng)` takes spoken words and
sings them: held vowels on a melody, with slides, vibrato and breath. `treat` is what a producer does to a voice. All mono, 44100 Hz; each also returns where it sounds"""
import numpy as np, scipy.signal as ss
SR=44100; STEP=.005; HIGH=False
VOWEL=np.array([[800,1150,2900,3900],[400,1600,2700,3300],[350,1700,2700,3700],[450,800,2830,3500],[325,700,2530,3500],[660,1720,2410,3400],[270,2290,3010,3700],[530,1840,2480,3500],[570,840,2410,3400],[300,870,2240,3300],[490,1350,1690,3300],[640,1190,2390,3300]],float)
def melody(r,secs,low=None):
    """pitch in semitones every 5 ms: held notes, slides between, vibrato, small unsteadiness; and note starts"""
    n=int(secs/STEP); base=r.uniform(45,72) if low is None else low; scale=np.array([[0,2,4,5,7,9,11],[0,2,3,5,7,8,10],[0,3,5,7,10,12,15]][r.integers(3)]); p=np.zeros(n); i=0; cur=int(r.integers(0,5)); cuts=[]
    while i<n:
        d=int(r.choice([.12,.2,.3,.5,.9,1.6],p=[.15,.25,.25,.2,.1,.05])*r.uniform(.8,1.25)/STEP); cur=int(np.clip(cur+r.integers(-2,3),0,len(scale)-1)); p[i:i+d]=base+scale[cur]; cuts.append(i); i+=d
    w=int(r.uniform(4,28)); k=np.hanning(w+2)[1:-1]; q=np.convolve(np.pad(p,(w,w),'edge'),k/k.sum(),'same')[w:-w]; t=np.arange(n)*STEP
    vib=r.uniform(0,.7)*(r.random()<.6)*np.sin(2*np.pi*r.uniform(4.5,7)*t+r.uniform(0,6)); on=np.zeros(n)
    for a,b in zip(cuts,cuts[1:]+[n]): on[a:b]=np.clip((np.arange(b-a)*STEP-.2)/.3,0,1)
    
    for a,b in zip(cuts,cuts[1:]+[n]):                                # scoops up or down into a note, and falls out of it
        if r.random()<.3: m=min(b-a,int(r.uniform(.04,.25)/STEP)); q[a:a+m]-=r.choice([1,1,1,-1])*r.uniform(.5,7)*(1-np.arange(m)/m)**r.uniform(1,3)
        if r.random()<.12: m=min(b-a,int(r.uniform(.05,.3)/STEP)); q[b-m:b]-=r.choice([1,1,-1])*r.uniform(1,8)*(np.arange(m)/m)**2
    d=np.cumsum(r.standard_normal(n))*.02; d-=ss.savgol_filter(d,min(n//2*2-1,201),1) if n>210 else d; return q+vib*on+d+r.normal(0,.15),cuts
def made(r,secs=6.):
    n=int(secs/STEP); p,cuts=melody(r,secs); tract=r.uniform(.85,1.25); N=int(secs*SR); t5=np.arange(n)*STEP; t=np.arange(N)/SR
    F=np.zeros((n,4)); v=np.ones(n); h=np.zeros(n); fr=np.zeros(n); bounds=cuts+[n]
    for a,b in zip(bounds,bounds[1:]):
        x,y=VOWEL[r.integers(len(VOWEL))],VOWEL[r.integers(len(VOWEL))]; m=np.linspace(0,1,b-a)[:,None]**r.uniform(1,4)*(r.random()<.4); F[a:b]=(x*(1-m)+y*m)*tract
        if r.random()<.6:                                            # a consonant before the vowel
            c=min(b-a,int(r.uniform(.03,.13)/STEP)); kind=r.random(); v[a:a+c]=0 if kind<.6 else .35; h[a:a+c]=0 if kind>.6 else r.uniform(.1,.8); fr[a:b]=r.uniform(1500,8000); 
            if kind<.25: h[a:a+c//2]=0
        if r.random()<.25: c=int(r.uniform(.03,.3)*(b-a)); v[b-c:b]*=0
    k=np.hanning(9); k/=k.sum(); sm=lambda x:np.convolve(np.pad(x,(4,4),'edge'),k,'valid'); F=np.stack([sm(c) for c in F.T],1); v=sm(v); h=sm(h)
    up=lambda x:np.interp(t,t5,x); f0=440*2**((up(p)-69)/12); ph=np.cumsum(f0)/SR; g=np.zeros(N); jit=1; H=int(min(60,9000/ f0.min())); tilt=r.uniform(1.,2.2); fm=[up(c) for c in F.T]; bw=np.array([80,100,140,200])*r.uniform(.8,1.8); gain=np.array([1,.6,.35,.2])**r.uniform(.6,1.3); th=np.array(r.uniform(0,.6,H))
    for j in range(1,H+1):                                           # harmonics, each at the level the formants give it at that moment
        f=j*f0; a=sum(G/(1+((f-c)/b)**2) for c,b,G in zip(fm,bw,gain))**.5; g+=np.where(f<16000,a*j**(-tilt/2),0)*np.sin(2*np.pi*(j*ph)+th[j-1])
    br=r.standard_normal(N); br=ss.sosfilt(ss.butter(2,(1000,9000),'band',fs=SR,output='sos'),br); fc=float(np.median(fr[fr>0])) if (fr>0).any() else 4000; hiss=ss.sosfilt(ss.butter(2,(fc*.7,min(fc*1.6,18000)),'band',fs=SR,output='sos'),r.standard_normal(N)); y=g/(g.std()+1e-9)*up(v)+br/(br.std()+1e-9)*r.uniform(.01,.12)*up(v)+hiss/(hiss.std()+1e-9)*up(h)*.5
    return y,np.maximum(up(v),up(h))>.2,p
def sung(x,r,sr,secs=6.):
    """x: spoken words at sr. The words keep their sounds, the pitch follows a melody and voiced parts are held longer"""
    import pyworld as pw
    x=np.asarray(x,float); clean=r.random()<.8
    if clean: x=quiet(x,sr)
    f,t=pw.dio(x,sr,frame_period=5.); f=pw.stonemask(x,f,t,sr); S=pw.cheaptrick(x,f,t,sr); A=pw.d4c(x,f,t,sr); A=np.where((f>0)[:,None],A*r.choice([0,.03,.1,.3]),A) if clean else A;      # no hiss between the harmonics of a sung note, as in a studio recording
    e=np.array([np.sqrt((x[int(a*sr):int(a*sr)+sr//200]**2).mean()+1e-12) for a in t]); loud=e>e.max()*.02; a,b=np.flatnonzero(loud)[[0,-1]] if loud.any() else (0,len(f)-1)
    idx=[]; i=float(a); slow=r.uniform(1.,4.); steady=nd_med(np.abs(np.gradient(np.log(S[:,2:60].mean(1)+1e-12))))
    while i<b and len(idx)<int(secs/STEP): idx.append(int(i)); i+=1/slow if f[int(i)]>0 and steady[int(i)]<.25 else 1.
    idx=np.array(idx); n=len(idx); p,_=melody(r,n*STEP+.01); p=p[:n]; v=f[idx]>0; med=69+12*np.log2(np.median(f[f>0])/440) if (f>0).any() else 57; p=p-np.median(p)+med+r.uniform(-3,9); to=r.uniform(57,75) if HIGH else None      # women, children and high men: the speech recordings are mostly low
    if HIGH: p=p-np.median(p)+to
    if r.random()<.15: p=69+12*np.log2(np.maximum(f[idx],60)/440)+(to-med if HIGH else r.uniform(-2,2))          # plain speech or rap
    F0=np.where(v,440*2**((p-69)/12),0.); sp=S[idx]; w=r.uniform(1.,1.25) if HIGH else r.uniform(.88,1.14); k=np.clip(np.arange(S.shape[1])/w,0,S.shape[1]-1).astype(int); y=pw.synthesize(F0,sp[:,k].copy(order='C'),np.clip(A[idx]*r.uniform(.6,1.2),0,1).copy(order='C'),sr,5.); y=ss.resample_poly(y,SR,sr) if sr!=SR else y
    on=np.interp(np.arange(len(y))/SR,np.arange(n)*STEP,(e[idx]>e.max()*.03).astype(float))>.5; return y/(y.std()+1e-9),on,np.where(v,p,np.nan)
def quiet(x,sr):
    """takes the noise of the room and the phone out of a speech recording"""
    f,t,Z=ss.stft(x,sr,nperseg=1024,noverlap=768); P=abs(Z)**2; n=np.percentile(P,15,1)[:,None]*3; return ss.istft(Z*np.sqrt(np.clip(1-n/(P+1e-20),0,1)),sr,nperseg=1024,noverlap=768)[1][:len(x)]
def nd_med(x):
    import scipy.ndimage as nd; return nd.median_filter(x,7)
def treat(y,on,r):
    """filter, squash, double, echo and room; `on` stays the voice itself, and the first tail"""
    y=y/(abs(y).max()+1e-9); y=ss.sosfilt(ss.butter(2,r.uniform(80,350),'high',fs=SR,output='sos'),y)
    if r.random()<.25: y=ss.sosfilt(ss.butter(2,r.uniform(1800,7000),fs=SR,output='sos'),y)
    if r.random()<.5: e=np.sqrt(ss.sosfilt(ss.butter(1,12,fs=SR,output='sos'),y**2).clip(1e-8)); y=y*e**-r.uniform(.2,.7)*(e>1e-3)
    if r.random()<.2: y=np.tanh(y/(y.std()+1e-9)*r.uniform(1,4))
    if r.random()<.4: d=int(r.uniform(.012,.03)*SR); y=y+np.r_[np.zeros(d),y[:-d]]*r.uniform(.4,1)
    dry=y.copy()
    if r.random()<.4:
        d=int(r.uniform(.12,.5)*SR); g=r.uniform(.15,.5)
        for k in range(1,4):
            if k*d<len(y): y[k*d:]+=dry[:-k*d]*g**k
    if r.random()<.75: T=r.uniform(.2,3.); m=int(T*SR); ir=r.standard_normal(m)*10**(-3*np.arange(m)/m); ir=ss.sosfilt(ss.butter(1,(200,r.uniform(3000,9000)),'band',fs=SR,output='sos'),ir); w=ss.fftconvolve(dry,ir)[:len(y)]; y=y+w/(w.std()+1e-9)*dry.std()*r.uniform(.05,.8)
    return y/(y.std()+1e-9),on
