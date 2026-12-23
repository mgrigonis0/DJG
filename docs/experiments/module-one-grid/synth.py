"""Synthetic dance tracks with an exactly known grid, for ms calibration and awkward openings."""
import numpy as np
SR=22050
def env(n,a,d): t=np.arange(n)/SR; return np.minimum(1,t/a)*np.exp(-t/d)
def kick(r,f0=48,punch=150):
    n=int(.28*SR); t=np.arange(n)/SR; f=f0+punch*np.exp(-t/.018); return np.sin(2*np.pi*np.cumsum(f)/SR)*env(n,.0007,.11)+.15*r.standard_normal(n)*env(n,.0003,.003)
def hat(r,d=.03): 
    n=int(.12*SR); x=r.standard_normal(n); x=np.diff(x,prepend=0); return .3*x*env(n,.0005,d)
def clap(r): n=int(.2*SR); x=r.standard_normal(n); return .35*x*env(n,.001,.06)
def saw(f,n,r,cut=6):
    t=np.arange(n)/SR; return sum(np.sin(2*np.pi*f*h*t+r.uniform(0,6))/h for h in range(1,cut) if f*h<10000)
def make(seed,opening='kick',bpm=None,bars=None,lead=None,hard=False):
    """opening: kick, hats, pad (beatless 8 bars), pickup1/2/3 (n beats of pickup before the 1), fade, silence, vinyl(noise)"""
    r=np.random.default_rng(seed); bpm=bpm or float(r.choice([r.integers(110,150),r.integers(165,178),r.integers(80,110),round(r.uniform(115,140),2)]))
    ib=60/bpm; bars=bars or int(r.integers(48,96))//8*8; pick={'pickup1':1,'pickup2':2,'pickup3':3}.get(opening,0)
    lead=(r.uniform(0,.06) if opening!='silence' else r.uniform(.5,4)) if lead is None else lead
    T0=lead+pick*ib; N=int((T0+bars*4*ib+2)*SR); y=np.zeros(N,np.float32)
    def put(x,t,g=1.):
        i=int(round(t*SR)); 
        if i<N: m=min(len(x),N-i); y[i:i+m]+=g*x[:m]
    K=kick(r,r.uniform(42,60),r.uniform(80,250)); root=r.integers(33,45); mtof=lambda m:440*2**((m-69)/12); prog=r.choice([0,3,5,7,8,10],4); four=bpm<160 and r.random()<.8
    pat=[0,1,2,3] if four else [0,2.5] if r.random()<.5 else [0,1.5,2.5]
    bp=[(s/4,r.choice([0,0,0,12,7])) for s in range(16) if r.random()<.4 and s%4]; sw=r.choice([0,0,.04,.1])
    H=np.random.default_rng(seed+10**6); push=H.choice([0,0,.5,.25]) if hard else 0; two=hard and H.random()<.4; fill=hard and H.random()<.6; hole=hard and H.random()<.5; acc=H.choice([0,2]) if hard else 0; stab=hard and H.random()<.5
    sec=[]                                              # 8-bar sections: which layers play
    for s in range(bars//8):
        L=dict(k=r.random()<.8,h=r.random()<.75,c=r.random()<.65,b=r.random()<.7,p=r.random()<.55); 
        if s==0: L=dict(k=opening not in('pad','hats','fade'),h=opening!='pad',c=False,b=False,p=opening in('pad','fade'))
        if s==1 and opening=='pad': L['k']=True
        sec.append(L)
    for b in range(bars):
        L=sec[b//8]; t=T0+b*4*ib; ch=root+prog[(b//2)%4]
        if L['k']: [put(K,t+q*ib) for q in pat]
        if L['c']: [put(clap(r),t+q*ib) for q in((1,3) if four else (1,3))]
        if L['h']: [put(hat(r),t+(q+.5+sw*.5)*ib,.8) for q in range(4)]; [put(hat(r,.012),t+(q*.5+.25+sw*.5)*ib,.35) for q in range(8)]
        if L['b']: [put(saw(mtof(ch+n),int(.2*ib*SR),r)*env(int(.2*ib*SR),.003,.12),t+q*ib,.3) for q,n in bp]
        if L['p']:
            n=int(4*ib*SR); x=sum(saw(mtof(ch+24+q),n,r,4) for q in(0,3,7))*np.minimum(1,np.arange(n)/SR/.02)*np.minimum(1,(n-np.arange(n))/SR/.03); put(x,max(0,t-push*ib),.07)
            if two: put(sum(saw(mtof(ch+29+q),n//2,r,4) for q in(0,4,7))*env(n//2,.02,1.),t+(2-push)*ib,.07)
    if hard:                                              # confusing on purpose, never moving the bar line
        for b in range(bars):
            t=T0+b*4*ib; last=b%8==7
            if fill and last: [put(clap(r),t+(2+q*.25)*ib,.5+.06*q) for q in range(8)]
            if stab and sec[b//8]['p']:                   # a loud stab on beat 3 (or 1), every bar
                n=int(.4*ib*SR); put(sum(saw(mtof(root+prog[(b//2)%4]+24+q),n,r,5) for q in(0,3,7))*env(n,.002,.1),t+acc*ib,.2)
            if hole and last: i,j=int((t+2*ib)*SR),int((t+4*ib)*SR); y[i:j]*=.05      # break in the last half bar
    for q in range(pick): put(clap(r) if r.random()<.5 else K,T0-(pick-q)*ib,.8); put(hat(r),T0-(pick-q-.5)*ib)
    if opening=='fade': y[:int((T0+16*ib)*SR)]*=np.linspace(0,1,int((T0+16*ib)*SR))
    if opening=='vinyl': y+=.004*r.standard_normal(N)
    y=np.tanh(y*.9)*.8; return y.astype(np.float32),dict(bpm=bpm,first=T0,pick=pick,four=four,opening=opening)
