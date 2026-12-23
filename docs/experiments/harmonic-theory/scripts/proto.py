import sys,math,numpy as np
sys.path.insert(0,'/home/user/djg/app/backend');sys.path.insert(0,'/tmp/theory')
from djg_backend.harmony import scorer as H
from consonance import harmonicity
KS,K0=H.kernels()
NN=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
def fold(v): return v[...,:12]+v[...,12:24]+v[...,24:]
def rel_c(a,b):
    m=a@KS@b/12;r0=a@K0@b;return max(-1,min(1,3*(m-r0)/(m or 1)))
def cur_s(a,b):
    """score2.js Normal for two note vectors (energy assumed full, keyfit from folded chroma)"""
    a=H._th(a);b=H._th(b);c=rel_c(a,b)
    te=min(1,min(a.sum(),b.sum())/.12)
    ca=fold(a);cb=fold(b);ca=ca/ca.sum();cb=cb/cb.sum()
    out=lambda c:H._scale_out(c[None])[0]
    extra=max(0,out(.5*(ca+cb))-.5*(out(ca)+out(cb)))
    fA=H._keyfit(ca);fB=H._keyfit(cb);m=lambda c,f:(c*(1-f)).sum()
    mis=max(0,((m(cb,fA)-m(cb,fB))+.5*(m(ca,fB)-m(ca,fA)))/1.5)
    kf=max(0,1-.5*mis)*max(0,1-3*extra)
    return te*(50+45*c)*kf+(1-te)*90
# full kernel at k=0 including bass-bass (score2 sets bb=0); real octave placement for a 'physical' variant
def kern(OCT=(36,60,72),NH=11,bb=1):
    K=np.zeros((36,36))
    for X in range(36):
        mx=OCT[X//12]+X%12;fx=440*2**((mx-69)/12)
        for Y in range(36):
            q=Y//12;my=OCT[q]+Y%12;p0=X//12
            if q!=p0: places=[my]
            else: places=[my] if my==mx else [my,my-12 if my>mx else my+12]
            d=0
            for m in places:
                fy=440*2**((m-69)/12)
                for i in range(1,NH+1):
                    for j in range(1,NH+1): d+=H._g(i*fx,j*fy)/(i*j)
            K[X,Y]=d/len(places)*(bb if (X<12 and Y<12) else 1)
    return K
