"""Candidate consonance measures for a set of sounding notes; benchmarked on Bowling et al. 2018 listener ratings."""
import numpy as np, math
# ---- Hutchinson-Knopoff roughness on real frequencies (incon hutch78 style)
def g(f1,f2):
    fm=(f1+f2)/2; cb=1.72*fm**.65; y=abs(f1-f2)/cb
    if y>1.2: return 0.
    z=y/.25; return (z*math.exp(1-z))**2
def hk(freqs, nh=11, amps=None):
    P=[];A=[]
    for k,f in enumerate(freqs):
        a0=1 if amps is None else amps[k]
        for n in range(1,nh+1): P.append(n*f);A.append(a0/n)
    P=np.array(P);A=np.array(A);d=0.
    for i in range(len(P)):
        for j in range(i+1,len(P)): d+=A[i]*A[j]*g(P[i],P[j])
    return d/(A**2).sum()
# ---- Huron 1994 interval-class
HUR=np.array([0,-1.428,-.582,.594,.386,1.240,-.453])
def huron(pcs):
    pcs=sorted(set(int(round(p))%12 for p in pcs));s=0
    for i in range(len(pcs)):
        for j in range(i+1,len(pcs)):
            d=(pcs[j]-pcs[i])%12;s+=HUR[min(d,12-d)]
    return s
# ---- Harrison-Pearce 2018 pitch-class harmonicity
NB=1200;x=np.arange(NB)
def _templ(rho=.75,nh=12,sig=6.83):
    T=np.zeros(NB)
    for n in range(1,nh+1):
        c=1200*math.log2(n)%1200;d=np.minimum(abs(x-c),NB-abs(x-c));T+=n**-rho*np.exp(-.5*(d/sig)**2)
    return T
T=_templ();FT=np.fft.rfft(T)
def spectrum(w):            # w: 12 weights (or list of pcs in cents)
    S=np.zeros(NB)
    for pc in range(12):
        if w[pc]>0: S+=w[pc]*np.roll(T,int(round(100*pc)))
    return S
def harmonicity(w):
    S=spectrum(w);V=np.fft.irfft(np.fft.rfft(S)*np.conj(FT),NB);V=np.maximum(V,0);p=V/V.sum()
    p=p[p>0];return float((p*np.log2(p*NB)).sum())
def pcw(pcs):
    w=np.zeros(12)
    for p in pcs: w[int(round(p))%12]=1
    return w
