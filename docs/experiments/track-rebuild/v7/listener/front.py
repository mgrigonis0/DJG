"""What the listener looks at: loudness in thirds of a semitone, seen through three window lengths (long: sharp in pitch, short: sharp in time)"""
import numpy as np, librosa
SR=22050; HOP=256; WIN=(8192,2048,768); F0=27.5*2**(-13/36); NB=348      # 3 bins per key, from an octave under A0 is not needed: half harmonics are looked up inside
def bank(n):
    f=F0*2**(np.arange(-1,NB+1)/36); k=np.arange(n//2+1)*SR/n; B=np.zeros((NB,n//2+1),np.float32); w=SR/n
    for i in range(NB):
        a,c,b=f[i],f[i+1],f[i+2]; a,b=min(a,c-w),max(b,c+w); B[i]=np.clip(np.minimum((k-a)/(c-a),(b-k)/(b-c)),0,1)
    return B
BANK=[bank(n) for n in WIN]
def front(y):
    """mono at 22050 Hz -> 3 x NB x T, uint8, 0.4 dB steps, 0 = 90 dB under the loudest"""
    o=[]
    for n,B in zip(WIN,BANK):
        S=abs(librosa.stft(y,n_fft=n,hop_length=HOP,window='hann'))**2/(n*n/4*.375); o.append(10*np.log10(B@S+1e-12))
    X=np.stack(o); return np.clip((X-np.percentile(X[1].max(0),99)+80)/.4,0,255).astype(np.uint8)
