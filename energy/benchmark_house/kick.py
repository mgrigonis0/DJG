import numpy as np,librosa
SR=22050;HOP=512
def kick_presence(y,bpm):
    """Independent kick detector: periodicity of the 40-100 Hz power envelope at the beat period."""
    b=librosa.effects.preemphasis  # unused
    S=np.abs(librosa.stft(y,n_fft=2048,hop_length=HOP))**2
    f=librosa.fft_frequencies(sr=SR,n_fft=2048)
    p=S[(f>=40)&(f<100)].sum(0)
    on=np.maximum(0,np.diff(p,prepend=p[0]))
    lag=int(round(60/bpm*SR/HOP)); per=int(round(0.5*SR/HOP)); win=int(4*SR/HOP)
    n=len(on)//per; out=np.zeros(n)
    ref=np.percentile(on,99)+1e-12
    for i in range(n):
        seg=on[max(0,i*per-win//2):i*per+win//2]
        if len(seg)<3*lag: continue
        s=seg-seg.mean(); ac=np.correlate(s,s,'full')[len(s)-1:]
        if ac[0]<=0: continue
        per_strength=max(ac[lag-2:lag+3].max(),0)/ac[0]
        level=np.clip(np.percentile(seg,95)/ref*3,0,1)
        out[i]=per_strength*level
    return out
