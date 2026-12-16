import sys, json, numpy as np, librosa
from scipy.ndimage import median_filter
names = sys.argv[1:]
SR=22050; HOP=512
NOTES=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
out={}
for path in names:
    y,_=librosa.load(path,sr=SR,mono=True)
    dur=len(y)/SR
    yh,yp=librosa.effects.hpss(y)
    oenv=librosa.onset.onset_strength(y=y,sr=SR,hop_length=HOP)
    tempo,beats=librosa.beat.beat_track(onset_envelope=oenv,sr=SR,hop_length=HOP,start_bpm=120,tightness=200)
    bt=librosa.frames_to_time(beats,sr=SR,hop_length=HOP)
    tempo=float(np.atleast_1d(tempo)[0])
    # robust bpm from median IBI
    p0=np.median(np.diff(bt))
    idx=np.concatenate([[0],np.cumsum(np.maximum(1,np.round(np.diff(bt)/p0)))])
    for _ in range(3):
        A=np.vstack([np.ones_like(idx),idx]).T
        coef,*_=np.linalg.lstsq(A,bt,rcond=None)
        res=bt-A@coef
        keep=np.abs(res)<0.06
        coef,*_=np.linalg.lstsq(A[keep],bt[keep],rcond=None)
    ibi=coef[1]; bpm=60/ibi
    print('resid ms p50/p90',np.percentile(np.abs(bt-A@coef),[50,90])*1000, 'keep',keep.mean(),file=sys.stderr)
    # low-band onset for downbeat phase
    S=np.abs(librosa.stft(yp,hop_length=HOP))
    low=librosa.onset.onset_strength(S=librosa.amplitude_to_db(S[:40]),sr=SR,hop_length=HOP)
    gridb=coef[0]+idx*ibi
    vals=[np.mean(low[beats[k::4]]) for k in range(4)]
    k=int(np.argmax(vals))
    bt=np.where(np.abs(bt-gridb)<0.06,bt,gridb)
    # extend grid backwards to track start with the median IBI
    first=bt[k]
    while first-4*ibi> -1e-3: first-=4*ibi
    bars=[]
    t=first
    while t<dur: bars.append(t); t+=4*ibi
    # snap bars to nearest detected beat when close
    bars=np.array(bars)
    for i,b in enumerate(bars):
        j=np.argmin(np.abs(bt-b))
        if abs(bt[j]-b)<0.08: bars[i]=bt[j]
    # chroma with bass, from harmonic part
    C=librosa.feature.chroma_cqt(y=yh,sr=SR,hop_length=HOP,fmin=librosa.note_to_hz('C1'),n_octaves=7,bins_per_octave=36)
    rms=librosa.feature.rms(y=y,hop_length=HOP)[0]
    ft=librosa.frames_to_time(np.arange(C.shape[1]),sr=SR,hop_length=HOP)
    # per bar features
    MF=librosa.feature.mfcc(y=y,sr=SR,hop_length=HOP,n_mfcc=13)
    Sm=np.abs(librosa.stft(y,hop_length=HOP))**2;fr=librosa.fft_frequencies(sr=SR)
    bands=np.vstack([np.log(Sm[(fr>=lo)&(fr<hi)].sum(0)+1e-6) for lo,hi in [(20,150),(150,600),(600,3000),(3000,11025)]])
    TF=np.vstack([MF,bands])
    barC=[];barE=[];barF=[]
    edges=list(bars)+[dur]
    for i in range(len(bars)):
        m=(ft>=edges[i])&(ft<edges[i+1])
        if m.sum()==0: barC.append(np.zeros(12)); barE.append(0); barF.append(np.zeros(TF.shape[0])); continue
        barF.append(TF[:,m[:TF.shape[1]]].mean(1))
        w=rms[m]+1e-6
        barC.append((C[:,m]*w).sum(1)/w.sum()); barE.append(float(np.mean(rms[m])))
    barC=np.array(barC); barE=np.array(barE); barF=np.array(barF)
    # phrase phase: novelty between neighbouring 4-bar windows
    nov=np.zeros(len(bars))
    for i in range(4,len(bars)-4):
        a=barC[i-4:i].mean(0); b=barC[i:i+4].mean(0)
        nov[i]=np.linalg.norm(a/ (a.sum()+1e-9)-b/(b.sum()+1e-9))*3+abs(np.log((barE[i:i+4].mean()+1e-4)/(barE[i-4:i].mean()+1e-4)))
    phase8=int(np.argmax([nov[o::8].sum() for o in range(8)]))
    # waveform peaks
    N=1600; seg=len(y)//N
    pk=np.abs(y[:seg*N]).reshape(N,seg).max(1); pk=(pk/pk.max()).round(3).tolist()
    # global chroma
    gw=rms+1e-6; G=(C*gw).sum(1)/gw.sum()
    out[path]=dict(dur=dur,bpm=bpm,bars=bars.tolist(),barC=barC.tolist(),barE=barE.tolist(),barF=barF.tolist(),phase8=phase8,peaks=pk,G=G.tolist())
    print(path,round(bpm,2),len(bars),'bars, downbeat k',k,vals,'phase',phase8,file=sys.stderr)
json.dump(out,open('/tmp/work/raw.json','w'))
