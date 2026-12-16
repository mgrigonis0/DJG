"""Candidate fix for two failed behaviour tests.
Root cause: brightness, noisiness (flatness) and fullness were measured against the WHOLE spectrum,
so the kick/bass level leaked into them (adding a kick made the track 'duller' and 'emptier'),
and flatness used raw FFT bins, so the empty bins an MP3 encoder leaves behind read as 'less noisy'.
Fix: measure the three timbre ingredients from 150 Hz up (the low end has its own ingredient),
and floor the spectrum at -60 dB below each frame's peak before flatness (below hearing in a mix anyway)."""
import sys, pickle, json, numpy as np, librosa, importlib.util
from multiprocessing import Pool
s=importlib.util.spec_from_file_location('e3','/mnt/project-files/energy/energy.py'); en=importlib.util.module_from_spec(s); s.loader.exec_module(en)
SR,HOP,NFFT=en.SR,en.HOP,en.NFFT
def tfeats(y):
    S=np.abs(librosa.stft(y,n_fft=NFFT,hop_length=HOP))**2
    f=librosa.fft_frequencies(sr=SR,n_fft=NFFT); hi=f>=150
    Sh=S[hi]; fl=np.maximum(Sh, Sh.max(0,keepdims=True)*1e-6+1e-12)
    flat_hi=10*np.log10(np.exp(np.log(fl).mean(0))/fl.mean(0))
    Sa=np.maximum(S, S.max(0,keepdims=True)*1e-6+1e-12)
    flat_floor=10*np.log10(np.exp(np.log(Sa).mean(0))/Sa.mean(0))
    bright_hi=10*np.log10(S[f>=2500].sum(0)/(Sh.sum(0)+1e-10)+1e-10)
    mel=librosa.power_to_db(librosa.feature.melspectrogram(S=S,sr=SR,n_mels=40,fmin=150,fmax=10000))
    full_hi=(mel>mel.max(0,keepdims=True)-35).mean(0)
    per=int(round(en.STEP_S*SR/HOP)); n=S.shape[1]//per
    P=lambda x: x[:n*per].reshape(n,per).mean(1)
    return {'flat_hi':P(flat_hi),'flat_floor':P(flat_floor),'bright_hi':P(bright_hi),'full_hi':P(full_hi)}
def job(a):
    k,p=a; y,_=librosa.load(p,sr=SR,mono=True); return k,tfeats(y)
if __name__=='__main__':
    F=pickle.load(open('/tmp/cache/feats.pkl','rb'))
    meta=json.load(open('/mnt/project-files/energy/meta.json')); t2u={v['title']:u for u,v in meta.items()}
    jobs=[]
    for k in F:
        if k.startswith('crate:'): jobs.append((k,'/mnt/project-files/uploads/hearth/'+t2u[k[6:]]))
        elif k.startswith('fma:'): jobs.append((k,f'/tmp/fma/audio/{k[4:]}.mp3'))
        elif k.startswith('merp:'): jobs.append((k,f'/tmp/merp/audio/{k[5:]}.wav'))
    with Pool(4) as p: out=dict(p.map(job,jobs))
    pickle.dump(out,open('/tmp/cache/timbre.pkl','wb')); print('done',len(out))
