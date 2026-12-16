"""Candidate ingredient: hi-hat / cymbal activity (5-11 kHz band), per 0.5 s step.
  hf_flux : mean positive spectral flux in the band (how much the top end 'ticks')
  hf_rate : detected high-band hits per second (8 s windows)
Both are level-independent (computed on dB, flux normalised by the track's own band level is NOT used,
so a quiet hat still counts)."""
import sys, pickle, json, numpy as np, librosa, importlib.util
from multiprocessing import Pool
s=importlib.util.spec_from_file_location('e3','/mnt/project-files/energy/energy.py'); en=importlib.util.module_from_spec(s); s.loader.exec_module(en)
SR,HOP,NFFT=en.SR,en.HOP,en.NFFT

def hf(y):
    S=np.abs(librosa.stft(y,n_fft=NFFT,hop_length=HOP))**2
    f=librosa.fft_frequencies(sr=SR,n_fft=NFFT); band=(f>=5000)
    db=librosa.power_to_db(S[band],ref=np.max(S)+1e-12,top_db=80)
    flux=np.maximum(0,np.diff(db,axis=1,prepend=db[:,:1])).mean(0)
    per=int(round(en.STEP_S*SR/HOP)); n=len(flux)//per
    hf_flux=flux[:n*per].reshape(n,per).mean(1)
    on=librosa.onset.onset_detect(onset_envelope=flux,sr=SR,hop_length=HOP,units='frames',backtrack=False,delta=0.5,wait=2)
    hits=np.zeros(len(flux)); hits[on]=1
    w=int(8*SR/HOP); rate=np.convolve(hits,np.ones(w)/(w*HOP/SR),'same')
    hf_rate=rate[:n*per].reshape(n,per).mean(1)
    return {'hf_flux':hf_flux,'hf_rate':hf_rate}

def job(a):
    k,p=a; y,_=librosa.load(p,sr=SR,mono=True); return k,hf(y)

if __name__=='__main__':
    F=pickle.load(open('/tmp/cache/feats.pkl','rb'))
    meta=json.load(open('/mnt/project-files/energy/meta.json')); t2u={v['title']:u for u,v in meta.items()}
    jobs=[]
    for k in F:
        if k.startswith('crate:'): jobs.append((k,'/mnt/project-files/uploads/hearth/'+t2u[k[6:]]))
        elif k.startswith('fma:'): jobs.append((k,f'/tmp/fma/audio/{k[4:]}.mp3'))
        elif k.startswith('merp:'): jobs.append((k,f'/tmp/merp/audio/{k[5:]}.wav'))
    with Pool(4) as p: out=dict(p.map(job,jobs))
    pickle.dump(out,open('/tmp/cache/hf.pkl','wb')); print('done',len(out))
