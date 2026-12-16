"""Hi-hat/cymbal activity, second design. The first design (per-bin dB flux) rewarded dull tracks:
in a near-empty top band every tiny noise wobble is a big dB jump. Here the 5-11 kHz band is summed
first, then turned into dB, and a 'hit' only counts if the band is within 30 dB of the frame's
loudest band, so hiss and codec noise can't register."""
import pickle, json, numpy as np, librosa, importlib.util
from multiprocessing import Pool
s=importlib.util.spec_from_file_location('e3','/mnt/project-files/energy/energy.py'); en=importlib.util.module_from_spec(s); s.loader.exec_module(en)
SR,HOP,NFFT=en.SR,en.HOP,en.NFFT
def hf2(y):
    S=np.abs(librosa.stft(y,n_fft=NFFT,hop_length=HOP))**2
    f=librosa.fft_frequencies(sr=SR,n_fft=NFFT)
    band=10*np.log10(S[f>=5000].sum(0)+1e-12)
    mel=librosa.power_to_db(librosa.feature.melspectrogram(S=S,sr=SR,n_mels=48,fmax=10000))
    audible=band-10*np.log10(S[f>=5000].shape[0])>mel.max(0)-30   # per-bin-average level vs loudest band
    rise=np.maximum(0,np.diff(band,prepend=band[0]))*audible
    per=int(round(en.STEP_S*SR/HOP)); n=len(rise)//per
    hits=(rise>3)&(np.r_[0,rise[:-1]]<=3)            # rising edges of >3 dB jumps
    w=int(8*SR/HOP); rate=np.convolve(hits.astype(float),np.ones(w)/(w*HOP/SR),'same')
    P=lambda x: x[:n*per].reshape(n,per).mean(1)
    return {'hf2_flux':P(rise),'hf2_rate':P(rate)}
def job(a):
    k,p=a; y,_=librosa.load(p,sr=SR,mono=True); return k,hf2(y)
if __name__=='__main__':
    F=pickle.load(open('/tmp/cache/feats.pkl','rb'))
    meta=json.load(open('/mnt/project-files/energy/meta.json')); t2u={v['title']:u for u,v in meta.items()}
    jobs=[]
    for k in F:
        if k.startswith('crate:'): jobs.append((k,'/mnt/project-files/uploads/hearth/'+t2u[k[6:]]))
        elif k.startswith('fma:'): jobs.append((k,f'/tmp/fma/audio/{k[4:]}.mp3'))
        elif k.startswith('merp:'): jobs.append((k,f'/tmp/merp/audio/{k[5:]}.wav'))
    with Pool(4) as p: out=dict(p.map(job,jobs))
    pickle.dump(out,open('/tmp/cache/hf2.pkl','wb')); print('done',len(out))
