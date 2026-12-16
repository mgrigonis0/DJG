import sys,json,numpy as np,librosa,pandas as pd
from multiprocessing import Pool
sys.path.insert(0,'/tmp/v3'); from mikbpm import lookup,CRATE
SR=22050;HOP=512
def vote(y):
    S=np.abs(librosa.stft(y,n_fft=2048,hop_length=HOP))**2
    low=librosa.power_to_db(librosa.feature.melspectrogram(S=S,sr=SR,n_mels=32,fmax=200))
    full=librosa.power_to_db(librosa.feature.melspectrogram(S=S,sr=SR,n_mels=64))
    ol=librosa.onset.onset_strength(S=low,sr=SR); of=librosa.onset.onset_strength(S=full,sr=SR)
    bl=float(np.atleast_1d(librosa.feature.tempo(onset_envelope=ol,sr=SR,start_bpm=125))[0])
    bf=float(np.atleast_1d(librosa.feature.tempo(onset_envelope=of,sr=SR,start_bpm=125))[0])
    if abs(bl-bf)/bf<0.04: return bf
    tl=librosa.feature.tempogram(onset_envelope=ol,sr=SR).mean(1); tf=librosa.feature.tempogram(onset_envelope=of,sr=SR).mean(1)
    fr=librosa.tempo_frequencies(len(tl),sr=SR)
    def st(b,t):
        m=(fr>b*0.97)&(fr<b*1.03); return t[m].max()/t[1:].max() if m.any() else 0
    sl=st(bl,tl)+st(bl,tf); sf=st(bf,tl)+st(bf,tf)
    return bl if sl>sf else bf
def work(job):
    name,path,ref=job; y,_=librosa.load(path,sr=SR); return name,ref,vote(y)
if __name__=='__main__':
    r=json.load(open('tempo_res.json'))
    d=pd.read_csv('/tmp/fma/fma_house_results.csv'); e=json.load(open('/mnt/project-files/energy/energy_results.json'))
    paths={r_.title:f'/tmp/fma/audio/{r_.id}.mp3' for _,r_ in d.iterrows()}; paths.update({v['title']:'/mnt/project-files/uploads/hearth/'+k for k,v in e.items()})
    jobs=[(n,paths[n],ref) for n,ref,_ in r]
    with Pool(4) as p: res=p.map(work,jobs)
    ok=np.mean([abs(b-ref)/ref<0.04 for _,ref,b in res]); print('vote within 4%',round(ok,2))
    for n,ref,b in res:
        if abs(b-ref)/ref>=0.04: print(' miss',n[:24],ref,round(b))
