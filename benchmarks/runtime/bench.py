import sys,time,json,resource,numpy as np,librosa,scipy.signal as ss
SR=22050;HOP=512
which=sys.argv[1];path=sys.argv[2];T={}
def tick(name,t0,c0):
    T[name]=(round(time.perf_counter()-t0,3),round(time.process_time()-c0,3))
def st(): return time.perf_counter(),time.process_time()
t,c=st();y,_=librosa.load(path,sr=SR,mono=True);tick('decode',t,c)
dur=len(y)/SR
if which=='energy':
    import energy_mod as E
    t,c=st();bpm=E.felt_bpm(y);tick('felt_bpm',t,c)
    t,c=st();f=E.raw_features(y);tick('raw_features',t,c)
    t,c=st();cur=E.energy_curve(f);k=E.kick_presence(y,bpm);n=min(len(k),len(cur));E.section_curve({a:b[:n] for a,b in f.items()},k[:n]);tick('kick+sections',t,c)
else:
    # analyze.py
    t,c=st();yh,yp=librosa.effects.hpss(y);tick('A_hpss',t,c)
    t,c=st();o=librosa.onset.onset_strength(y=y,sr=SR,hop_length=HOP);librosa.beat.beat_track(onset_envelope=o,sr=SR,hop_length=HOP,start_bpm=120,tightness=200)
    S=np.abs(librosa.stft(yp,hop_length=HOP));tick('A_beats',t,c)
    t,c=st();librosa.feature.chroma_cqt(y=yh,sr=SR,hop_length=HOP,fmin=librosa.note_to_hz('C1'),n_octaves=7,bins_per_octave=36);tick('A_chroma_cqt',t,c)
    t,c=st();librosa.feature.mfcc(y=y,sr=SR,hop_length=HOP,n_mfcc=13);np.abs(librosa.stft(y,hop_length=HOP))**2;librosa.feature.rms(y=y,hop_length=HOP);tick('A_mfcc_stft',t,c)
    # beats.py
    t,c=st();yh2=librosa.effects.harmonic(y,margin=2.0);tick('B_harmonic',t,c)
    t,c=st();np.abs(librosa.cqt(yh2,sr=SR,fmin=librosa.note_to_hz('C2'),n_bins=600,bins_per_octave=120,hop_length=2048));tick('B_tuning_cqt600',t,c)
    t,c=st();np.abs(librosa.stft(y,n_fft=2048,hop_length=256));np.abs(librosa.cqt(yh2,sr=SR,hop_length=HOP,fmin=librosa.note_to_hz('C1'),n_bins=252,bins_per_octave=36));tick('B_cqt252',t,c)
    # beats_final.py: harmonic again + cqt252 again + bass_track (decode+harmonic+pyin)
    t,c=st();np.abs(librosa.cqt(yh2,sr=SR,hop_length=HOP,fmin=librosa.note_to_hz('C1'),n_bins=252,bins_per_octave=36));tick('F_cqt252',t,c)
    t,c=st();b,a=ss.butter(6,280/(SR/2));yl=ss.filtfilt(b,a,yh2);yl=librosa.resample(yl,orig_sr=SR,target_sr=4000);tick('F_bass_filter',t,c)
    t,c=st();librosa.pyin(yl,fmin=38,fmax=260,sr=4000,frame_length=512,hop_length=64,center=True,resolution=0.1);tick('F_pyin',t,c)
    # beats_stable.py
    t,c=st();np.abs(librosa.cqt(yh2,sr=SR,hop_length=HOP,fmin=librosa.note_to_hz('C3'),n_bins=300,bins_per_octave=60));tick('S_cqt300',t,c)
r=resource.getrusage(resource.RUSAGE_SELF)
print(json.dumps(dict(which=which,path=path.split('/')[-1],dur=dur,T=T,maxrss_mb=r.ru_maxrss/1024)))
