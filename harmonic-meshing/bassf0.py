import sys,time,json,numpy as np,librosa,scipy.signal as ss
SR=4000
def bass_track(path):
    y,_=librosa.load(path,sr=22050,mono=True);yh=librosa.effects.harmonic(y,margin=2.0)
    b,a=ss.butter(6,280/(22050/2));yl=ss.filtfilt(b,a,yh);yl=librosa.resample(yl,orig_sr=22050,target_sr=SR)
    f0,vf,vp=librosa.pyin(yl,fmin=38,fmax=260,sr=SR,frame_length=512,hop_length=64,center=True,resolution=0.1)
    rms=librosa.feature.rms(y=yl,frame_length=512,hop_length=64)[0][:len(f0)]
    t=librosa.frames_to_time(np.arange(len(f0)),sr=SR,hop_length=64)
    return t,f0,vp,rms
if __name__=='__main__':
    t0=time.time();t,f0,vp,rms=bass_track(sys.argv[1]);print('secs',time.time()-t0,'frames',len(f0),'voiced',np.mean(vp>.5))
    N=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
    m=librosa.hz_to_midi(f0);ok=(vp>.5)&np.isfinite(m)
    pcs=np.round(m[ok]).astype(int)%12;w=rms[ok]
    h=np.bincount(pcs,weights=w,minlength=12);h/=h.sum();print(' '.join(f'{N[i]}{h[i]*100:.0f}' for i in np.argsort(-h)[:8]))
