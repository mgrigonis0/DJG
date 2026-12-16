import time,numpy as np,librosa,sys
p=sys.argv[1];T={}
t=time.time();y,_=librosa.load(p,sr=22050,mono=True);T['decode']=time.time()-t
t=time.time();yh,yp=librosa.effects.hpss(y);T['hpss']=time.time()-t
t=time.time();o=librosa.onset.onset_strength(y=y,sr=22050);librosa.beat.beat_track(onset_envelope=o,sr=22050);T['beats']=time.time()-t
t=time.time();C=librosa.feature.chroma_cqt(y=yh,sr=22050,fmin=librosa.note_to_hz('C1'),n_octaves=7,bins_per_octave=36);T['chroma_cqt']=time.time()-t
t=time.time();librosa.feature.chroma_stft(y=y,sr=22050,n_fft=8192);T['chroma_stft_alt']=time.time()-t
t=time.time();librosa.feature.mfcc(y=y,sr=22050);T['mfcc']=time.time()-t
print(len(y)/22050,{k:round(v,2) for k,v in T.items()})
