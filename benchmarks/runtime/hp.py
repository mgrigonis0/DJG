import time,numpy as np,librosa,scipy.ndimage as nd,sys
for sr in (22050,11025):
    y,_=librosa.load(sys.argv[1],sr=sr,mono=True);d=len(y)/sr/60
    nfft=2048 if sr==22050 else 1024
    t=time.perf_counter();D=librosa.stft(y,n_fft=nfft,hop_length=nfft//4);a=time.perf_counter()
    S=np.abs(D);H=nd.median_filter(S,size=(1,31),mode='reflect');P=nd.median_filter(S,size=(31,1),mode='reflect');b=time.perf_counter()
    mh=librosa.util.softmask(H,2*P,power=2);yh=librosa.istft(D*mh,hop_length=nfft//4,length=len(y));c=time.perf_counter()
    print(sr,'per audio-min: stft %.2f median filters %.2f mask+istft %.2f'%((a-t)/d,(b-a)/d,(c-b)/d))
