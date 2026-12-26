import sys; sys.path.insert(0,'../v13'); import librosa,numpy as np,pyworld as pw,vocals
F=vocals.FPS; o=np.load('out/n8_500.npz')
for n in('mix','profit'):
    y,_=librosa.load(f'real/{n}.mp3',sr=22050); h,k=vocals.hear(y,22050); V=vocals.vocals(h,k); s,_=librosa.load(f'real/{"female" if n=="mix" else n}.mp3',sr=22050); f,t=pw.harvest(s.astype(float),22050,f0_floor=70,f0_ceil=1000,frame_period=10); m=np.where(f>0,69+12*np.log2(np.maximum(f,1)/440),np.nan)
    e=[]; 
    for v in V:
        for p in v['pitches']:
            x=m[int(p['time']*100):int((p['time']+p['held'])*100)]; x=x[np.isfinite(x)]; e.append((p['held'],p['pitch']-np.median(x) if len(x)>3 else np.nan,np.std(x) if len(x)>3 else np.nan))
    e=np.array(e); d=abs(e[:,1]); print(n,len(V),'vocals',round(sum(v['length'] for v in V)),'s; pitches',len(e),'held s',e[:,0].sum().round(1),'| right key',(d<.6).mean().round(2),'next key',((d>=.6)&(d<1.5)).mean().round(2),'octave',(abs(d-12)<.6).mean().round(2),'other',((d>=1.5)&(abs(d-12)>=.6)).mean().round(2),'no pitch there',np.isnan(d).mean().round(2),'median wobble',np.nanmedian(e[:,2]).round(2))
