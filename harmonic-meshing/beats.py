# per-beat pitch-class energy in 3 registers, on the constant-tempo grid from raw.json
import sys,json,numpy as np,librosa
raw=json.load(open('/tmp/work/raw.json'));SR=22050;HOP=512;out={}
for path,t in raw.items():
    y,_=librosa.load(path,sr=SR,mono=True)
    yh=librosa.effects.harmonic(y,margin=2.0)
    # tuning: fold 10-cent CQT energy onto one semitone, circular mean of the sharpened histogram
    Ct=np.abs(librosa.cqt(yh,sr=SR,fmin=librosa.note_to_hz('C2'),n_bins=600,bins_per_octave=120,hop_length=2048))**2
    e=Ct.sum(1);h=np.array([e[np.arange(len(e))%10==k].sum() for k in range(10)]);h=h-h.min()
    z=(h*np.exp(2j*np.pi*np.arange(10)/10)).sum()/h.sum();tun=float(np.angle(z)/(2*np.pi));conf=float(abs(z))
    print('tuning %.3f conf %.2f'%(tun,conf),file=sys.stderr)
    # bass sustain: low-band energy floor (30th pct) vs mean, per beat; kicks give ~0, held bass ~0.7
    Sl=np.abs(librosa.stft(y,n_fft=2048,hop_length=256))**2;frl=librosa.fft_frequencies(sr=SR,n_fft=2048)
    El=Sl[(frl>25)&(frl<130)].sum(0);ftl=librosa.frames_to_time(np.arange(len(El)),sr=SR,hop_length=256)
    M=np.abs(librosa.cqt(yh,sr=SR,hop_length=HOP,fmin=librosa.note_to_hz('C1')*2**(tun/12),n_bins=84*3,bins_per_octave=36))
    nb=M.shape[0]; note=(np.arange(nb)+1)//3; note=np.minimum(note,83)
    N=np.zeros((84,M.shape[1]))
    np.add.at(N,note,M)
    ft=librosa.frames_to_time(np.arange(M.shape[1]),sr=SR,hop_length=HOP)
    bars=np.array(t['bars']); ibi=np.median(np.diff(bars))/4
    beats=np.concatenate([bars[:,None]+np.arange(4)[None,:]*(np.append(np.diff(bars),ibi*4)[:,None]/4)],0).ravel()
    edges=np.append(beats,t['dur'])
    R=[];kickrej=[];gates=[]
    for i in range(len(beats)):
        m=(ft>=edges[i])&(ft<edges[i+1])
        if not m.any(): R.append(np.zeros((3,12))); continue
        seg=N[:,m].reshape(7,12,-1)
        low=seg[0:2].sum(0)                      # 12 x frames
        # a bass note must hold its pitch for most of the beat: 30th percentile over frames
        # drops kicks (short, pitch-sweeping) but keeps sustained, tuned bass (incl. long 808s)
        ml=(ftl>=edges[i])&(ftl<edges[i+1]);el=El[ml] if ml.any() else np.zeros(1)
        gate=float(np.clip(np.percentile(el,30)/(el.mean()+1e-9)/0.2,0,1))
        lowS=low.mean(1)*gate;gates.append(gate)
        R.append(np.vstack([lowS,seg[2:4].sum(0).mean(1),seg[4:7].sum(0).mean(1)]))
        kickrej.append(low.mean(1).sum()-lowS.sum())  # low C1-B2, mid C3-B4, high C5+
    R=np.array(R)  # beats x 3 x 12
    R=R/np.percentile(R.sum((1,2)),95)
    out[path]=dict(tuning=round(float(tun),3),tconf=round(conf,2),beats=beats.round(3).tolist(),R=np.clip(np.round(R*100),0,999).astype(int).tolist())
    print(path,'bass gate mean %.2f, beats with gate<.3: %.2f'%(np.mean(gates),np.mean(np.array(gates)<.3)),file=sys.stderr)
    print(path,len(beats),'low-band energy kept %.2f'%(R[:,0].sum()/(R[:,0].sum()+np.sum(kickrej)/np.percentile(R.sum((1,2)),95)*0+1e-9)),file=sys.stderr)
json.dump(out,open('/tmp/work/beats.json','w'))
