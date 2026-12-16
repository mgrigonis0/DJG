# Per-beat notes, three registers, each normalised on its own (the earlier joint normalisation + integer rounding
# erased the mid/high registers: bass CQT magnitudes are ~10x larger, so melody and chords rounded to 0).
# bass: pYIN pitch tracker, voiced frames only, the track's kick pitch removed (one note, always in the first half of the beat)
# mid C3-B4 and high C5-B7: 36-bin CQT of the harmonic part, tuned per track
import sys,json,numpy as np,librosa
sys.path.insert(0,'/tmp/scripts');from bassf0 import bass_track
old=json.load(open('/tmp/work/beats.json'));raw=json.load(open('/tmp/work/raw.json'));SR=22050;HOP=512;out={}
for p,v in old.items():
    y,_=librosa.load(p,sr=SR,mono=True);yh=librosa.effects.harmonic(y,margin=2.0);tun=v['tuning']
    M=np.abs(librosa.cqt(yh,sr=SR,hop_length=HOP,fmin=librosa.note_to_hz('C1')*2**(tun/12),n_bins=252,bins_per_octave=36))
    note=np.minimum((np.arange(252)+1)//3,83);Nn=np.zeros((84,M.shape[1]));np.add.at(Nn,note,M)
    ft=librosa.frames_to_time(np.arange(M.shape[1]),sr=SR,hop_length=HOP)
    beats=np.array(v['beats']);edges=np.append(beats,raw[p]['dur']);ibi=np.median(np.diff(beats))
    MID=np.zeros((len(beats),12));HIGH=np.zeros((len(beats),12))
    for i in range(len(beats)):
        m=(ft>=edges[i])&(ft<edges[i+1])
        if not m.any():continue
        oc=Nn[:,m].mean(1).reshape(7,12);MID[i]=oc[2:4].sum(0);HIGH[i]=oc[4:7].sum(0)
    t,f0,vp,rms=bass_track(p)
    mi_=librosa.hz_to_midi(f0)-tun;ok=(vp>.5)&np.isfinite(mi_);mi=np.where(ok,np.round(np.nan_to_num(mi_)).astype(int),-1)
    idx=np.clip(np.searchsorted(beats,t)-1,0,len(beats)-1);ph=(t-beats[idx])/ibi;kick=set()
    for nt in np.unique(mi[mi>=0]):
        sel=mi==nt
        if sel.sum()>=200 and (ph[sel]<.5).mean()>.85 and sel.sum()>.15*ok.sum():kick.add(int(nt))
    # steady, in-tune pitch only: within 30 cents of the note and not moving more than half a semitone over +-3 frames (~50 ms)
    mf=np.nan_to_num(mi_,nan=-99.0);from scipy.ndimage import maximum_filter1d,minimum_filter1d
    rng=maximum_filter1d(mf,7)-minimum_filter1d(np.where(ok,mf,999.0),7)
    steady=ok&(np.abs(mi_-np.round(np.nan_to_num(mi_)))<=.3)&(rng<.5)
    good=steady&~(np.isin(mi,list(kick))&(ph<.5))
    print('  bass frames voiced',int(ok.sum()),'steady',int(steady.sum()),file=sys.stderr)
    BASS=np.zeros((len(beats),12));np.add.at(BASS,(idx[good],mi[good]%12),rms[good]*vp[good])
    BASS/=(np.bincount(idx,minlength=len(beats))[:,None]+1e-9)
    R=np.stack([BASS,MID,HIGH],1)
    for b in range(3):
        tot=R[:,b].sum(1);ref=np.percentile(tot[tot>0],95) if (tot>0).any() else 1
        R[:,b]=R[:,b]/ref*100
    out[p]=dict(tuning=v['tuning'],tconf=v['tconf'],beats=v['beats'],R=np.round(R,1).tolist(),kick=[librosa.midi_to_note(k) for k in kick])
    print(p.split('/')[-1][:22],'kick',out[p]['kick'],'band p50 totals',np.median(R.sum(2),0).round(1),file=sys.stderr,flush=True)
json.dump(out,open('/tmp/work/beats_final.json','w'))
