# bass band from a pitch tracker (pYIN): only voiced, pitched frames count; the kick's pitch is found
# (one note, always in the first half of the beat) and removed. mid/high bands come from beats.json.
import sys,json,numpy as np,librosa
sys.path.insert(0,'/tmp/scripts');from bassf0 import bass_track
old=json.load(open('/tmp/work/beats.json'));out={}
for p,v in old.items():
    t,f0,vp,rms=bass_track(p);beats=np.array(v['beats']);ibi=np.median(np.diff(beats))
    m=librosa.hz_to_midi(f0)-v['tuning'];ok=(vp>.5)&np.isfinite(m);mi=np.where(ok,np.round(np.nan_to_num(m)).astype(int),-1)
    idx=np.clip(np.searchsorted(beats,t)-1,0,len(beats)-1);ph=(t-beats[idx])/ibi
    kick=set()
    for note in np.unique(mi[mi>=0]):
        sel=mi==note
        if sel.sum()<200: continue
        if (ph[sel]<.5).mean()>.85 and sel.sum()>0.15*ok.sum(): kick.add(int(note))
    good=ok&~(np.isin(mi,list(kick))&(ph<.5))
    B=np.zeros((len(beats),12))
    np.add.at(B,(idx[good],mi[good]%12),(rms[good]*vp[good]))
    cnt=np.bincount(idx,minlength=len(beats))+1e-9;B=B/cnt[:,None]
    R=np.array(v['R'],float);mid=R[:,1].sum(1)
    sc=np.median(mid[mid>0])/max(np.median(B.sum(1)[B.sum(1)>0]),1e-9);B*=sc
    R[:,0]=B
    out[p]=dict(v,R=np.clip(np.round(R),0,999).astype(int).tolist())
    N=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];h=B.sum(0);h/=h.sum()
    print(p.split('/')[-1][:20],'kick notes',[librosa.midi_to_note(k) for k in kick],'bass:',' '.join(f'{N[i]}{h[i]*100:.0f}' for i in np.argsort(-h)[:7]),file=sys.stderr)
json.dump(out,open('/tmp/work/beats3.json','w'))
