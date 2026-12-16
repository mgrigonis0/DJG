# mid/high registers with a "steady, in-tune pitch" rule: 60-bins-per-octave CQT (20-cent steps), per frame keep only
# spectral peaks that sit within +-20 cents of a note centre (energy between notes = slides, sweeps, smear, is discarded),
# then per beat a note counts by its median over the beat's frames (it must hold for at least half the beat).
import sys,json,numpy as np,librosa
bf=json.load(open('/tmp/work/beats_final.json'));raw=json.load(open('/tmp/work/raw.json'));SR=22050;HOP=512;out={}
for p,v in bf.items():
    y,_=librosa.load(p,sr=SR,mono=True);yh=librosa.effects.harmonic(y,margin=2.0);tun=v['tuning']
    C=np.abs(librosa.cqt(yh,sr=SR,hop_length=HOP,fmin=librosa.note_to_hz('C3')*2**(tun/12)*2**(-2/60),n_bins=300,bins_per_octave=60))
    # bin b: note (b+2)//5, offset (b+2)%5 -> 2 = centre; 1,3 = +-20 cents; 0,4 = +-40 cents
    pk=(C>np.roll(C,1,0))&(C>=np.roll(C,-1,0))
    off=np.arange(300)%5;note=np.arange(300)//5
    keep=pk&np.isin(off,[1,2,3])[:,None]
    E=np.zeros((60,C.shape[1]));np.add.at(E,note,np.where(keep,C,0))
    # glide detector: peaks sitting ~40 cents off-centre lie between two notes (bends, slides, vibrato)
    # BE[n] = peak energy between note n and n+1
    btw=pk&np.isin(off,[0,4])[:,None];nb=np.where(off==4,note,note-1)
    BE=np.zeros((61,C.shape[1]));np.add.at(BE,np.clip(nb,-1,59)+1,np.where(btw,C,0));BE=BE[1:]
    ft=librosa.frames_to_time(np.arange(C.shape[1]),sr=SR,hop_length=HOP)
    beats=np.array(v['beats']);edges=np.append(beats,raw[p]['dur'])
    MID=np.zeros((len(beats),12));HIGH=np.zeros((len(beats),12))
    for i in range(len(beats)):
        m=(ft>=edges[i])&(ft<edges[i+1])
        if not m.any():continue
        med=np.median(E[:,m],axis=1)            # held for at least half the beat
        g=BE[:,m].mean(1)
        # two neighbouring notes joined by energy in between are one bending note
        for n in range(59):
            a,b=med[n],med[n+1]
            if a>0 and b>0 and g[n]>=.3*min(a,b):
                # a bending pitch is heard as an inflection, not as a fixed clashing note: keep a little of it
                if a>=b:med[n]=.35*(a+b);med[n+1]=0
                else:med[n+1]=.35*(a+b);med[n]=0
        med=med.reshape(5,12)
        MID[i]=med[0:2].sum(0);HIGH[i]=med[2:5].sum(0)
    R=np.array(v['R'],float)
    for b,X in ((1,MID),(2,HIGH)):
        tot=X.sum(1);ref=np.percentile(tot[tot>0],95) if (tot>0).any() else 1;R[:,b]=X/ref*100
    out[p]=dict(v,R=np.round(R,1).tolist())
    print(p.split('/')[-1][:24],'beats with mid notes',(MID.sum(1)>0).mean().round(2),'high',(HIGH.sum(1)>0).mean().round(2),file=sys.stderr,flush=True)
json.dump(out,open('/tmp/work/beats_stable.json','w'))
