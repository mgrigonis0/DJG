import json,numpy as np,librosa,collections
ev=json.load(open('/tmp/work/flagged.json'));raw=json.load(open('/tmp/work/raw.json'));bj=json.load(open('/tmp/work/beats_final.json'))
paths={p.split('/')[-1]:p for p in raw};SR=22050;HOP=256
byfile=collections.defaultdict(list)
fmap={'audio/t%d.mp3'%i:p for i,p in enumerate(raw)}
for e in ev: byfile[fmap[e['file']]].append(e)
N=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
stats=collections.Counter();examples=collections.defaultdict(list)
for p,es in byfile.items():
    y,_=librosa.load(p,sr=SR);yh=librosa.effects.harmonic(y,margin=2.0);tun=bj[p]['tuning'];ibi=np.median(np.diff(bj[p]['beats']))
    lo={0:'C1',1:'C3',2:'C5'}
    for reg in (0,1,2):
        fmin=librosa.note_to_hz(lo[reg])*2**(tun/12);nb=120*(2 if reg<2 else 3)
        C=np.abs(librosa.cqt(yh,sr=SR,hop_length=HOP,fmin=fmin,n_bins=nb,bins_per_octave=120))
        ft=librosa.frames_to_time(np.arange(C.shape[1]),sr=SR,hop_length=HOP)
        for e in [x for x in es if x['reg']==reg]:
            m=(ft>=e['time'])&(ft<e['time']+ibi)
            if not m.any():continue
            seg=C[:,m];pc=e['note']
            # look in a +-70 cent window around every octave of the flagged pitch class, take the strongest
            best=None
            for o in range(nb//120):
                c0=o*120+pc*10;w=np.arange(max(0,c0-7),min(nb,c0+8))
                sub=seg[w];e_=sub.max(0).sum()
                if best is None or e_>best[0]:best=(e_,w,c0)
            _,w,c0=best;sub=seg[w];pk=w[np.argmax(sub,0)]-c0      # per-frame peak offset in 10-cent steps
            strong=sub.max(0)>=.3*sub.max();d=pk[strong]*10
            if len(d)<3:cls='too faint'
            elif d.max()-d.min()>=50:cls='bend/glide (moves %d-%d cents)'%(d.min(),d.max()) if False else 'bend/glide'
            elif abs(np.median(d))>30:cls='off-centre (between notes)'
            else:cls='steady, in tune'
            stats[(['bass','mid','high'][reg],cls)]+=1
            if len(examples[cls])<4:examples[cls].append(f"{p.split('/')[-1][:18]} {N[pc]} {['bass','mid','high'][reg]} @{e['time']:.1f}s offsets {d.min() if len(d) else 0}..{d.max() if len(d) else 0} median {np.median(d) if len(d) else 0:.0f}")
for k,v in sorted(stats.items()):print(k,v)
for k,v in examples.items():print('--',k);[print('   ',x) for x in v]
