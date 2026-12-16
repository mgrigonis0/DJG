# merge phrases (data.json from score.py) with per-beat notes (beats.json), remove kick pitch from the bass band,
# and recompute each phrase's note profile, local scale and chord from the cleaned per-beat notes
import json,sys,numpy as np
sys.argv=[sys.argv[0],'0','0','0','0','0.75','0.1','0.7'];exec(open('/tmp/scripts/score.py').read().split("data={'tracks'")[0].split('LAM=float')[0])
N=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']
SC={'major':[0,2,4,5,7,9,11],'natural minor':[0,2,3,5,7,8,10],'harmonic minor':[0,2,3,5,7,8,11],'melodic minor':[0,2,3,5,7,9,11],'dorian':[0,2,3,5,7,9,10],'mixolydian':[0,2,4,5,7,9,10],'lydian':[0,2,4,6,7,9,11],'phrygian':[0,1,3,5,7,8,10]}
PRIOR={'major':.03,'natural minor':.03,'harmonic minor':0,'melodic minor':0,'dorian':.01,'mixolydian':.01,'lydian':0,'phrygian':0}
def notes(c):
    s=np.clip(c-np.median(c),0,None);return s/(s.sum()+1e-9)
def plausible_mask(p,margin=.008):
    # union of every scale whose note coverage is within `margin` of the best: a note is 'outside' only if no plausible scale has it
    sc=[]
    for r in range(12):
        for n,iv in SC.items():
            m=np.zeros(12);m[[(r+i)%12 for i in iv]]=1;sc.append(((p*m).sum(),m))
    b=max(x[0] for x in sc);u=np.zeros(12)
    for v,m in sc:
        if v>=b-margin:u=np.maximum(u,m)
    return u.astype(int).tolist()
def scale(p):
    best=None
    for r in range(12):
        for n,iv in SC.items():
            m=np.zeros(12);m[[(r+i)%12 for i in iv]]=1
            s=(p*m).sum()+.01*(p[r]+.5*p[(r+7)%12])+.1*PRIOR[n]  # coverage of the notes decides; root and mode only break ties
            if best is None or s>best[0]:best=(s,r,n)
    return N[best[1]]+' '+best[2]
def chord(p):
    best=None
    for r in range(12):
        for q,iv in(('',[0,4,7]),('m',[0,3,7])):
            s=p[[(r+i)%12 for i in iv]].sum()
            if best is None or s>best[0]:best=(s,N[r]+q)
    return best[1]
b=json.load(open('/tmp/work/beats_stable.json'));d=json.load(open('/tmp/work/data.json'))
for t,(path,v) in zip(d['tracks'],b.items()):
    R=np.array(v['R'],float)
    low=R[:,0,:];K=np.zeros(12)   # always-on low energy per pitch class = kick (and rumble)
    low=np.clip(low-K,0,None)
    # a bass note a semitone from a stronger one is a slide or smear, not a second note: suppress it
    nb=np.maximum(np.roll(low,1,1),np.roll(low,-1,1))
    keep=np.where(low>=nb,1.0,np.clip((low/(nb+1e-9)-0.6)/0.4,0,1))
    R[:,0,:]=low*keep
    t['R']=np.round(R,1).tolist();t['beats']=v['beats'];t['tuning']=v['tuning'];t['tconf']=v['tconf']
    for L,ph in t['phrases'].items():
        for p in ph:
            seg=R[p['b0']*4:p['b1']*4]
            if len(seg)==0: continue
            c=np.clip(seg-np.median(seg,2,keepdims=True),0,None).sum((0,1))
            p['chroma']=[round(x,3) for x in c/(c.max()+1e-9)]
            pn=notes(c);p['scale']=scale(pn);p['chord']=chord(pn);cn=c/(c.max()+1e-9);sm=np.zeros(12,int);sm[[(N.index(p['scale'].split(' ')[0])+i)%12 for i in SC[p['scale'].split(' ',1)[1]]]]=1;p['mask']=np.maximum(sm,(cn>=.08).astype(int)).tolist()  # in the detected scale, or already sounding in this phrase
    print(t['title'][:16].ljust(16),'kick/rumble removed:',' '.join(f'{N[i]}{K[i]:.0f}' for i in np.argsort(-K)[:3]),'| scales:',sorted({p['scale'] for p in t['phrases']['auto4']},key=lambda s:-sum(q['scale']==s for q in t['phrases']['auto4']))[:3])
d.pop('pairs',None)
json.dump(d,open('/tmp/work/data9.json','w'),separators=(',',':'))
