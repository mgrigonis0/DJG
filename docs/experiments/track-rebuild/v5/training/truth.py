"""MIDI of the reference tracks as notes, and does it line up with the audio? python -I truth.py out.json"""
import sys,glob,os,json,numpy as np,mido,librosa,warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ProcessPoolExecutor
R='/home/user/w/ref/'
def notes(path):
    m=mido.MidiFile(path,clip=True); t=0; on={}; out=[]; names={}
    for e in m:                                   # merged in seconds, tempo changes followed
        t+=e.time
        if e.type=='note_on' and e.velocity>0: on.setdefault((e.channel,e.note),[]).append((t,e.velocity))
        elif e.type in('note_off','note_on') and on.get((e.channel,e.note)): a,v=on[e.channel,e.note].pop(0); out.append(dict(t=a,d=t-a,p=e.note,v=v,ch=e.channel))
    return sorted(out,key=lambda q:q['t'])
def check(N,y,sr=22050,hop=256):
    """best lag from onsets, then how well note names fit at every transposition"""
    T=len(y)//hop+1; S=np.abs(librosa.stft(y,n_fft=2048,hop_length=hop)); o=np.maximum(0,np.diff(np.log1p(100*S),axis=1,prepend=0)).mean(0); o=o-np.median(o); h=np.zeros(T)
    for q in N:
        i=int(q['t']*sr/hop)
        if i<T: h[i]+=1
    h=np.minimum(h,3); L=np.arange(-90,91); c=np.array([np.dot(np.roll(h,l),o) for l in L]); l=int(L[c.argmax()]); con=float((c.max()-np.median(c))/(c.std()+1e-9))
    C=librosa.feature.chroma_cqt(y=y,sr=sr,hop_length=1024); G=np.zeros_like(C)
    for q in N: a=int((q['t']+l*hop/sr)*sr/1024); b=max(a+1,int((q['t']+q['d'])*sr/1024)); G[q['p']%12,max(0,a):b]+=1
    n=min(C.shape[1],G.shape[1]); f=[float(np.corrcoef(np.roll(G,k,0)[:,:n].ravel(),C[:,:n].ravel())[0,1]) for k in range(12)]; return dict(lag_ms=round(l*hop/sr*1000),sharp=round(con,1),name_fit=round(f[0],2),best_shift=int(np.argmax(f)),best_fit=round(max(f),2))
def ms(d):
    n=os.path.basename(d); r=dict(id=n,mix=f'{d}/{n}.flac',stems={}); 
    for m in sorted(glob.glob(glob.escape(d)+'/*.mid')):
        a=m[:-4]+'.flac'; N=notes(m); s=os.path.basename(m)[len(n)+1:-4]
        c=check(N,librosa.load(a,sr=22050)[0]) if os.path.exists(a) and N else None; r['stems'][s]=dict(notes=N,check=c)
    r['nomidi']=[os.path.basename(a)[len(n)+1:-5] for a in glob.glob(glob.escape(d)+'/*.flac') if a!=r['mix'] and not os.path.exists(a[:-5]+'.mid')]
    return r
def kd(p):
    N=notes(p); y=librosa.load(p[:-4]+'.mp3',sr=22050)[0]; ch={}
    for q in N: ch.setdefault(q['ch'],[]).append(q)
    P=[q for q in N if q['ch']!=9]; m=mido.MidiFile(p); return dict(id=os.path.basename(p)[:-4],mix=p[:-4]+'.mp3',len=len(y)/22050,mid=m.length,ch={c:(len(v),min(q['p'] for q in v),max(q['p'] for q in v),len({q['p'] for q in v})) for c,v in ch.items()},names=[t.name for t in m.tracks],check=check(P,y))
if __name__=='__main__':
    with ProcessPoolExecutor(4) as x: A=list(x.map(ms,sorted(d for d in glob.glob(R+'ms/x/*') if os.path.isdir(d)))); B=list(x.map(kd,sorted(p for p in glob.glob(R+'dl/k*.mid') if os.path.exists(p[:-4]+'.mp3'))))
    json.dump(dict(ms=A,kd=B),open(sys.argv[1],'w'))
    for r in A:
        print(r['id'],'no midi:',r['nomidi'])
        for s,v in r['stems'].items(): print('    ',s,len(v['notes']),v['check'])
    for r in B: print(r['id'],round(r['len']),round(r['mid']),r['check'],r['ch'],r['names'][:12])
