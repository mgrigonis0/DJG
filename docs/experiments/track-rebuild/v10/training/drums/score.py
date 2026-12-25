import json,os,numpy as np,scipy.ndimage as nd
W='/home/user/w/'; FPS=22050/256; CLS=('kick','snare','hat','open','tom','perc')
SONGS=[k for k in range(900,937) if len(json.load(open(f'{W}syn/syn{k}.truth.json'))['hits'])>10]; A,B=SONGS[::2],SONGS[1::2]
def hits(k): H=json.load(open(f'{W}syn/syn{k:03d}.truth.json'))['hits']; return [np.array(sorted({round(t,3) for t,n in H if n==c})) for c in CLS]
def peaks(o,h,gap=3):
    i=np.flatnonzero((o==nd.maximum_filter1d(o,2*gap+1))&(o>h)); return i/FPS
def groups(H): return dict(kick=H[0],snare=H[1],cymb=np.unique(np.r_[H[2],H[3]]),tom=H[4],perc=H[5],any=np.unique(np.concatenate(H)))
def table(get,S,th):
    """get(k) -> 6 x T; recall per kind, and what share of what is written has no such hit (for tom and perc: any hit there)"""
    N={}
    for k in S:
        O=get(k); H=hits(k); T=groups(H); T2=T; allh=T['any']; P={'kick':peaks(O[0],th),'snare':peaks(O[1],th),'cymb':peaks(np.maximum(O[2],O[3]),th),'tom':peaks(O[4],th),'perc':peaks(O[5],th)}; P['any']=np.unique(np.concatenate(list(P.values())))
        for c in P:
            n=N.setdefault(c,[0,0,0,0]); t,p=T2[c],P[c]; ref=allh if c in('tom','perc') else t; n[1]+=len(t); n[3]+=len(p)
            if len(p) and len(t): n[0]+=(abs(t[:,None]-p).min(1)<.04).sum()
            n[2]+=(abs(p[:,None]-ref).min(1)>.05).sum() if len(ref) and len(p) else len(p)
    return N
def show(tag,get,S,ths=(.3,.5,.7)):
    for th in ths: N=table(get,S,th); print(f'{tag:10}{th}',' '.join(f'{c} {100*a/max(1,b):.0f}/{100*e/max(1,w):.0f}' for c,(a,b,e,w) in N.items()),flush=True)
