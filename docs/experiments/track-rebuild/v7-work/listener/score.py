"""how many true note starts a listener finds and how many it invents, from its start output alone"""
import json,numpy as np,scipy.ndimage as nd; W='/home/user/w/'; FPS=22050/256
DEV=[901,902,908,909,903,907,914,915,920,923,913,924,930,931,934,900,917,916]; FINAL=[k for k in range(900,937) if k not in DEV]; HOUSE=list(range(24,32)); WIDE=list(range(272,288))
def truth(k):
    T=json.load(open(f'{W}syn/syn{k:03d}.truth.json'))['notes']; o=[]
    for q in sorted(T,key=lambda q:(q['pitch'],q['time'])):
        if not 21<=q['pitch']<=108 or o and o[-1][1]==q['pitch'] and q['time']-o[-1][0]<.045: continue
        o.append((q['time'],q['pitch'],q['held']))
    return np.array(sorted(o))
def peaks(O,lo=.1,gap=4):
    """O: T x 88 -> time, pitch, strength"""
    m=nd.maximum_filter1d(O,2*gap+1,axis=0); i,p=np.nonzero((O==m)&(O>lo)); return i/FPS,p+21,O[i,p]
def match(tt,tp,t,p,mod,tol=.05):
    """one to one, nearest first"""
    used=np.zeros(len(t),bool); hit=0; ok=np.zeros(len(tt),bool)
    for j in range(len(tt)):
        c=np.flatnonzero(~used&(abs(t-tt[j])<=tol)&((p-tp[j])%mod==0 if mod==12 else p==tp[j]))
        if len(c): u=c[abs(t[c]-tt[j]).argmin()]; used[u]=1; ok[j]=1
    return ok,used
def names(tt,tp):
    """the same name struck twice at one moment (octaves) counts once"""
    k=[];s=set()
    for i in np.argsort(tt):
        q=[(round(tt[i]*FPS/3)+d,int(tp[i]%12)) for d in(-1,0,1)]
        if not any(v in s for v in q): k.append(i)
        s.add(q[1])
    return np.array(k,int)
THS=np.array([.1,.15,.2,.25,.3,.35,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9])
def table(f,S):
    """f(k) -> T x 88 start strengths. per threshold and song: [true, written, right key, right name]"""
    R=np.zeros((len(S),len(THS),6))
    for a,k in enumerate(S):
        T=truth(k); t,p,s=peaks(f(k)); 
        for b,h in enumerate(THS):
            c=s>h; tt,tp=t[c],p[c]; ok,_=match(T[:,0],T[:,1],tt,tp,1); i=names(T[:,0],T[:,1]); j=names(tt,tp); o2,_=match(T[i,0],T[i,1],tt[j],tp[j],12) if len(j) else (np.zeros(len(i),bool),0); R[a,b]=[len(T),c.sum(),ok.sum(),len(i),len(j),o2.sum()]
    return R
def f1(R): r=R.sum(0); return 2*r[:,2]/(r[:,0]+r[:,1]+1e-9),2*r[:,5]/(r[:,3]+r[:,4]+1e-9)
def line(R,b): r=R.sum(0)[b]; return f'exact: found {100*r[2]/r[0]:.0f} false {100*(1-r[2]/max(1,r[1])):.0f} F {200*r[2]/(r[0]+r[1]):.1f} | name: found {100*r[5]/r[3]:.0f} false {100*(1-r[5]/max(1,r[4])):.0f} F {200*r[5]/(r[3]+r[4]):.1f}'
def report(nm,f,sets=('DEV','FINAL','HOUSE','WIDE')):
    b=None
    for s in sets:
        R=table(f,globals()[s]); u=f1(R); b=int(u[0].argmax()) if b is None else b; print(f'{nm:10}{s:6}th {THS[b]:.2f}',line(R,b),flush=True)
