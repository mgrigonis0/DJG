"""python3 drm/train.py tag steps lr [init]   learns only from generated tracks"""
import sys,os,time,json,zipfile,glob,numpy as np,torch; sys.path.insert(0,'/home/user/w/drm'); from net import *; import score; torch.set_num_threads(int(os.environ.get('TH','4')))
W='/home/user/w/'; tag,steps,lr=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); N=256; BS=16
def mapped(f):
    with zipfile.ZipFile(f) as z: i=z.getinfo('X.npy')
    h=open(f,'rb'); h.seek(i.header_offset); b=h.read(30); h.seek(i.header_offset+30+int.from_bytes(b[26:28],'little')+int.from_bytes(b[28:30],'little')); np.lib.format.read_magic(h); sh,fo,dt=np.lib.format.read_array_header_1_0(h); o=h.tell(); h.close(); return np.memmap(f,dt,'r',o,sh,'F' if fo else 'C')
def label(k,T):
    Y=np.zeros((len(CLS),T),np.float32)
    for c,t in enumerate(score.hits(k)):
        i=np.round(t*score.FPS).astype(int); i=i[(i>=0)&(i<T)]
        for d,v in((-1,.35),(1,.35),(0,1.)): j=np.clip(i+d,0,T-1); Y[c,j]=np.maximum(Y[c,j],v)
    return Y
MUSIC,FULL,DR=[],[],[]                      # music without drums, music with its own drums, drums alone
for f in sorted(glob.glob(W+'own/x/syn*.npz')):
    k=int(os.path.basename(f)[3:-4])
    if 900<=k<=936 or 3160<=k<4000 or 8100<=k or not os.path.exists(f'{W}syn/syn{k:03d}.truth.json'): continue
    X=mapped(f); Y=label(k,X.shape[2])
    if Y.any(): FULL+=[(X,Y)]*(6 if k>=8000 else 1)
    else: MUSIC.append(X)
for f in sorted(glob.glob(W+'drm/x/*h.npy')): DR.append((np.load(f.replace('h.npy','.npy'),mmap_mode='r'),np.load(f)))
LOW=[np.load(f,mmap_mode='r') for f in sorted(glob.glob(W+'drm/low/*.npy'))]
VAL=[k for k in range(8100,8120) if os.path.exists(f'{W}own/x/syn{k}.npz')]; r=np.random.default_rng(int(time.time())); print(len(MUSIC),'music',len(FULL),'with drums',len(DR),'drums alone',flush=True)
BAND=((0,110),(90,348),(230,348),(230,348),(36,200),(90,348))
def cut(X,Y=None):
    T=X.shape[2]; i=int(r.integers(0,max(1,T-N))); x=np.array(X[:,:,i:i+N],np.float32); q=N-x.shape[2]
    if q: x=np.pad(x,((0,0),(0,0),(0,q)))
    return x,i
def one():
    K=np.ones((6,N),np.float32); z=r.random()
    if z<.22: X,Y=FULL[r.integers(len(FULL))]; x,i=cut(X); y=Y[:,i:i+N]; y=np.pad(y,((0,0),(0,N-y.shape[1])))
    elif z<.27: x,_=cut(MUSIC[r.integers(len(MUSIC))]); y=np.zeros((6,N),np.float32)
    else:
        X,H=DR[r.integers(len(DR))]; d,i=cut(X); d=d*.45-100+r.uniform(-24,6); m,_=cut(MUSIC[r.integers(len(MUSIC))]); m=np.roll(m,int(r.integers(-6,7)),1)*.4-80
        if r.random()<.05: m-=100
        if r.random()<.5: l,_=cut(LOW[r.integers(len(LOW))]); m=10*np.log10(10**(m/10)+10**((np.roll(l,int(r.integers(-6,7)),1)*.45-100+r.uniform(-16,4))/10))
        x=10*np.log10(10**(d/10)+10**(m/10)+1e-12); y=np.zeros((6,N),np.float32)
        for t,c in H[(H[:,0]*score.FPS>=i)&(H[:,0]*score.FPS<i+N-1)]:
            j=int(round(t*score.FPS))-i; c=int(c); a,b=BAND[c]; e=min(N,j+4); over=(d[1:,a:b,max(0,j):e]-m[1:,a:b,max(0,j):e]).max() if e>max(0,j) else -99
            for q,v in((-1,.35),(1,.35),(0,1.)):
                if 0<=j+q<N: y[c,j+q]=max(y[c,j+q],v)
            if over<0: K[c,max(0,j-2):j+3]=0             # cannot be heard under the music: neither right nor wrong
        x=np.clip((x-np.percentile(x[1].max(0),99)+80)/.4,0,255)
    s=int(r.integers(-4,5)); x=np.roll(x,s,1); eq=np.interp(np.arange(348),np.linspace(0,347,8),r.normal(0,r.uniform(0,10),8))+r.normal(0,8); x+=(eq[None,:,None]*(x>0)).astype(np.float32); return np.clip(x,0,255),y.astype(np.float32),K
nrm=lambda x:(x-110)/45
m=Drums()
if len(sys.argv)>4: m.load_state_dict(torch.load(W+'drm/'+sys.argv[4]))
print(sum(p.numel() for p in m.parameters()),'weights'); avg={k:v.clone() for k,v in m.state_dict().items()}; opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps+1,pct_start=.1); cw=torch.tensor([1,1.3,1,1,2.5,1.5])[None,:,None]
def check(s):
    q=Drums(); q.load_state_dict(avg); q.eval(); torch.save(avg,W+f'drm/{tag}.pt'); C={}
    def get(k):
        if k not in C:
            with torch.no_grad(): C[k]=q(nrm(torch.from_numpy(np.array(mapped(f'{W}own/x/syn{k:03d}.npz'),np.float32))[None]))[0].sigmoid().numpy()
        return C[k]
    score.show(f'{s} made',get,VAL,(.5,)); score.show(f'{s} songsA',get,score.A,(.3,.5,.7))
    if s>=steps: score.show(f'{s} songsB',get,score.B,(.3,.5,.7))
from concurrent.futures import ThreadPoolExecutor; EX=ThreadPoolExecutor(1); t0=time.time(); L=[]
for s in range(1,steps+1):
    b=list(EX.map(lambda _:one(),range(BS))); x,y,kp=[torch.from_numpy(np.stack(v)) for v in zip(*b)]
    with torch.autocast('cpu',torch.bfloat16): o=m(nrm(x))
    l=(F.binary_cross_entropy_with_logits(o.float(),y,reduction='none')*(1+3*(y>.9))*cw*kp).mean()*20; opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.); opt.step(); sch.step(); L.append(l.item()); d=min(.998,s/(s+20))
    with torch.no_grad():
        for k,v in m.state_dict().items(): avg[k].mul_(d).add_(v,alpha=1-d)
    if s%100==0: print(s,'loss',round(np.mean(L[-100:]),3),round(time.time()-t0),'s',flush=True)
    if s%500==0 or s==steps: check(s)
