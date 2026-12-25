"""python3 train.py tag c epochs lr0 'sets' [init]   sets: a-b,a-b:weight"""
import zipfile,sys,time,json,os,numpy as np,torch; sys.path.insert(0,'/home/user/w/own'); from net import *; import score; torch.set_num_threads(4)
W='/home/user/w/own/'; tag,c,ep,lr=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]); init=sys.argv[6] if len(sys.argv)>6 else None; N=384; B=8; MORE=eval(os.environ.get('MORE','()'))
def mapped(f):
    """the arrays of an uncompressed .npz, read from disk only where needed"""
    r=[]
    with zipfile.ZipFile(f) as z:
        for n in('X','ons','note'):
            i=z.getinfo(n+'.npy'); h=open(f,'rb'); h.seek(i.header_offset); b=h.read(30); h.seek(i.header_offset+30+int.from_bytes(b[26:28],'little')+int.from_bytes(b[28:30],'little')); v=np.lib.format.read_magic(h); sh,fo,dt=np.lib.format.read_array_header_1_0(h); r.append(np.memmap(f,dt,'r',h.tell(),sh,'F' if fo else 'C')); h.close()
    return tuple(r)
D=[];wt=[]
for s in sys.argv[5].split(','):
    r,w=(s.split(':')+['1'])[:2]; a,b=map(int,r.split('-'))
    for k in range(a,b+1):
        f=f'{W}x/syn{k:03d}.npz'
        if k in score.HOUSE or k in score.WIDE or 900<=k<=936 or 3160<=k<4000 or 4285<=k<5000 or not os.path.exists(f): continue
        D.append(mapped(f)); wt.append(D[-1][0].shape[2]*float(w))
P=np.array(wt)/sum(wt); FR=sum(d[0].shape[2] for d in D); steps=int(ep*FR/(B*N)); print(len(D),'tracks',round(FR/86.13/3600,2),'h',steps,'steps',flush=True); rg=np.random.default_rng(int(time.time()))
def one():
    X,o,n=D[rg.choice(len(D),p=P)]; T=X.shape[2]; i=int(rg.integers(-20,max(1,T-N+20))); a,b=max(0,i),min(T,i+N); x=np.zeros((3,348,N),np.float32); O=np.zeros((88,N),np.float32); M=O.copy(); x[:,:,a-i:b-i]=X[:,:,a:b]; O[:,a-i:b-i]=o[:,a:b]/255; M[:,a-i:b-i]=n[:,a:b]
    s=int(rg.integers(-6,7))
    if s: x=np.roll(x,3*s,1); O=np.roll(O,s,0); M=np.roll(M,s,0)
    if s>0: x[:,:3*s]=0;O[:s]=0;M[:s]=0
    if s<0: x[:,3*s:]=0;O[s:]=0;M[s:]=0
    d=int(rg.choice([-1,0,0,0,1])); x=np.roll(x,d,1)
    eq=np.interp(np.arange(348),np.linspace(0,347,8),rg.normal(0,rg.uniform(0,9),8))+rg.normal(0,6); x+=(eq[None,:,None]*(x>0)).astype(np.float32); return np.clip(x,0,255),O,M
def batch(): q=[one() for _ in range(B)]; return [torch.from_numpy(np.stack(v)) for v in zip(*q)]
from concurrent.futures import ThreadPoolExecutor
m=Listener(c,more=MORE).to(memory_format=torch.channels_last)
if init: print(m.load_state_dict(torch.load(W+init),strict=False))
avg={k:v.clone() for k,v in m.state_dict().items()}
dec=[p for n,p in m.named_parameters() if p.ndim==4 and n!='key']; oth=[p for n,p in m.named_parameters() if not(p.ndim==4 and n!='key')]
opt=torch.optim.AdamW([dict(params=dec,weight_decay=.01),dict(params=oth,weight_decay=0)],lr=lr); sch=torch.optim.lr_scheduler.OneCycleLR(opt,lr,total_steps=steps+1,pct_start=.08)
def nrm(x): return (x-110)/45
def loss(y,O,M):
    bo=F.binary_cross_entropy_with_logits(y[:,0],O,reduction='none')*(1+4*(O>.9)); bn=F.binary_cross_entropy_with_logits(y[:,1],M,reduction='none'); return bo.mean()*20,bn.mean()*4
@torch.no_grad()
def hear(k,m):
    X=np.load(f'{W}x/syn{k:03d}.npz')['X']; T=X.shape[2]; 
    with torch.autocast('cpu',dtype=torch.bfloat16): y=m(nrm(torch.from_numpy(X.astype(np.float32)))[None].to(memory_format=torch.channels_last))
    return y[0].float().sigmoid().numpy()
def check(s,sets):
    e=Listener(c,more=MORE).to(memory_format=torch.channels_last); e.load_state_dict(avg); e.eval(); score.report(f'{tag} {s}',lambda k:hear(k,e)[0].T,sets); torch.save(avg,f'{W}{tag}.pt')
if __name__=='__main__':
    t=time.time(); L=[]; ex=ThreadPoolExecutor(1); nx=ex.submit(batch); ev=max(200,steps//int(max(3,ep)))
    for s in range(1,steps+1):
        x,O,M=nx.result(); nx=ex.submit(batch); x=nrm(x).to(memory_format=torch.channels_last)
        with torch.autocast('cpu',dtype=torch.bfloat16): y=m(x)
        a,b=loss(y.float(),O,M); opt.zero_grad(); (a+b).backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); sch.step(); L.append((a.item(),b.item())); q=min(.998,1-1/(s+1)*5) if s>10 else 0
        with torch.no_grad():
            for k,v in m.state_dict().items(): avg[k].mul_(q).add_(v,alpha=1-q) if v.is_floating_point() else avg[k].copy_(v)
        if s%100==0: print(s,'loss',np.mean(L[-100:],0).round(3),round(time.time()-t),'s',flush=True)
        if s%ev==0 or s==steps: check(s,('DEV',) if s<steps else ('DEV','FINAL','HOUSE','WIDE'))
