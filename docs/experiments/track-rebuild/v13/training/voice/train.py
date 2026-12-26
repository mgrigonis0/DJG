"""python3 voc/train.py tag steps lr [init]   learns only from our own generated tracks and CC0 speech turned into singing"""
import sys,os,time,zipfile,glob,numpy as np,torch; from scipy.signal import lfilter; from scipy.ndimage import uniform_filter1d; sys.path.insert(0,'/home/user/w/voc'); from net import *; torch.set_num_threads(int(os.environ.get('TH','4')))
W='/home/user/w/'; N=384; BS=8
def mapped(f):
    with zipfile.ZipFile(f) as z: i=z.getinfo('X.npy')
    h=open(f,'rb'); h.seek(i.header_offset); b=h.read(30); h.seek(i.header_offset+30+int.from_bytes(b[26:28],'little')+int.from_bytes(b[28:30],'little')); np.lib.format.read_magic(h); sh,fo,dt=np.lib.format.read_array_header_1_0(h); o=h.tell(); h.close(); return np.memmap(f,dt,'r',o,sh,'F' if fo else 'C')
r=np.random.default_rng(int(time.time()))
def cut(X):
    T=X.shape[2]; i=int(r.integers(0,max(1,T-N))); x=np.array(X[:,:,i:i+N],np.float32); q=N-x.shape[2]
    return (np.pad(x,((0,0),(0,0),(0,q))) if q else x),i
def add(*a): return 10*np.log10(sum(10**(x/10) for x in a)+1e-12)
def mixed(d,on,m):
    """the voice d over the music m (dB): the picture, the answer at half the frame rate, and where the answer counts"""
    over=((d[1,40:320]>m[1,40:320])&(d[1,40:320]>d[1].max()-45)).sum(0).astype(np.float32); over=np.convolve(over,np.ones(17)/17,'same'); on=np.pad(on,(0,N-len(on))).astype(np.float32); keep=np.where((on>0)&(over<10),0,1.); e=np.convolve(on,np.ones(9)/9,'same'); keep[(e>.05)&(e<.95)]=0; keep[(on==0)&(over>=10)]=0      # the room still sounds after the singer stopped: neither right nor wrong
    return add(d,m),on[::2],keep[::2]
def keys(p):
    """which of the 88 keys the voices are on, 1 at the key itself, less towards the next"""
    y=np.zeros((88,p.shape[1]),np.float32)
    for q in p: d=1-abs(np.arange(88)[:,None]+21-q[None]); y=np.maximum(y,np.where(np.isfinite(d),d,0).clip(0))
    return y
def fits(m,d,lo=-9,hi=16):
    """the shift, in thirds of a key, that puts d in tune with the music m: singers sing in the key of the song, and what they sing hides among its tones"""
    def g(x):
        a=x[0,40:300].reshape(260,-1,48).max(2); a=np.maximum(a,x[0].max()-50); a=a-uniform_filter1d(a,25,axis=0); return a.clip(0)/np.sqrt(uniform_filter1d(a*a,37,axis=0)+9)      # how far each tone stands out from its surroundings, whatever its level
    M=g(m); V=g(d); D=np.pad(V,((20,20),(0,0))); c=[(M*D[20-u:280-u]).sum()/np.sqrt((D[20-u:280-u]**2).sum()+1) for u in range(lo,hi)]; return lo+int(np.argmax(c))
def room(x):
    """a room or a long echo, made on the picture itself: every band dies away, the high ones sooner"""
    p=10**(x/10); a=10**(-6/(np.exp(r.uniform(np.log(.4),np.log(5)))*np.linspace(1.2,.4,12)*86.13)); w=np.concatenate([lfilter([1-c],[1,-c],q,axis=-1) for q,c in zip(np.array_split(p,12,1),a)],1); return 10*np.log10(p*10**(r.uniform(-12,0)/10)+w*10**(r.uniform(-6,8)/10)+1e-12).astype(np.float32)
def thick(x,p):
    """the same singer several times, a little apart, sometimes also in harmony"""
    n=int(r.integers(1,4)); y=10**(x/10); P=[p]
    for _ in range(n):
        h=int(r.choice([0,0,0,9,12,15,21,36,-15,-36])); g=10**(r.uniform(-9,0)/10); y=y+g*10**(np.roll(np.roll(x,h+int(r.integers(-1,2)),1),int(r.integers(-3,4)),2)/10)
        if h and g>.3: P.append(p+h/3)
    return 10*np.log10(y+1e-12).astype(np.float32),np.concatenate(P)
def hazy(x):
    """hiss between the tones that comes and goes with the sound. Voices and instruments both get it, so that it says nothing"""
    p=10**(x/10); return 10*np.log10(p+uniform_filter1d(p,int(r.integers(15,60)),axis=1)*10**(r.uniform(-30,-6)/10)+1e-12).astype(np.float32)
def dense(m,d=None):
    """fills the music with a steady bed of sound, as reverbs, pads and mastering do in finished songs: small traces of a voice drown in it"""
    b=np.percentile(m if d is None else add(m,d),90,axis=2); b=np.maximum(uniform_filter1d(b,31,axis=1),b.max()-60)+np.interp(np.arange(348),np.linspace(0,347,7),r.normal(0,4,7))[None]; w=np.interp(np.arange(N),np.linspace(0,N-1,9),r.normal(0,2.5,9)); n=10*np.log10(r.gamma(2.,.5,(3,348,N))+1e-3); return add(m,b[...,None]+w[None,None]+n+r.uniform(-34,-8)).astype(np.float32)
def colour(x): return x+(np.interp(np.arange(348),np.linspace(0,347,7),r.normal(0,r.uniform(0,9),7))+np.linspace(0,1,348)*r.uniform(-6,14))[None,:,None].astype(np.float32)
nrm=lambda x:(x-110)/45
def scale(x): return np.clip((x-np.percentile(x[1].max(0),99)+80)/.4,0,255)
def main():
    tag,steps,lr=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); MUSIC=[]
    for f in sorted(glob.glob(W+'own/x/syn*.npz')):
        k=int(os.path.basename(f)[3:-4])
        if 900<=k<=936 or 3160<=k<4000 or 8100<=k or not os.path.exists(f'{W}syn/syn{k:03d}.truth.json'): continue
        MUSIC.append(f)
    DR=[f.replace('h.npy','.npy') for f in glob.glob(W+'drm/x/*h.npy')]
    def some(L,gb):
        """as many files as fit, in memory: the disk is far too slow to read cuts from"""
        o=[]; n=0
        for i in r.permutation(len(L)):
            x=np.load(L[i]); x=x['X'] if L[i].endswith('npz') else x; o.append(x); n+=x.nbytes
            if n>gb*1e9: break
        return o
    MUSIC=some(MUSIC,2.8); DR=some(DR,1.3); print('loaded',flush=True); LEAD=[np.load(f) for f in sorted(glob.glob(W+'voc/lead/*.npy'))]
    VO=[]
    for f in sorted(glob.glob(W+'voc/x/*.npz')):
        p=f.replace('/x/','/pi/').replace('npz','npy')
        if int(os.path.basename(f)[:-4])<5000 and os.path.exists(p): z=np.load(f); VO.append((z['X'],z['Y'],np.load(p)))
    print(len(MUSIC),'music',len(DR),'drums',len(LEAD),'leads',len(VO),'voices',flush=True); pick=lambda L:L[r.integers(len(L))]
    def one():
        quiet=np.full((3,348,N),-120,np.float32); z=r.random(); m=quiet if z<.06 else np.roll(cut(pick(MUSIC))[0],int(r.integers(-6,7)),1)*.4-80
        if z>.06 and r.random()<.35: m=add(m,cut(pick(DR))[0]*.45-100+r.uniform(-20,4))
        voice=r.random()<.6
        if r.random()<(.45 if voice else .65):
            d=cut(pick(LEAD))[0]; d=np.roll(d,fits(m,d*.45-100) if z>.06 and r.random()<.6 else int(r.integers(-9,10)),1)*.45-100
            if r.random()<.25: d,_=thick(d,np.zeros((1,1)))
            if r.random()<.4: d=hazy(d)
            if r.random()<.4: d=colour(d)
            if r.random()<.4: d=room(d)
            m=add(m,d-np.percentile(d[1].max(0),99)+r.uniform(-20,6))
        if z>.06 and r.random()<.1: m=room(m)
        if z>.06 and r.random()<.15: m=hazy(m)
        if voice:
            X,Y,P=pick(VO); w=r.uniform(.6,1.6) if r.random()<.4 else 1.; i=int(r.integers(0,max(1,X.shape[2]-int(N*w)-1))); j=np.minimum(i+(np.arange(N)*w).astype(int),X.shape[2]-1); d=X[:,:,j].astype(np.float32); Y=Y[j]; P=P[:,j]
            u=fits(m,d*.45-100) if z>.06 and r.random()<.7 else int(r.integers(-6,16)); d=np.roll(d,u,1)*.45-100; p=P[:,::2]+u/3; i=0
            if r.random()<.35: d,p=thick(d,p)
            if r.random()<.25: d=hazy(d)
            if r.random()<.6: d=colour(d)
            if r.random()<.45: d=room(d)
            d=d-np.percentile(d[1].max(0),99)+r.uniform(-20,6)
            if r.random()<.6: m=dense(m,d)
            x,y,K=mixed(d,Y[i:i+N],m); k=np.zeros((88,N//2),np.float32); k[:,:p.shape[1]]=keys(p)
        else:
            if r.random()<.6: m=dense(m)
            x,y,K,k=m,np.zeros(N//2),np.ones(N//2),np.zeros((88,N//2),np.float32)
        if r.random()<.6:
            g=int(r.integers(-3,8)); x=np.roll(x,3*g,1); k=np.roll(k,g,0)
            if g>0: x[:,:3*g]=-120; k[:g]=0
            if g<0: x[:,3*g:]=-120; k[g:]=0
        x=scale(x); eq=np.interp(np.arange(348),np.linspace(0,347,8),r.normal(0,r.uniform(0,10),8))+r.normal(0,8); x+=(eq[None,:,None]*(x>0)).astype(np.float32); return np.clip(x,0,255).astype(np.float32),y.astype(np.float32),K.astype(np.float32),k
    m=fresh()
    if len(sys.argv)>4: m.load_state_dict(torch.load(W+'voc/'+sys.argv[4]))
    m.L.eval(); m=m.to(memory_format=torch.channels_last)
    print(sum(p.numel() for p in m.parameters()),'weights'); avg={k:v.clone() for k,v in m.state_dict().items()}; body=set(m.L.parameters()); opt=torch.optim.AdamW([dict(params=[p for p in m.parameters() if p not in body]),dict(params=list(body))],lr=lr,weight_decay=.01); sch=torch.optim.lr_scheduler.OneCycleLR(opt,[lr,lr/5],total_steps=steps+1,pct_start=.03 if len(sys.argv)>4 else .1,final_div_factor=.5)
    from concurrent.futures import ThreadPoolExecutor; EX=ThreadPoolExecutor(1); t0=time.time(); L=[]; L2=[]; import check
    for s in range(1,steps+1):
        b=list(EX.map(lambda _:one(),range(BS))); x,y,kp,ky=[torch.from_numpy(np.stack(v)) for v in zip(*b)]
        with torch.autocast('cpu',torch.bfloat16): o,p=m(nrm(x).to(memory_format=torch.channels_last))
        l=(F.binary_cross_entropy_with_logits(o.float(),y,reduction='none')*kp).mean(); lp=(F.binary_cross_entropy_with_logits(p.float(),ky,reduction='none')*(1+4*ky)*kp[:,None]).mean()*20; L2.append(lp.item()); l=l+lp*.5; opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.); opt.step(); sch.step(); L.append(l.item()-lp.item()*.5); d=min(.998,s/(s+20))
        with torch.no_grad():
            for k,v in m.state_dict().items(): (avg[k].mul_(d).add_(v,alpha=1-d) if v.is_floating_point() else avg[k].copy_(v))
        if s%100==0: print(s,'loss',round(np.mean(L[-100:]),3),'pitch',round(np.mean(L2[-100:]),3),round(time.time()-t0),'s',flush=True)
        if (s%500==0) or s==steps: torch.save(avg,W+f'voc/{tag}.pt'); torch.save(avg,W+f'voc/{tag}_{s}.pt'); q=Voice(); q.load_state_dict(avg); check.show(q.eval(),s)
if __name__=='__main__': main()
