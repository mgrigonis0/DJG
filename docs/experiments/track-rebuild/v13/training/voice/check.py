"""how the voice listener does on sound it never learnt from: held-out languages over held-out generated tracks, real songs without a voice, a real CC0 song whose singer we have alone, and a real CC0 vocal over the real songs"""
import sys,os,glob,numpy as np,torch; sys.path.insert(0,'/home/user/w/voc'); import train; from net import *
W='/home/user/w/'; C={}; N0=train.N
def pic(f):
    q=W+f'voc/real/{f}.npy'
    if not os.path.exists(q):
        sys.path.insert(0,W+'v10'); import librosa; from listener import WINDOWS,BANDS,HOP
        y,_=librosa.load(W+f'voc/real/{f}.mp3',sr=22050); X=np.stack([10*np.log10(B@(abs(librosa.stft(y,n_fft=n,hop_length=HOP))**2/(n*n/4*.375))+1e-12) for n,B in zip(WINDOWS,BANDS)]); np.save(q,X.astype(np.float32)); e=librosa.feature.rms(y=y,frame_length=2048,hop_length=HOP)[0]; np.save(q[:-4]+'_on.npy',e>max(.01 if f=='profit' else .006,0))
    return np.load(q),np.load(q[:-4]+'_on.npy')
def both(q,x):
    """in pieces with context, or it takes too much memory"""
    A,B=[],[]; T=x.shape[-1]
    for i in range(0,T,1024):
        a=max(0,i-256); b=min(T,i+1280)
        with torch.no_grad(): u,v=q(train.nrm(torch.from_numpy(x[None,...,a:b].astype(np.float32))))
        m=min(1024,T-i)//2; A.append(u[0,(i-a)//2:(i-a)//2+m]); B.append(v[0,:,(i-a)//2:(i-a)//2+m])
    return torch.cat(A).sigmoid().numpy(),torch.cat(B,1).sigmoid().numpy()
def run(q,x): return both(q,x)[0]
def pitched(q,s=''):
    """held-out voices over held-out music: is the strongest key the one that is sung"""
    n=g=o=0
    for (x,y,K),p in zip(sets()['made'],C['pitch']):
        a,b=both(q,x); k=b.argmax(0)+21; h=np.isfinite(p[0])&(K>0)&(a>.7); d=np.nanmin(abs(np.where(np.isfinite(p),p,999)-k),0); u=b.max(0)>.5; n+=h.sum(); g+=(h&u).sum(); o+=(h&u&(d<.8)).sum()
    print('  ',s,f'pitch given for {100*g/max(1,n):.0f}% of the voiced moments, right in {100*o/max(1,g):.0f}% of them',flush=True)
def sets():
    if C: return C
    C['made']=[]; C['pitch']=[]; V=sorted(glob.glob(W+'voc/x/5*.npz')); r=np.random.default_rng(1); M=[k for k in range(8100,8120) if os.path.exists(f'{W}own/x/syn{k}.npz')]
    for i,f in enumerate(V[:24]):
        X=np.array(train.mapped(f),np.float32)*.45-100; Y=np.load(f)['Y']; m=np.array(train.mapped(f'{W}own/x/syn{M[i%len(M)]}.npz')[:,:,:X.shape[2]],np.float32)*.4-80; T=min(X.shape[2],m.shape[2])//512*512; train.N=T; x,y,K=train.mixed(X[...,:T]+r.uniform(-14,2),Y[:T],m[...,:T]); C['made'].append((train.scale(x).round().astype(np.uint8),y,K)); C['pitch'].append(np.load(f.replace('/x/','/pi/').replace('npz','npy'))[:,:T:2])
    train.N=N0; C['songs']=[]; C['real voice in songs']=[]; p,on=pic('profit'); ref=np.percentile(p[1].max(0),95)
    for k in range(900,937):
        X=np.array(train.mapped(f'{W}own/x/syn{k}.npz'),np.float32); T=min(X.shape[2],2584*2)//2*2; X=X[...,:T]; C['songs'].append((X.astype(np.uint8),np.zeros(T//2),np.ones(T//2)))
        if k%3==0: a=(k*137)%1500; t=min(T,p.shape[2]-a,2584)//2*2; train.N=t; d=p[...,a:a+t]-ref+(-3,-8,-13)[k//3%3]; x,y,K=train.mixed(d,on[a:a+t],X[...,:t]*.4-80); C['real voice in songs'].append((train.scale(x).round().astype(np.uint8),y,K)); train.N=N0
    x,_=pic('mix'); _,on=pic('female'); T=min(x.shape[2],len(on))//2*2; e=np.convolve(on[:T].astype(float),np.ones(9)/9,'same'); C['Into The Light']=[(train.scale(x[...,:T]).round().astype(np.uint8),on[:T:2].astype(float),((e<.05)|(e>.95))[::2])]
    return C
def show(q,s=''):
    for n,L in sets().items():
        if n=='pitch': continue
        P=np.concatenate([run(q,x) for x,_,_ in L]); Y=np.concatenate([y for _,y,_ in L]); K=np.concatenate([k for *_,k in L])>0; o=[]
        for b in(.5,.7,.9): a=P>b; o.append(f'{b}: found {100*(a&(Y>0)&K).sum()/max(1,((Y>0)&K).sum()):.0f}% wrong {100*(a&(Y==0)&K).sum()/max(1,((Y==0)&K).sum()):.1f}%')
        print('  ',s,n.ljust(20),' | '.join(o),flush=True)

    pitched(q,s)
if __name__=='__main__':
    q=Voice(); q.load_state_dict(torch.load(W+f'voc/{sys.argv[1]}.pt')); show(q.eval())
