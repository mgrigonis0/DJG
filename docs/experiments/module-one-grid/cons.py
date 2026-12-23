"""consensus labels: which beat (0-3, from the grid's beat 0) is the 1; auto when independent sources agree, else to check by eye"""
import glob,os,pickle,hashlib,numpy as np,pandas as pd,sys
S=sys.argv[1] if len(sys.argv)>1 else '../data/s2'; sel=pd.read_pickle('/home/user/data/sel.pkl')
seen=set(); auto={};chk=[];nogrid=[]
def dom(p,w=32):
    n=len(p); ix=np.arange(n)%4; c=np.zeros(4); m=0
    for a in range(0,n-w//2,w):
        v=np.array([p[a:a+w][ix[a:a+w]==q].mean() for q in range(4)]); o=np.sort(v)
        if o[-1]>.2 and o[-1]-o[-2]>.15: c[v.argmax()]+=1
        m+=1
    return c,m
for f in sorted(glob.glob(S+'/*.pkl')):
    k=os.path.basename(f)[:-4]
    if k[0]=='x' and sel.dup[int(k[1:])]: continue
    h=hashlib.md5(open(f'../data/feat/{k}.y.npy','rb').read()).hexdigest()
    if h in seen: continue
    seen.add(h); g=pickle.load(open(f,'rb'))
    if g is None: nogrid.append((k,0)); continue
    o,w=g['offsets'],g['weights']; cov=np.mean((np.abs(o)<.006)&(w>.08)) if len(o) else 0
    if cov<.4: nogrid.append((k,round(float(cov),2),round(g['bpm'],2),round(g['fit'],2))); continue
    X,pf,ps,_=pickle.load(open(f'{S}_ev/{k}.pkl','rb')); B,m=dom(pf); s,_=dom(ps); sec=np.array(g['sections']); snd=np.array(g['sound']); b=int(B.argmax())
    share=B[b]/max(1,B.sum()); 
    ag=(snd[b]>=.5)+(sec.argmax()==b and sec[b]>np.sort(sec)[-2]*1.3)
    if B.sum()>=.6*m and share>=.85 and ag>=1 and not (snd.max()>=.5 and snd.argmax()!=b): auto[k]=b
    else: chk.append((k,g['one'],[int(v) for v in B],[int(v) for v in s],g['sections'],g['sound']))
if __name__=='__main__':
    print('auto',len(auto),'check',len(chk),'nogrid',len(nogrid)); print('module vs auto wrong:',[k for k in auto if pickle.load(open(f'{S}/{k}.pkl','rb'))['one']!=auto[k]])
    for c in chk: print(*c)
    print(nogrid)
