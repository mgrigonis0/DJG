"""busiest 20 s stretches, from the file only: how many different things play, how many notes at once, how much it changes inside. Whole bars, spread over the track"""
import json,sys,numpy as np
def spots(f,n=3,sec=20):
    J=json.load(open(f)); g=J['grid'][0]; L=240/g['bpm']; nb=int(round(sec/L)); T=J['duration']; N=J['notes']; H=J['drums']['hits']; ids=[s['id'] for s in J['drums']['sounds']]; B=int((T-g['time'])/L); V=np.zeros((B,12+len(ids)+4))
    for q in N:
        b=int((q['time']-g['time'])/L+.02)
        if 0<=b<B and q['db']>-50: V[b,q['pitch']%12]+=min(q['held'],L)/L; V[b,12+len(ids)+min(3,max(0,(q['pitch']-36)//12))]+=1
    for t,s,_ in H:
        b=int((t-g['time'])/L+.02)
        if 0<=b<B: V[b,12+ids.index(s)]+=1
    Z=V/(np.percentile(V,95,0)+1e-9); Z=np.minimum(Z,1.5); full=Z.sum(1); ch=np.r_[0,abs(np.diff(Z,axis=0)).sum(1)]; S=np.array([full[i:i+nb].mean()+1.*ch[i+1:i+nb].mean()+1.5*abs(Z[i:i+nb//2].mean(0)-Z[i+nb//2:i+nb].mean(0)).sum() for i in range(B-nb)]); out=[]
    third=np.array_split(np.arange(len(S)),n)      # one from each third, so they are not the same passage
    for th in third: ok=[i for i in th if all(abs(i-o)>=nb+4 for o in out)]; out.append(max(ok,key=lambda i:S[i]))
    r=[]
    for i in sorted(out):
        a=g['time']+i*L; M=[q for q in N if a<=q['time']<a+nb*L]; r.append(dict(start=round(a,4),end=round(a+nb*L,4),notes=len(M),hits=sum(a<=h[0]<a+nb*L for h in H),drums=len({h[1] for h in H if a<=h[0]<a+nb*L}),names=len({q['pitch']%12 for q in M}),score=round(float(S[i]),2),med=round(float(np.median(S)),2)))
    return r
if __name__=='__main__':
    for f in sys.argv[1:]: print(f,*spots(f),sep='\n ')
