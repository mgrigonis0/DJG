"""per bar: note names that really sound (share of the bar's held time), and whether the file has them at all in that bar"""
import json,sys,numpy as np; sys.path.insert(0,'own'); import score
R=[];wr=[0,0,0.,0.];bars=0;badbar=0;extra=0;bassmiss=[0,0];songs={}
def chroma(t,h,p,a,b):
    c=np.zeros(12); d=np.minimum(t+h,b)-np.maximum(t,a)
    np.add.at(c,p.astype(int)%12,np.maximum(d,0)); return c
for only in(None,True):
  R=[];bars=badbar=extra=0;wr=[0.,0.];bm=[0,0];S={}
  for k in range(900,937):
    T=score.truth(k); J=json.load(open(f'v5/out/E3_syn{k}.json')); N=[q for q in J['notes'] if not only or q['sure']]
    if not N: continue
    t=np.array([q['time'] for q in N]);h=np.array([q['held'] for q in N]);p=np.array([q['pitch'] for q in N]); g=J['grid'][0]; L=240/g['bpm']; a=g['time']%L-L; end=T[:,0].max(); sb=[0,0]
    while a+L<=end+.01:
        c=chroma(T[:,0],T[:,2],T[:,1],a,a+L); d=chroma(t,h,p,a,a+L); a+=L
        if c.sum()<.5: continue
        bars+=1; s=c/c.sum(); e=d/max(d.sum(),1e-9); miss=(d<=.03)
        R+=[(x,m) for x,m in zip(s,miss) if x>0]; big=(s>=.15)&miss; badbar+=big.any(); inv=(c<=0)&(e>=.1); extra+=inv.any(); wr[0]+=d[c<=0].sum(); wr[1]+=d.sum(); sb[0]+=1; sb[1]+=big.any()
        on=(T[:,0]<a)&(T[:,0]+T[:,2]>a-L)
        if on.any(): b=T[on]; lo=b[b[:,1].argmin()]; 
        if on.any() and lo[1]<52: bm[0]+=1; bm[1]+=miss[int(lo[1])%12]
    S[k]=sb
  R=np.array(R); print('sure only' if only else 'all notes','bars',bars)
  for lo,hi in((0,.05),(.05,.15),(.15,.3),(.3,1.01)): g=(R[:,0]>=lo)&(R[:,0]<hi); print(f'  name fills {lo}-{hi} of the bar: {g.sum()} cases, missing from the file {100*R[g,1].mean():.1f}%')
  print('  bars with a prominent name missing',round(100*badbar/bars,1),'% | bars with an invented name of 10%+',round(100*extra/bars,1),'% | share of written time on names not in the bar',round(100*wr[0]/wr[1],1),'% | bars whose lowest bass name is missing',round(100*bm[1]/bm[0],1),'%')
  print('  songs with most bad bars',sorted(((round(b/a,2),k) for k,(a,b) in S.items()),reverse=True)[:6],'songs with none',sum(b==0 for a,b in S.values()))
