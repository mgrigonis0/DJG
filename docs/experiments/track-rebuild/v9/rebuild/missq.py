import json,sys,numpy as np; sys.path.insert(0,'own'); import score
F=dict(found=[],missed=[]); mom=[0,0]; pcs=[]
for k in range(900,937):
    T=score.truth(k); N=json.load(open(f'v5/out/E3_syn{k}.json'))['notes']; t=np.array([q['time'] for q in N]); p=np.array([q['pitch'] for q in N]); h=np.array([q['held'] for q in N]); X=np.load(f'own/x/syn{k}.npz')['X'][1]*.4
    for a in T:
        ok=((abs(t-a[0])<.06)&((p-a[1])%12==0)).any(); f=int(round(a[0]*score.FPS)); 
        if f+6>=X.shape[1]: continue
        c=int(3*(a[1]-21)+13); W=X[:,f+1:f+6].mean(1); lv=W[max(0,c-1):c+2].max()-W.max()
        same=(abs(T[:,0]-a[0])<.03); lvn=[W[max(0,int(3*(b-21)+13)-1):int(3*(b-21)+13)+2].max() for b in T[same,1]]; loudest=W[max(0,c-1):c+2].max()>=max(lvn)-.01
        rep=((T[:,1]==a[1])&(T[:,0]<a[0]-.03)&(T[:,0]>a[0]-.35)).any(); covered=((t<a[0]+.06)&(t+h>a[0]+.02)&((p-a[1])%12==0)).any(); F['found' if ok else 'missed'].append((lv,loudest and same.sum()>1,same.sum()==1,rep,covered,same.sum()>=3,a[1]<48))
    u=np.sort(T[:,0]); u=u[np.r_[True,np.diff(u)>.04]]; mom[0]+=len(u); mom[1]+=sum((abs(t-x)<.06).any() for x in u)
for n,v in F.items(): v=np.array(v,float); print(n,len(v),'median level under loudest band dB',np.median(v[:,0]).round(1),'| within 10 dB',(v[:,0]>-10).mean().round(2),'| loudest of its chord',v[:,1].mean().round(2),'| alone',v[:,2].mean().round(2),'| quick repeat',v[:,3].mean().round(2),'| that note name already written as sounding',v[:,4].mean().round(2),'| 3+ at once',v[:,5].mean().round(2),'| bass',v[:,6].mean().round(2))
print('moments where notes start',mom,mom[1]/mom[0])
