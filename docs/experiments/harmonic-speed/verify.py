import json,sys,numpy as np
from collections import defaultdict
sys.path.insert(0,'/tmp/opt');import fast8 as fast
m=json.load(open('/tmp/mockdata2.json'));ref=json.load(open('ref_fresh.json'))
TR={i:fast.Track(m['det'][i]) for i in ref['ids']}
res={}
for a in ref['ids']:
  for b in ref['ids']:
    if a!=b: res[(a,b)]=fast.pair_scores(TR[a],TR[b])
ds=[];dst=[];nan=0;cnt=0;R=defaultdict(dict);perg=defaultdict(lambda:[[],[]])
for a,b,g,i,j,s,st in ref['out']:
    S,ST=res[(a,b)][g];cnt+=1;d=abs(S[i,j]-s);ds.append(d);perg[g][0].append(d)
    v=ST[i,j]
    if np.isnan(v):nan+=1;continue
    d2=abs(int(np.floor(v+.5))-st);dst.append(d2);perg[g][1].append(d2)
    e=R[(a,b,g)].setdefault(j,[0,0]);e[0]=max(e[0],s);e[1]=max(e[1],st)
ds=np.array(ds);dst=np.array(dst)
print('cells',cnt,'nan',nan)
print('Normal: exact %.4f  off by 1: %d  max %d'%((ds==0).mean(),(ds==1).sum(),ds.max()))
print('Strict: exact %.4f  off by 1: %d  max %d'%((dst==0).mean(),(dst==1).sum(),dst.max()))
for g in (4,8,16,32): print(' grid',g,'cells',len(perg[g][0]),'Normal exact %.4f Strict exact %.4f'%(np.mean(np.array(perg[g][0])==0),np.mean(np.array(perg[g][1])==0)))
print('score range ref Normal',min(o[5] for o in ref['out']),max(o[5] for o in ref['out']),'Strict',min(o[6] for o in ref['out']),max(o[6] for o in ref['out']))
diff=[];sh=0
for a in ref['ids']:
  for b in ref['ids']:
    if a==b: continue
    h=fast.pair_harmony(TR[a],TR[b])
    for g in (4,8,16,32):
        v=np.array(list(R[(a,b,g)].values()));diff.append([abs(h[g][0]-v[:,0].mean()),abs(h[g][1]-v[:,1].mean())])
diff=np.array(diff)
print('Harmony averages (%d): Normal max diff %.3f mean %.4f | Strict max diff %.3f mean %.4f'%(len(diff),diff[:,0].max(),diff[:,0].mean(),diff[:,1].max(),diff[:,1].mean()))
