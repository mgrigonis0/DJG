import pickle,numpy as np,cons
from score import lab,hold,G,S
allk=list(cons.auto)+[c[0] for c in cons.chk]
R={}
for k in allk:
    g=pickle.load(open(f'{S}/{k}.pkl','rb')); X,pf,ps,v=pickle.load(open(f'{S}_ev/{k}.pkl','rb'))
    q=lambda p:(lambda a:a/max(a.sum(),.15))(np.array([p[i::4].mean() for i in range(4)]))
    d=lambda p:(lambda a:a/max(a.sum(),3))(cons.dom(p)[0])
    R[k]=dict(slice=np.array(g['net']),s=q(ps),f=q(pf),sd=d(ps),fd=d(pf),sec=np.array(g['sections']),snd=np.array(g['sound']))
for n in ['slice','s','f','sd','fd']:
  for ws,wt in [(.8,.45),(1,.6),(.5,.5)]:
    e=[k for k,(b,s,c) in lab.items() if s and np.argmax(R[k][n]+ws*R[k]['sec']+wt*R[k]['snd'])!=b]
    print(n,ws,wt,len(e),e)
# independent check: sound start on a beat, versus the rest
for n in ['slice','s','f']:
  K=[k for k in allk if R[k]['snd'].max()>=.75]
  a=[(k,int(np.argmax(R[k][n]+.8*R[k]['sec']))-int(R[k]['snd'].argmax())) for k in K]
  d=np.array([x[1]%4 for x in a]); print(n,'start on a beat:',len(K),'offset of 1 from it',np.bincount(d,minlength=4))
  if n=='s': print([x for x in a if x[1]%4])
print(len(allk))
sm=[k for k in allk if k not in lab]; print('unlabelled',len(sm))
for k in sm: print(k,'one',pickle.load(open(f'{S}/{k}.pkl','rb'))['one'], *[R[k][n].round(2).tolist() for n in ('slice','s','f','sec','snd')], np.argmax(R[k]['slice']+.8*R[k]['sec']+.45*R[k]['snd']),np.argmax(R[k]['f']+.8*R[k]['sec']+.45*R[k]['snd']))
