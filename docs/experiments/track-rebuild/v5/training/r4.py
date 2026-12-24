import sys; sys.path.insert(0,'/home/user/w/v5')
from learn2 import *; import pickle,time
S2=[f'syn{k:03d}' for k in range(32,96)]; ex=lambda n:list(G(n)['names'])
def go(nm,S,k): t=time.time(); ms=train2(S,**k); pickle.dump(ms,open(f'/home/user/w/v5/m_{nm}.pk','wb')); print(nm,round(time.time()-t),'s',flush=True); trio(nm,ms); return ms
if __name__=='__main__': go('r4',ALL,dict(folds=3)); go('r4big',ALL+S2,dict(folds=3,it=500,it2=400,leaf=24))
