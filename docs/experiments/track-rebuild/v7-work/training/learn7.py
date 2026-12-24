"""the step that throws out doubtful notes, learned on generated tracks our listener never heard: learn7.py name it it2 leaf"""
import sys,os; sys.path.insert(0,'/home/user/w/v5'); sys.path.append('/home/user/w/v7'); sys.path.insert(0,'/home/user/w/own')
import learn,learn2,numpy as np,pickle,score,time; C='/home/user/w/v7/c/'
import functools
@functools.lru_cache(None)
def G(n): return dict(np.load(f'{C}feat_{n}.npz'))
ib=lambda n:float(np.load(f'{C}{n}.npz')['ib'])
learn.G=learn2.G=G; learn2.ib=ib
from pick import pick; import vs
have=lambda R:[f'syn{k:03d}' for k in R if os.path.exists(f'{C}feat_syn{k:03d}.npz')]
def test(ms,S,ths=((.3,.4),(.45,.6),(.5,.6),(.6,.7),(.7,.8)),nm=''):
    Q={n:learn2.apply2(ms,n)[1] for n in S}
    for a,b in ths:
        r=0
        for n in S: d=G(n); k=pick(d['t'],d['p'],Q[n],a,b,bass=a); r=r+vs.st(score.truth(int(n[3:])),d['t'][k],d['p'][k])
        vs.sh(f'{nm} {a}/{b}',r)
if __name__=='__main__':
    TR=have(list(range(3000,3200))+list(range(272,288))); V=have(score.DEV); print(len(TR),'tracks to learn from',len(V),'to check',flush=True); t=time.time(); a=sys.argv
    ms=learn2.train2(TR,folds=3,it=int(a[2]),it2=int(a[3]),leaf=int(a[4])); pickle.dump(ms,open(f'/home/user/w/v7/m_{a[1]}.pk','wb')); print(round(time.time()-t),'s'); test(ms,V,nm='real')
