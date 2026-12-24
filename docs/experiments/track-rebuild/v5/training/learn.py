"""trained on some songs, asked about others: how many true starts are found at a given share of invented ones"""
import sys; sys.path.insert(0,'/home/user/w/v5')
from truths import *; from sklearn.ensemble import HistGradientBoostingClassifier as H
G=lambda n:np.load(f'/home/user/w/v5/c/feat_{n}.npz')
def thin(d,every=4,rng=np.random.default_rng(0)):
    """most candidates are plainly nothing: a quarter of those is enough to learn from, each counted four times"""
    nm=list(d['names']); o=np.maximum(d['X'][:,nm.index('o1')],d['X'][:,nm.index('o2')]); easy=(o<.25)&(d['y']<2); k=~easy|(rng.random(len(o))<1/every); return dict(X=d['X'][k],y=d['y'][k],c=np.where(easy[k],float(every),1.))
def fit(names,keep=None,**k):
    D=[thin(G(n)) for n in names]; X=np.concatenate([d['X'] for d in D]); y=np.concatenate([d['y'] for d in D]); w=np.concatenate([d['c']/np.sqrt((d['y']==2).sum()) for d in D]); w/=w.mean()
    return Lgb(k.get('it',300),k.get('leaf',15),k.get('msl',60),k.get('l2',5.),k.get('mf',.3)).fit(X if keep is None else X[:,keep],y,w)
class Lgb:
    def __init__(s,it=300,leaf=15,msl=60,l2=5.,mf=.3,lr=.06,threads=None): s.a=dict(objective='multiclass',num_class=3,learning_rate=lr,num_leaves=leaf,min_data_in_leaf=msl,lambda_l2=l2,feature_fraction=mf,bagging_fraction=.7,bagging_freq=1,verbose=-1,seed=0,max_bin=63,num_threads=threads or int(__import__('os').environ.get('LT',4))); s.it=it
    def fit(s,X,y,w):
        import lightgbm as l; s.b=l.train(s.a,l.Dataset(X,y,weight=w),s.it); return s
    def predict_proba(s,X): return s.b.predict(X)
def curve(n,P,targets=(.02,.05,.10)):
    d=G(n); T=truth(n); s=P[:,2]+P[:,1]; o=np.argsort(-s); y=d['y'][o]; wr=np.cumsum(y==0)/np.arange(1,len(y)+1); tt=np.array([q['t'] for q in T]); tp=np.array([q['p'] for q in T]); r=[]
    for g in targets:
        ok=np.flatnonzero(wr<=g); k=ok[-1]+1 if len(ok) else 0; q=o[:k]; t,p=d['t'][q],d['p'][q]; ex=len(set(d['w'][q])-{-1}); nm=sum(((abs(t-a)<.06)&((p-b)%12==0)).any() for a,b in zip(tt,tp)); r+=[100*nm/len(T),100*ex/len(T),float(s[o[k-1]]) if k else 1]
    return r
def base(n):
    d=G(n); X,nm=d['X'],list(d['names']); return np.stack([0*X[:,0],0*X[:,0],np.maximum(X[:,nm.index('o1')],0)],1)
if __name__=='__main__':
    m=fit(SETS['DEV']+MADE); print('at 2 / 5 / 10 % wrong names: name%, exact%, threshold')
    for n in SETS['VAL']: d=G(n); print(f'{n[:20]:20}','network alone',*[f'{v:.0f}' if i%3<2 else f'{v:.2f} |' for i,v in enumerate(curve(n,base(n)))],' trained',*[f'{v:.0f}' if i%3<2 else f'{v:.2f} |' for i,v in enumerate(curve(n,m.predict_proba(d['X'])))])
