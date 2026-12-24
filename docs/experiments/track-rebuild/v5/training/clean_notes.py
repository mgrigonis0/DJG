"""note and length models learned ONLY from tracks we generated. Real songs are only scored"""
from r4 import *; import lightgbm as l
from learnends import data; from holds import lengths; from concurrent.futures import ProcessPoolExecutor
TR=MADE+SYN+[f'syn{k:03d}' for k in range(32,160)]
if __name__=='__main__':
    assert all(n[:3] in('syn','mad') for n in TR) and not {'made_f','made_h'}&set(TR)
    H=TR[4:60]; TE=SETS['VAL']+SYNV+['made_f']
    with ProcessPoolExecutor(3) as x: R={r[0]:r[1:] for r in x.map(data,MADE+H+TE)}
    T=MADE+H; X=np.concatenate([R[n][0] for n in T]); y=np.concatenate([R[n][3] for n in T]); w=np.concatenate([1/np.bincount(R[n][1])[R[n][1]] for n in T]); m=l.train(dict(objective='binary',learning_rate=.06,num_leaves=15,min_data_in_leaf=100,lambda_l2=5.,feature_fraction=.5,bagging_fraction=.6,bagging_freq=1,verbose=-1,num_threads=4,max_bin=63),l.Dataset(X,y,weight=w),250); m.save_model('/home/user/w/v5/model_held.txt')
    for nm,S in dict(real=SETS['VAL'],house=SYNV,f=['made_f']).items():
        r=[];L=[]
        for n in S: F,ix,st,_,t,p,te=R[n]; r+=list(lengths(m.predict,F,ix,st,len(t))-(te-t)); L+=list(te-t)
        r,L=map(np.array,(r,L)); print('lengths',nm,f'right {100*(abs(r)<np.maximum(.06,.25*L)).mean():.0f}% typical error {1000*np.median(abs(r)):.0f} ms',flush=True)
    del R,X,y; t=time.time(); ms=train2(TR,folds=3,it=400,it2=300,leaf=20); [x.b.save_model(f'/home/user/w/v5/model_{k}.txt') for k,x in enumerate(ms,1)]; print(round(time.time()-t),'s',flush=True); trio('clean',ms); table('real',ms,SETS['VAL'],((.45,.6),)); table('house',ms,SYNV,((.45,.6),)); table('f h',ms,['made_f','made_h'],((.45,.6),))
