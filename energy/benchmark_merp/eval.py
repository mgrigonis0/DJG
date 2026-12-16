import json,numpy as np,pandas as pd
from scipy.stats import spearmanr,pearsonr,rankdata
r=json.load(open('results.json'))
ann=pd.read_parquet('ann.parquet'); ann=ann[~ann.song_id.str.startswith('deam')]
gt={};curves={};nr={}
for s,g in ann.groupby('song_id'):
    arrs=[np.asarray(a,float) for a in g.arousal]; L=min(len(a) for a in arrs)
    M=np.vstack([a[:L] for a in arrs]); c=M.mean(0); curves[s]=c; gt[s]=c.mean(); nr[s]=len(arrs)
ks=[k for k in r if k in gt]
x2=np.array([r[k]['v2raw'] for k in ks]); x1=np.array([r[k]['v1'] for k in ks]); y=np.array([gt[k] for k in ks])
print('n',len(ks),'raters/song median',np.median([nr[k] for k in ks]))
print('v2.1 spearman',round(spearmanr(x2,y)[0],2),'pearson',round(pearsonr(x2,y)[0],2))
print('v1   spearman',round(spearmanr(x1,y)[0],2))
print('v2.1 range',x2.min().round(1),x2.max().round(1),' people range',y.min().round(2),y.max().round(2))
for k in r[ks[0]]['ing']: print('  ',k,round(spearmanr([r[s]['ing'][k] for s in ks],y)[0],2))
print('  tempo',round(spearmanr([r[s]['bpm'] for s in ks],y)[0],2))
rng=np.random.default_rng(0);cs=[]
means={s:[np.mean(v) for v in ann[ann.song_id==s].arousal] for s in ks}
for it in range(200):
    a=[];b=[]
    for s in ks:
        arrs=means[s]; idx=rng.permutation(len(arrs)); h=len(arrs)//2
        a.append(np.mean([arrs[i] for i in idx[:h]])); b.append(np.mean([arrs[i] for i in idx[h:]]))
    cs.append(spearmanr(a,b)[0])
print('human split-half spearman',round(np.mean(cs),2))
dyn=[]
for s in ks:
    c=np.asarray(r[s]['curve']); h=curves[s]
    t=np.arange(0,min(len(c)*0.5,len(h)/10)-2,2.0)
    cv=np.interp(t,np.arange(len(c))*0.5,c); hv=np.interp(t,np.arange(len(h))/10,h)
    if len(t)>10 and np.std(cv)>0 and np.std(hv)>0: dyn.append(pearsonr(cv,hv)[0])
d=np.array(dyn); print('curve vs per-second ratings: n',len(d),'median r',round(np.median(d),2),' r>0.5',round(np.mean(d>0.5),2),' r<0',round(np.mean(d<0),2))
rx=rankdata(x2); ry=rankdata(y)
res=sorted(range(len(ks)),key=lambda i:-abs(rx[i]-ry[i]))
for i in res[:8]: k=ks[i]; print(k,'ours',round(x2[i],1),'rank',int(rx[i]),'| people',round(y[i],2),'rank',int(ry[i]),'bpm',round(r[k]['bpm']))
json.dump({k:dict(ours=r[k]['v2raw'],v1=r[k]['v1'],people=float(gt[k]),bpm=r[k]['bpm'],ing=r[k]['ing']) for k in ks},open('summary.json','w'))
