import json,numpy as np,pandas as pd,librosa,sys
from scipy.stats import pearsonr
r=json.load(open('results.json'))
ann=pd.read_parquet('ann.parquet'); ann=ann[~ann.song_id.str.startswith('deam')]
curves={};sd={}
for s,g in ann.groupby('song_id'):
    arrs=[np.asarray(a,float) for a in g.arousal]; L=min(len(a) for a in arrs); M=np.vstack([a[:L] for a in arrs]); curves[s]=M.mean(0)
def corr(c,step,h,lag):
    t=np.arange(lag,min(len(c)*step,len(h)/10)-2,2.0)
    cv=np.interp(t-lag,np.arange(len(c))*step,c); hv=np.interp(t,np.arange(len(h))/10,h)
    return pearsonr(cv,hv)[0] if len(t)>10 and cv.std()>0 and hv.std()>0 else None
out={}
for lag in [0,2,4,6]:
    ours=[];loud=[]
    for s in r:
        if s not in curves: continue
        h=curves[s]
        if h.std()<0.08: continue   # people's curve barely moves
        x=corr(np.asarray(r[s]['curve']),0.5,h,lag)
        if x is not None: ours.append(x)
    print('lag',lag,'songs with moving ratings',len(ours),'median r ours',round(np.median(ours),2),'share>0.5',round(np.mean(np.array(ours)>0.5),2))
# baseline: plain loudness (RMS dB) curve smoothed
vals=[]
for s in r:
    if s not in curves or curves[s].std()<0.08: continue
    y,_=librosa.load(f'audio/{s}.wav',sr=11025)
    rms=librosa.feature.rms(y=y,hop_length=5512)[0]; db=20*np.log10(rms+1e-6)
    db=np.convolve(db,np.ones(8)/8,mode='same')
    x=corr(db,0.5,curves[s],4); 
    if x is not None: vals.append(x)
print('baseline loudness curve, lag 4: median r',round(np.median(vals),2))
