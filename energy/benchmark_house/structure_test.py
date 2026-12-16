import json,glob,os,numpy as np,librosa,sys
from multiprocessing import Pool
SR=22050;HOP=512
import sys; sys.path.insert(0,'/tmp/fma'); from kick import kick_presence as _kp
def work(path_curve):
    path,curve,bpm=path_curve
    y,_=librosa.load(path,sr=SR)
    k=np.convolve(_kp(y,bpm),np.ones(4)/4,mode='same'); c=np.asarray(curve); n=min(len(k),len(c)); k=k[:n]; c=c[:n]
    absent=k<0.12
    # runs of absence >= 16 s (32 steps), not touching start/end (those are intro/outro)
    out=[];i=0
    while i<n:
        if absent[i]:
            j=i
            while j<n and absent[j]: j+=1
            if j-i>=24 and i>16 and j<n-16:
                before=c[max(0,i-48):i-8]; inside=c[i+8:j-4] if j-i>16 else c[i:j]; after=c[j+4:j+36]
                pre_drop=c[max(i,j-16):j]; post_drop=c[j:j+16]
                out.append(dict(start=i*0.5,end=j*0.5,dip=float(np.mean(before)-np.mean(inside)) if len(before) and len(inside) else None,
                    rise=float(np.mean(post_drop)-np.mean(pre_drop)) if len(post_drop) and len(pre_drop) else None))
            i=j
        else: i+=1
    # also: overall correlation between kick presence and curve
    r=float(np.corrcoef(k,c)[0,1]) if k.std()>0 and c.std()>0 else None
    return os.path.basename(path),dict(breakdowns=out,kick_corr=r)
if __name__=='__main__':
    jobs=[]
    res=json.load(open('/tmp/fma/results.json'))
    for k,v in res.items(): jobs.append((f'/tmp/fma/audio/{k}.mp3',v['curve'],v['bpm']))
    e=json.load(open('/mnt/project-files/energy/energy_results.json'))
    for k,v in e.items(): jobs.append((f'/mnt/project-files/uploads/hearth/{k}',v['curve'],v['bpm']))
    with Pool(4) as p: out=dict(p.map(work,jobs))
    json.dump(out,open('/tmp/fma/struct.json','w'))
    bds=[b for v in out.values() for b in v['breakdowns'] if b['dip'] is not None]
    dips=np.array([b['dip'] for b in bds]); rises=np.array([b['rise'] for b in bds if b['rise'] is not None])
    print('tracks',len(out),'with breakdowns',sum(1 for v in out.values() if v['breakdowns']),'breakdowns',len(bds))
    print('dip (curve points lower inside breakdown): median',np.median(dips).round(2),' share dip>=1.0',np.mean(dips>=1).round(2),' share dip>0',np.mean(dips>0).round(2))
    print('rise at drop (8 s after vs 8 s before): median',np.median(rises).round(2),' share >=0.5',np.mean(rises>=0.5).round(2),' share>0',np.mean(rises>0).round(2))
    kc=[v['kick_corr'] for v in out.values() if v['kick_corr'] is not None]; print('kick presence vs curve corr median',np.median(kc).round(2))
