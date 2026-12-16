import sys,json,pickle,numpy as np,librosa,pandas as pd
from multiprocessing import Pool
SR=22050;HOP=512;STEP=0.5
def feats(path):
    y,_=librosa.load(path,sr=SR)
    S=np.abs(librosa.stft(y,n_fft=2048,hop_length=HOP))**2
    H,P=librosa.decompose.hpss(S,margin=1.0)
    full=librosa.onset.onset_strength(S=librosa.power_to_db(librosa.feature.melspectrogram(S=S,sr=SR,n_mels=64)),sr=SR)
    perc=librosa.onset.onset_strength(S=librosa.power_to_db(librosa.feature.melspectrogram(S=P,sr=SR,n_mels=64)),sr=SR)
    per=int(round(STEP*SR/HOP)); n=len(full)//per
    w8=int(8*SR/HOP); lo,hi=int(0.25*SR/HOP),int(2.2*SR/HOP); w4=int(4*SR/HOP)
    sal=np.zeros(n); force=np.zeros(n); dens=np.zeros(n)
    peaks=librosa.util.peak_pick(perc,pre_max=3,post_max=3,pre_avg=10,post_avg=10,delta=0.5,wait=3)
    pk=np.zeros(len(perc)); pk[peaks]=1
    for i in range(n):
        c=i*per
        seg=full[max(0,c-w8//2):c+w8//2]; s=seg-seg.mean()
        if len(s)>hi+5 and s.std()>0:
            ac=np.correlate(s,s,'full')[len(s)-1:]; sal[i]=(ac[lo:hi]/(ac[0]+1e-9)).max()
        seg=perc[max(0,c-w4//2):c+w4//2]
        if len(seg): force[i]=np.percentile(seg,95)-np.median(seg)
        dens[i]=pk[max(0,c-w4//2):c+w4//2].sum()/4.0
    return dict(salience=sal,force=force,density=dens)
def work(job):
    key,path=job
    return key,feats(path)
if __name__=='__main__':
    jobs=[]
    e=json.load(open('/mnt/project-files/energy/energy_results.json'))
    for k,v in e.items(): jobs.append(('crate:'+v['title'],'/mnt/project-files/uploads/hearth/'+k))
    for k in json.load(open('/tmp/fma/results.json')): jobs.append(('fma:'+k,f'/tmp/fma/audio/{k}.mp3'))
    for k in json.load(open('/tmp/merp/results.json')): jobs.append(('merp:'+k,f'/tmp/merp/audio/{k}.wav'))
    with Pool(4) as p: out=dict(p.map(work,jobs))
    pickle.dump(out,open('/tmp/v3/newfeats.pkl','wb')); print(len(out))
