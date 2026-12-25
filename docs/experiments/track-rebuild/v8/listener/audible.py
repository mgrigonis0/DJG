"""is there anything to hear where a note is missed? how much the note's own overtones rise at its start, for found and missed notes"""
import json,sys,numpy as np,soundfile as sf,librosa; sys.path.insert(0,'own'); import score
from concurrent.futures import ProcessPoolExecutor
def job(k):
    T=score.truth(k); y=sf.read(f'syn/syn{k}.wav',dtype='float32')[0].mean(1); y=librosa.resample(y,orig_sr=44100,target_sr=22050); N=json.load(open(f'v5/out/V8_syn{k}.json'))['notes']; t=np.array([q['time'] for q in N]); p=np.array([q['pitch'] for q in N]); R=[]
    S={w:20*np.log10(abs(librosa.stft(y,n_fft=w,hop_length=128,win_length=w))+1e-5) for w in(2048,4096)}; top={w:S[w].max(0) for w in S}
    for a in T:
        w=4096 if a[1]<55 else 2048; f0=440*2**((a[1]-69)/12); i=int(a[0]*22050/128); d=int(w/128/2.5); r=[];l=[]
        if i-d-4<0 or i+d+6>=S[w].shape[1]: continue
        for h in range(1,7):
            b=f0*h*w/22050
            if b>w/2-3: break
            z=S[w][int(b)-(0 if h<2 else 1):int(b)+3]; A=z[:,i+d:i+d+5].mean(1).max(); B=z[:,i-d-4:i-d+1].mean(1).max(); r.append(A-B); l.append(A-top[w][i+d])
        pv=T[(T[:,1]==a[1])&(T[:,0]<a[0]-.02)&(T[:,0]>a[0]-.6)]; rep=len(pv)>0 and a[0]-(pv[-1][0]+pv[-1][2])<.03
        R.append([k,((abs(t-a[0])<.06)&((p-a[1])%12==0)).any(),rep,np.sort(r)[-2:].mean(),max(l)])
    return R
with ProcessPoolExecutor(3) as x: R=np.array(sum(x.map(job,range(900,937)),[]),float)
for nm,g in(('repeat no gap',R[:,2]>0),('other',R[:,2]==0)):
    for f in(1,0):
        m=g&(R[:,1]==f); print(nm,'found' if f else 'missed',m.sum(),'rise dB 10/25/50/75%',np.percentile(R[m,3],[10,25,50,75]).round(1),'| nothing rises (<2 dB)',round(100*(R[m,3]<2).mean()),'% | loudest partial below top 25/50/75%',np.percentile(R[m,4],[25,50,75]).round(0))
for k in(906,923,914,920,915,908,918): m=(R[:,0]==k)&(R[:,1]==0); print(k,'missed',m.sum(),'repeats',round(100*R[m,2].mean()),'% nothing rises',round(100*(R[m,3]<2).mean()),'% of all notes nothing rises',round(100*(R[R[:,0]==k,3]<2).mean()),'%')
