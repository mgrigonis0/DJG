import sys; sys.path.insert(0,'/home/user/w/v5'); STAGE=sys.argv[1]; sys.argv=['x']
from r4 import *; from holds import Curves,measure,lengths; from cancel import notes_out; from concurrent.futures import ProcessPoolExecutor; import librosa, lightgbm as l
from analyse import note_net
SR=44100
TE=SETS['VAL']+SYNV+['made_f','made_h']; C='/home/user/w/v5/c/'
def resid(a):
    n,P=a; d=G(n); k=pick(d['t'],d['p'],P,.6,.95); y=np.load(f'{C}{n}.npz')['yn'].astype(np.float32); N=np.load(f'{C}net_{n}.npz'); t,p=d['t'][k],d['p'][k]
    F,ix,st=measure(Curves(N,y),t,p); L=lengths(l.Booster(model_file='/home/user/w/v5/model_held.txt').predict,F,ix,st,len(k)); X=sum(abs(librosa.stft(c,n_fft=8192,hop_length=512))**2 for c in y)/2; q=[]
    for u,h,m in zip(t,L,p):
        f0=440*2**((m-69)/12); i=int(u*SR/512)+3; j=max(i+2,int((u+h)*SR/512)-3); x=np.array([np.median(X[int(round(f0*z*8192/SR))-2:int(round(f0*z*8192/SR))+3,i:j].sum(0)) if j<=X.shape[1] else 1e-9 for z in range(1,17) if f0*z<16000]); x=x*2/(np.hanning(8192)**2).sum()/8192*1; q.append(dict(t=float(u),e=float(u+h),p=int(m),f0=f0,x=x,lv=float(x.sum())))
    z=notes_out(y,q) if q else y; r=librosa.resample(z.mean(0),orig_sr=SR,target_sr=22050); o=note_net(r*.5/(np.percentile(abs(librosa.resample(y.mean(0),orig_sr=SR,target_sr=22050)),99.5)+1e-9)*2)
    np.savez(f'{C}again_{n}.npz',note=o[0].astype(np.float16),ons=o[1].astype(np.float16)); return n,round(10*np.log10((z**2).mean()/(y**2).mean()),1)
def add(n):
    d=dict(np.load(f'/home/user/w/v5/c_r4/feat_{n}.npz')); Z=np.load(f'{C}again_{n}.npz'); g=lambda A,q:A[np.clip(i+q,0,len(A)-1),k]; i=np.round(d['t']*22050/256).astype(int); k=d['p']-21; f=[g(Z['ons'],q) for q in(-3,-1,0,1,3)]+[g(Z['note'],q) for q in(-6,0,3,8,15,25)]
    f+=[(Z['note'][np.clip(i+4,0,len(Z['note'])-1)]>.3).sum(1),(Z['ons'][np.clip(i,0,len(Z['ons'])-1)]>.3).sum(1)]; d['X']=np.c_[d['X'],np.array(f,np.float32).T]; d['names']=np.r_[d['names'],[f'again{q}' for q in range(len(f))]]; np.savez(f'{C}feat_{n}.npz',**d)
if __name__=='__main__':
    if STAGE=='1':
        base=lambda n:song(n) if n[:3]!='syn' else n; u=sorted({base(n) for n in ALL}); jobs=[]
        for h in(0,1):
            tr=[n for n in ALL if u.index(base(n))%2!=h]; ms=train2(tr,folds=3); jobs+=[(n,apply2(ms,n)[1]) for n in ALL if u.index(base(n))%2==h]
        ms=pickle.load(open('/home/user/w/v5/m_r4.pk','rb')); jobs+=[(n,apply2(ms,n)[1]) for n in TE]; pickle.dump(jobs,open('/home/user/w/v5/jobs.pk','wb')); print(len(jobs))
    if STAGE=='2':
        J=[j for j in pickle.load(open('/home/user/w/v5/jobs.pk','rb')) if not __import__('os').path.exists(f'{C}again_{j[0]}.npz')]
        with ProcessPoolExecutor(3) as x:
            for r in x.map(resid,J): print(*r,flush=True)
    if STAGE=='3': [add(n) for n in ALL+TE]; go('r6',ALL,dict(folds=3))
