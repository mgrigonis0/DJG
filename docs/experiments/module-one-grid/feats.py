import sys,os,glob,time,numpy as np,pickle
os.environ['OMP_NUM_THREADS']='1'
sys.path.insert(0,'/home/user/djg/pipeline')
import soundfile as sf,librosa,onnxruntime as ort,beatthis as B
OWN=['5e2d8df7','bfa5f4ce','688044aa','efced297','dc1da3ac','6cf39823','0bf5c893','77205119','f892e413','ed2e3eff','4ba8e721','ca4a68fe','c9600174','ed676072']
def jobs():
    J=[(glob.glob(f'/mnt/project-files/uploads/hearth/{u}*')[0],'own_'+u) for u in OWN]
    J+=[(f,'fma%02d'%i) for i,f in enumerate(sorted(glob.glob('/mnt/project-files/energy/test_tracks_fma/*.mp3')))]
    J+=[(f,'x'+os.path.basename(f)[:-4]) for f in sorted(glob.glob('/home/user/data/mp3/*.mp3'))]
    return J
so=ort.SessionOptions(); so.intra_op_num_threads=1; so.log_severity_level=3
F=None
def load(p):
    with sf.SoundFile(p) as f: sr=f.samplerate; y=f.read(dtype='float32',always_2d=True)
    return librosa.resample(y.mean(1),orig_sr=sr,target_sr=22050,res_type='soxr_hq') if sr!=22050 else y.mean(1)
def spect(y):
    S=np.abs(librosa.stft(y,n_fft=1024,hop_length=441,window=B._WIN,center=True,pad_mode='reflect'))/np.float32(32)
    return np.log1p(1000*(S.T@B._fb())).astype(np.float32)
def windows(m,L,fn,bd=6):
    n=len(m); b=np.full(n,-50.,np.float32); d=b.copy(); st=-bd
    while True:
        x=np.zeros((L,128),np.float32); a=max(0,st); e=min(n,st+L); x[a-st:e-st]=m[a:e]
        ob,od=fn(x); a2=a+(bd if st>0 else 0); e2=e-(bd if e<n else 0)
        b[a2:e2]=ob[a2-st:e2-st]; d[a2:e2]=od[a2-st:e2-st]
        if e>=n: return b,d
        st+=L-2*bd
def big(x):
    r=F.run(None,{F.get_inputs()[0].name:x[None]}); return r[0][0],r[1][0]
def run(p,k):
    global F
    o=f'/home/user/data/feat/{k}.npz'
    if os.path.exists(o): return
    if F is None: F=ort.InferenceSession('/home/user/data/models/final0.onnx',so,providers=['CPUExecutionProvider'])
    try: y=load(p)
    except Exception as e: print(k,'BAD',e,flush=True); return
    y=y[:22050*600]
    np.save(f'/home/user/data/feat/{k}.y.npy',(np.clip(y,-1,1)*32767).astype(np.int16))
    m=spect(y); t0=time.time(); sb,sd=windows(m,500,B.network); t1=time.time(); fb,fd=windows(m,1500,big); t2=time.time()
    np.savez(o,sb=sb,sd=sd,fb=fb,fd=fd,dur=len(y)/22050); print(k,len(y)//22050,round(t1-t0,1),round(t2-t1,1),flush=True)
if __name__=='__main__':
    J=jobs(); a,n=int(sys.argv[1]),int(sys.argv[2])
    if len(sys.argv)>3: J=J[:int(sys.argv[3])]
    for i,(p,k) in enumerate(J):
        if i%n==a: run(p,k)
