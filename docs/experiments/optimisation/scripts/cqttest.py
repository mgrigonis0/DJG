import sys,time,glob,numpy as np,librosa
sys.path.insert(0,'/tmp/ana');sys.path.insert(0,'/home/user/djg/pipeline')
import djg_fast,fastcqt
p=sorted(glob.glob('/tmp/lib2/FMA/*.mp3'))[1];y,_=djg_fast.load_mono(p);y=y[:22050*60]
def run():
    t=time.perf_counter()
    a=librosa.feature.chroma_cqt(y=y,sr=22050,hop_length=512,fmin=librosa.note_to_hz('C1'),n_octaves=7,bins_per_octave=36)
    b=np.abs(librosa.cqt(y,sr=22050,fmin=librosa.note_to_hz('C2'),n_bins=600,bins_per_octave=120,hop_length=2048))
    c=np.abs(librosa.cqt(y,sr=22050,hop_length=512,fmin=130.8,n_bins=300,bins_per_octave=60))
    return (a,b,c),time.perf_counter()-t
r0,t0=run();r0,t0=run()
fastcqt.install();r1,t1=run();r1,t1=run()
print('identical',[np.array_equal(x,y_) for x,y_ in zip(r0,r1)],'dtype',[x.dtype for x in r1],'time',round(t0,3),'->',round(t1,3))
