import sys,time,json,os,glob,resource,pickle
sys.path.insert(0,'/home/user/djg/pipeline');sys.path.insert(0,'/home/user/djg/app/backend')
os.environ.setdefault('OMP_NUM_THREADS','1')
import djg_fast
if os.environ.get("FASTCQT"): sys.path.insert(0,"/tmp/ana"); import fastcqt; fastcqt.install()
from djg_backend.analysis import postprocess
paths=sorted(glob.glob('/tmp/lib2/FMA/*.mp3'))[:int(sys.argv[1])]
djg_fast.analyse_track(paths[0])  # warm numba
tot={};aud=0;out={}
for p in paths:
    t0=time.perf_counter();r=djg_fast.analyse_track(p);t1=time.perf_counter()
    b=postprocess.build(r);t2=time.perf_counter()
    for k,v in r['timings'].items(): tot[k]=tot.get(k,0)+v
    tot['postprocess']=tot.get('postprocess',0)+t2-t1
    aud+=r['raw']['dur']/60;out[p]=b
tt=sum(tot.values())
print('audio min',round(aud,1),'total s',round(tt,1),'s per audio min',round(tt/aud,3))
for k,v in tot.items(): print(f'  {k:28s} {v/aud:.3f} s/min  {100*v/tt:.0f}%')
print('peak RSS MB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
pickle.dump(out,open(sys.argv[2],'wb'))
