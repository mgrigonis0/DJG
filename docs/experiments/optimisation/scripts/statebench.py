import sys,os,time,pickle,json
sys.path.insert(0,'/home/user/djg/app/backend')
from djg_backend.storage.sqlite_store import SQLiteLibraryStore, SQLiteAnalysisStore
from djg_backend.analysis.runner import VERSIONS
from djg_backend import server
res=list(pickle.load(open('base6.pkl','rb')).values())
for x in ('/tmp/sb_lib.db','/tmp/sb_ana.db'):
    for s in ('','-wal','-shm'):
        if os.path.exists(x+s): os.remove(x+s)
lib=SQLiteLibraryStore('/tmp/sb_lib.db');ana=SQLiteAnalysisStore('/tmp/sb_ana.db')
N=int(sys.argv[1]);t=time.perf_counter()
for i in range(N):
    tr=lib.add_track('fp%d'%i,'Artist %d'%i,'Title %d'%i,300);lib.set_file(tr['id'],'/x/%d.mp3'%i,1,1,True)
    s,k,d=res[i%len(res)];ana.save_analysis(tr['id'],VERSIONS,s,k,d)
print('insert',N,'tracks s',round(time.perf_counter()-t,2))
class R:
    def on_change(self,f):pass
    def status(self):return {}
app=server.App(lib,ana,R())
for _ in range(2):
    t=time.perf_counter();st=app.state();t1=time.perf_counter();b=json.dumps(st,separators=(',',':')).encode();t2=time.perf_counter()
    print('state build ms',round((t1-t)*1e3),'json ms',round((t2-t1)*1e3),'bytes MB',round(len(b)/2**20,2))
one=json.dumps(st['tracks'][0],separators=(',',':'));print('per track bytes',len(one),{k:len(json.dumps(v)) for k,v in st['tracks'][0].items() if len(json.dumps(v))>100})
tid=st['tracks'][0]['id'];t=time.perf_counter();d=app.detail(tid);db=json.dumps(d,separators=(',',':')).encode();print('detail ms',round((time.perf_counter()-t)*1e3,1),'KB',len(db)//1024,{k:len(json.dumps(v))//1024 for k,v in d.items() if len(json.dumps(v))>5000})
import gzip;print('state gzip MB',round(len(gzip.compress(b,5))/2**20,2),'detail gzip KB',len(gzip.compress(db,5))//1024)
print('db MB lib',round(os.path.getsize('/tmp/sb_lib.db')/2**20,1),'ana',round((os.path.getsize('/tmp/sb_ana.db')+ (os.path.getsize('/tmp/sb_ana.db-wal') if os.path.exists('/tmp/sb_ana.db-wal') else 0))/2**20,1))
