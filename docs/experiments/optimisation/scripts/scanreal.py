import sys,os,time,shutil,glob,cProfile,pstats
sys.path.insert(0,'/home/user/djg/app/backend')
from djg_backend.storage.sqlite_store import SQLiteLibraryStore
from djg_backend.analysis import scanner
src=sorted(glob.glob('/tmp/lib2/FMA/*.mp3'));N=int(sys.argv[1]);root='/tmp/scanreal';shutil.rmtree(root,ignore_errors=True);os.makedirs(root)
tot=0
for i in range(N):
    s=src[i%len(src)];d=f'{root}/{i:04d} '+os.path.basename(s);shutil.copyfile(s,d)
    with open(d,'r+b') as f: f.seek(os.path.getsize(d)//2);f.write(os.urandom(8))   # different audio bytes -> a new track
    tot+=os.path.getsize(d)
db='/tmp/scan3.db'
for x in (db,db+'-wal',db+'-shm'):
    if os.path.exists(x): os.remove(x)
lib=SQLiteLibraryStore(db);lib.add_folder(root)
os.system('sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null')
t=time.perf_counter();pr=cProfile.Profile();pr.enable();r=scanner.scan(lib);pr.disable()
print('first scan',N,'real mp3s',round(tot/2**20),'MB',round(time.perf_counter()-t,2),'s',r)
pstats.Stats(pr).sort_stats('tottime').print_stats(6)
t=time.perf_counter();scanner.scan(lib);print('rescan',round(time.perf_counter()-t,3))
