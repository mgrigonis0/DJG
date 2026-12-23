import pandas as pd,pickle,struct,requests,os,zlib,bz2
from concurrent.futures import ThreadPoolExecutor
U='https://os.unil.cloud.switch.ch/fma/fma_full.zip'
cd=pickle.load(open('/home/user/data/fmacd.pkl','rb')); d=pd.read_pickle('/home/user/data/fresh.pkl')
def get(i):
    o='/home/user/data/fr_mp3/%06d.mp3'%i
    if os.path.exists(o): return
    lo,cs,m=cd[i]
    for k in range(4):
        try:
            b=requests.get(U,headers={'Range':f'bytes={lo}-{lo+cs+400}'},timeout=100).content
            nl,xl=struct.unpack('<HH',b[26:30]); x=b[30+nl+xl:30+nl+xl+cs]
            assert len(x)==cs
            open(o,'wb').write(zlib.decompress(x,-15) if m==8 else bz2.decompress(x) if m==12 else x); return
        except Exception as e: err=e
    print(i,err)
with ThreadPoolExecutor(12) as ex: list(ex.map(get,d.index))
print(len(os.listdir('/home/user/data/fr_mp3')))
