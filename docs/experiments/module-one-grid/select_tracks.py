import pandas as pd,pickle,re
d=pd.read_pickle('/home/user/data/fma.pkl'); cd=pickle.load(open('/home/user/data/fmacd.pkl','rb'))
G=['House','Techno','Dance','Drum & Bass','Breakbeat','Disco','Minimal Electronic','Dubstep','Jungle','Bigbeat']
d['g']=d.genres.map(lambda x:next((k for k in G if k in x),None))
d=d[d.g.notna()&d.dur.between(120,540)&(d.index.isin(cd))]
L=d.lic.fillna('').str.lower(); nc=L.str.contains('non-?commercial|music sharing'); ok=~nc&L.str.contains('attribution|public domain|cc0')
print('all',len(d)); d=d[ok]; print('no-NC',len(d)); print(d.lic.value_counts()); print(d.g.value_counts()); print(d.artist.nunique())
d=d.sample(frac=1,random_state=7); d=d[d.groupby('artist').cumcount()<5]
print(len(d),d.g.value_counts(),d.artist.nunique()); 
import hashlib
d['split']=d.artist.map(lambda a:'dev' if int(hashlib.md5(a.encode()).hexdigest(),16)%2 else 'hold')
print(d.split.value_counts()); d['mb']=[cd[i][1]/1e6 for i in d.index]; print(d.mb.sum()); d.to_pickle('/home/user/data/sel.pkl')
