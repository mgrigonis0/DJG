import pickle,json,numpy as np,pandas as pd,importlib.util,sys
from scipy.stats import spearmanr,rankdata
s=importlib.util.spec_from_file_location('e3','/mnt/project-files/energy/energy.py'); en=importlib.util.module_from_spec(s); s.loader.exec_module(en)
F=pickle.load(open('/tmp/cache/feats.pkl','rb')); N=pickle.load(open('/tmp/v3/newfeats.pkl','rb'))
for k in F:
    f,b=F[k]; n=min(len(f['loud']),len(N[k]['salience']))
    for a in list(f): f[a]=f[a][:n]
    f['pulse']=N[k]['salience'][:n]
merp=json.load(open('/tmp/merp/summary.json'))
mk=pd.read_csv('/mnt/project-files/energy/benchmark_house/fma_house_results_with_mik.csv').set_index('id')
CR={'Susana':7,'Ashiko':7,'invercargirl':6,'Freak Like U Club Mix':6,'I Felt Love':6,'Santa Catarina':6,'The Beach':6,'Where The Party At':5,'Matte':7,'Muk FM':6,'Stab (Original Mix)':7,'Blaze A Blunt':8,'Look Down At Your Feet Below':6}
pm=mk.mik.rank(pct=True); pe=mk.echonest_energy.rank(pct=True); cons=(pm+pe)/2; agree=(pm-pe).abs()<=0.25
merpk=[k for k in F if k.startswith('merp')]; fmak=[k for k in F if k.startswith('fma')]; crk=[k for k in F if k.startswith('crate')]
TIMBRE=('bright','flat','full')
def raw(k,w=None,gate=0.0,timbre_merge=False):
    f,b=F[k]; w=w or en.WEIGHTS
    drive=en.scale(f['pulse'],*en.ANCHORS['pulse'])
    vals={a:en.scale(f[a],*en.ANCHORS[a]) for a in w}
    if timbre_merge:
        t=np.mean([vals[a] for a in TIMBRE],axis=0); tw=sum(w[a] for a in TIMBRE)*timbre_merge
        for a in TIMBRE: vals.pop(a)
        ww={a:w[a] for a in vals}; vals['timbre']=t; ww['timbre']=tw
    else: ww=dict(w)
    if gate:
        for a in ('bright','flat','onset','perc','full','timbre'):
            if a in vals: vals[a]=vals[a]*((1-gate)+gate*drive)
    e=sum(ww[a]*vals[a] for a in ww)/sum(ww.values())
    c=en._smooth(e,en.SMOOTH_S); return 1+9*np.sort(c)[len(c)//2:].mean()
def evaluate(km,kf,**kw):
    sm=[raw(k,**kw) for k in km]; r1=spearmanr(sm,[merp[k[5:]]['people'] for k in km])[0]
    ids=[int(k[4:]) for k in kf]; sf=[raw(k,**kw) for k in kf]
    r2=spearmanr(sf,mk.echonest_energy.loc[ids])[0]; r4=spearmanr(sf,mk.mik.loc[ids])[0]
    ca=[(s_,i) for s_,i in zip(sf,ids) if agree.loc[i]]
    r3=spearmanr([a for a,_ in ca],cons.loc[[i for _,i in ca]])[0]
    return r1,r2,r3,r4
