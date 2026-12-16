import pickle,json,numpy as np,pandas as pd,importlib.util,sys
from scipy.stats import spearmanr
sys.path.insert(0,'/tmp/v3'); from mikbpm import lookup
s=importlib.util.spec_from_file_location('e2','/mnt/project-files/energy/energy.py'); en=importlib.util.module_from_spec(s); s.loader.exec_module(en)
F=pickle.load(open('/tmp/cache/feats.pkl','rb')); N=pickle.load(open('/tmp/v3/newfeats.pkl','rb'))
for k in F:
    f,b=F[k]; n=min(len(f['loud']),len(N[k]['salience']))
    for a in list(f): f[a]=f[a][:n]
    for a,v in N[k].items(): f[a]=v[:n]
merp=json.load(open('/tmp/merp/summary.json'))
mk=pd.read_csv('/mnt/project-files/energy/benchmark_house/fma_house_results_with_mik.csv').set_index('id')
# raw ranges for anchors (percentiles across all tracks, set once, not per-variant)
for a in ['salience','force','density']:
    allv=np.concatenate([F[k][0][a] for k in F]); print(a,'p5/p95',np.percentile(allv,[5,95]).round(2))
en.ANCHORS.update(salience=(0.18,0.81),force=(0.7,20.8),density=(2.5,7.5))
base=dict(en.WEIGHTS)
def W(**ch):
    w=dict(base)
    for k,v in ch.items():
        if v is None: w.pop(k,None)
        else: w[k]=v
    return w
V={'A v2.1 (now)':(base,'tempo',0.10),
   'B no tempo bonus':(base,None,0),
   'C B + wide beat salience':(W(pulse=None,salience=0.20),None,0),
   'D C + hit force':(W(pulse=None,salience=0.20,onset=None,force=0.13),None,0),
   'E D + event density pace':(W(pulse=None,salience=0.20,onset=None,force=0.13),'density',0.10)}
def score(k,w,tm,tw):
    f,b=F[k]
    e=sum(w[a]*en.scale(f[a],*en.ANCHORS[a]) for a in w)/sum(w.values())
    c=en._smooth(e,en.SMOOTH_S); body=np.sort(c)[len(c)//2:].mean()
    t=0
    if tm=='tempo': t=en.scale(b,*en.TEMPO_RANGE)
    if tm=='density': t=float(np.mean(en.scale(f['density'],*en.ANCHORS['density'])))
    return 1+9*((1-tw)*body+tw*t)
merpk=[k for k in F if k.startswith('merp')]; fmak=[k for k in F if k.startswith('fma')]
mik=mk['mik']; ech=mk['echonest_energy']
pm=mik.rank(pct=True); pe=ech.rank(pct=True); cons=(pm+pe)/2; agree=(pm-pe).abs()<=0.25
def evaluate(keys_m,keys_f,w,tm,tw):
    sm={k:score(k,w,tm,tw) for k in keys_m}; sf={k:score(k,w,tm,tw) for k in keys_f}
    r1=spearmanr([sm[k] for k in keys_m],[merp[k[5:]]['people'] for k in keys_m])[0]
    ids=[int(k[4:]) for k in keys_f]
    r2=spearmanr([sf[k] for k in keys_f],ech.loc[ids])[0]
    ca=[k for k in keys_f if agree.loc[int(k[4:])]]
    r3=spearmanr([sf[k] for k in ca],cons.loc[[int(k[4:]) for k in ca]])[0]
    r4=spearmanr([sf[k] for k in keys_f],mik.loc[ids])[0]
    return r1,r2,r3,r4
if __name__=='__main__':
    print(f"{'variant':28s} listeners echonest consensus mik_alone | crate range | King/Neptun/Estival ours")
    for n,(w,tm,tw) in V.items():
        r=evaluate(merpk,fmak,w,tm,tw)
        crate=[score(k,w,tm,tw) for k in F if k.startswith('crate')]
        ids={t:mk.index[mk.title.str.startswith(t)][0] for t in ['King of','Neptun','23 Estival']}
        slow=[round(score('fma:'+str(i),w,tm,tw),1) for i in ids.values()]
        print(f"{n:28s} {r[0]:.2f}      {r[1]:.2f}     {r[2]:.2f}      {r[3]:.2f}     | {min(crate):.1f}-{max(crate):.1f} | {slow}")
