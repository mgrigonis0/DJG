from load import *
from newscore import *
from exp_sync_fn import kf,sbar
T=load()
def roll(v,k): return np.concatenate([np.roll(v[i*12:(i+1)*12],k) for i in range(3)])
W2=dict(Dx=-1.75,dH=.99)
def raw2(a,b): f=feats(a,b);return sum(W2[k]*f[k] for k in W2)
lo2=raw2(chord(0),chord(1));hi2=raw2(chord(0),chord(0))
def n2(a,b): return float(np.clip(5+90*(raw2(a,b)-lo2)/(hi2-lo2),0,100))
rng=np.random.default_rng(1);res={m:np.zeros((0,12)) for m in ('today','new','compat')}
rows={m:[] for m in res}
for tid,t in T.items():
    Bv=t['Bv']
    for (b0,b1) in t['secs']:
        for i in range(b0,b1-4,2):
            a=Bv[i];b=Bv[i+4]
            if a.sum()<.12 or b.sum()<.12: continue
            k0=kf(Bv[b0:b1].mean(0),Bv[b0:b1].mean(0))
            rows['today'].append([sbar(a,roll(b,k),kf(Bv[b0:b1].mean(0),roll(Bv[b0:b1].mean(0),k))) for k in range(12)])
            rows['new'].append([new_s(a,roll(b,k))[0] for k in range(12)])
            rows['compat'].append([n2(a,roll(b,k)) for k in range(12)])
#print('same track, two different bars 4 apart, second one transposed by k. Share of bar pairs where k=0 scores higher than k:')
print('k        '+' '.join(f'{k:>5d}' for k in range(1,12)))
for m,R in rows.items():
    R=np.array(R);acc=[np.mean(R[:,0]>R[:,k])+.5*np.mean(R[:,0]==R[:,k]) for k in range(1,12)]
    print(f'{m:8s} '+' '.join(f'{100*x:5.0f}' for x in acc),f'| k=0 green(>=70) {100*np.mean(R[:,0]>=70):.0f}%  semitone green {100*np.mean(R[:,[1,11]]>=70):.0f}%  2 semis green {100*np.mean(R[:,[2,10]]>=70):.0f}%  fifth/fourth green {100*np.mean(R[:,[5,7]]>=70):.0f}%')
print('n pairs',len(rows['new']))
import pickle;pickle.dump(rows,open('/tmp/theory/gt_rows.pkl','wb'))
