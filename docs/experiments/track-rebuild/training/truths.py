import json,numpy as np
SETS=dict(l.split('=') for l in open('/home/user/w/v5/sets.sh').read().strip().split('\n')); SETS={k:v.strip('"').split() for k,v in SETS.items()}; SYN=[f'syn{k:03d}' for k in range(24)]; SYNV=[f'syn{k:03d}' for k in range(24,32)]; MADE=['made_c','made_d','made_e','made_g']
def truth(n):
    """merged true notes: the same pitch started together by two instruments is one note"""
    T=json.load(open(f'/home/user/w/syn/{n}.truth.json' if n[:3]=='syn' else f'/home/user/w/ref/ex/{n}.truth.json' if 'made' not in n else f'/home/user/w/v3/d/truth_{n[5:]}.json'))['notes']; o=[]
    for q in sorted(T,key=lambda q:(q['pitch'],q['time'])):
        if o and o[-1]['p']==q['pitch'] and q['time']-o[-1]['t']<.045: o[-1]['e']=max(o[-1]['e'],q['time']+q['held']); o[-1]['lv']=max(o[-1]['lv'],q.get('rel_db',0)); continue
        o.append(dict(t=q['time'],e=q['time']+q['held'],p=int(q['pitch']),lv=q.get('rel_db',0),s=q['sound']))
    return sorted(o,key=lambda q:q['t'])
