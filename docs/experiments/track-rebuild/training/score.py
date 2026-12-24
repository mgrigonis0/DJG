"""python score.py found.json|.pk song [-v] : found, missed, invented against the MIDI"""
import sys,json,pickle,collections,numpy as np
E='/home/user/w/ref/ex/'
def load(f): return [dict(t=q['time'],e=q['time']+q['held'],p=q['pitch'],sure=q['sure']) for q in json.load(open(f))['notes']] if f.endswith('.json') else [dict(t=float(q['t']),e=float(q['e']),p=int(q['p']),sure=bool(q['sure'])) for q in pickle.load(open(f,'rb'))['N']]
def score(B,n,quiet=-22,rel=.35):
    D=json.load(open(E+n+'.truth.json')); T=[q for q in D['notes'] if q['time']>-.05]; al=D['notes']; o=collections.Counter(); why=collections.Counter(); used=set(); by=collections.defaultdict(lambda:[0,0])
    t=np.array([q['time'] for q in al]); e=t+np.array([q['held'] for q in al]); p=np.array([q['pitch'] for q in al]); kinds=[]
    for q in B:
        on=(t-.1<q['t'])&(q['t']<e+rel); d=q['p']-p[on]; k='exact' if (d==0).any() else 'octave' if (d%12==0).any() else 'wrong'; o[k]+=1; o[k+'_sure']+=q['sure']; o[k+'_time']+=q['e']-q['t']; kinds.append(k)
        if k=='wrong':
            m={int(v) for v in d}; r='3rd/6th partial' if m&{19,31,7} else '5th partial' if m&{28,40} else '7th partial' if m&{34} else 'sub (note below)' if m&{-19,-28,-7,-31} else 'semitone' if m&{1,-1,2,-2,11,13,-11,-13} else 'nothing sounding' if not m else 'other'; why[r]+=1
    bt=np.array([q['t'] for q in B] or [-9.]); be=np.array([q['e'] for q in B] or [-9.]); bp=np.array([q['p'] for q in B] or [-99])
    for q in T:
        loud=q['rel_db']>quiet; near=abs(bt-q['time'])<.09; over=(bt<q['time']+min(.12,q['held']))&(be>q['time']+.05); ex=(near&(bp==q['pitch'])).any(); nm=((near|over)&((bp-q['pitch'])%12==0)).any()
        o['n']+=1; o['f']+=ex; o['fn']+=nm; o['nl']+=loud; o['fl']+=ex and loud; o['fnl']+=nm and loud; b=by[q['sound']]; b[0]+=ex; b[1]+=1
    return o,why,by,kinds
def line(o): r=o['exact']+o['octave']+o['wrong']; return f"found {o['f']}/{o['n']} ({100*o['f']/max(1,o['n']):.0f}%) loud {100*o['fl']/max(1,o['nl']):.0f}% | name heard {100*o['fn']/max(1,o['n']):.0f}% loud {100*o['fnl']/max(1,o['nl']):.0f}% | reported {r}, wrong name {o['wrong']} ({100*o['wrong']/max(1,r):.1f}%, sure {o['wrong_sure']}, time {100*o['wrong_time']/max(.01,o['exact_time']+o['octave_time']+o['wrong_time']):.1f}%), wrong octave {o['octave']} ({100*o['octave']/max(1,r):.0f}%)"
if __name__=='__main__':
    tot=collections.Counter(); W=collections.Counter(); v='-v' in sys.argv
    for a in [a for a in sys.argv[2:] if a!='-v']:
        try: B=load(sys.argv[1].replace('%',a))
        except Exception as x: print(a,'missing',x); continue
        o,w,by,_=score(B,a); tot+=o; W+=w; print(f'{a[:16]:16}',line(o))
        if v: print('      ',{k:f'{x}/{y}' for k,(x,y) in by.items()},dict(w))
    print('ALL             ',line(tot)); print('   why wrong:',dict(W.most_common()))
