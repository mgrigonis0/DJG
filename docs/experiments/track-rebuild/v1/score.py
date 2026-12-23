import json,sys,numpy as np
A=json.load(open(sys.argv[1]));B=json.load(open(sys.argv[2]))
T=lambda R,b,t:R['grid'][0]['time']+((b-1)*4+t-1)*60/R['grid'][0]['bpm']
def match(a,b,tol=.05):
    used=set();d=[]
    for x in a:
        c=[(abs(x-y),i) for i,y in enumerate(b) if i not in used and abs(x-y)<tol]
        if c: q=min(c);used.add(q[1]);d.append(b[q[1]]-x)
    return len(d),(np.median(d)*1000 if d else 0),(np.percentile(np.abs(d),90)*1000 if d else 0)
print('drums true->found'); 
for s in A['drums']['sounds']:
    a=[T(A,h[0],h[1]) for h in A['drums']['hits'] if h[2]==s['id']]
    print(s['id'],len(a),{q['id']:(len([1 for h in B['drums']['hits'] if h[2]==q['id']]),*[round(v,1) for v in match(a,[T(B,h[0],h[1]) for h in B['drums']['hits'] if h[2]==q['id']])]) for q in B['drums']['sounds']})
nb=[(T(B,q['bar'],q['beat']),q['pitch'],q) for q in B['notes']];hit=set();
for s in A['sounds']:
    n=[(T(A,q['bar'],q['beat']),q['pitch'],q) for q in A['notes'] if q['sound']==s['id']];f=0;dt=[];dl=[];dv=[];lab={}
    for t,p,q in n:
        c=[(abs(t-u),i) for i,(u,r,_) in enumerate(nb) if r==p and abs(t-u)<.08]
        if c: i=min(c)[1];hit.add(i);f+=1;dt.append(nb[i][0]-t);dl.append(nb[i][2]['beats']-q['beats']);dv.append(nb[i][2]['db']-q['db']);l=nb[i][2]['sound'];lab[l]=lab.get(l,0)+1
    print(s['id'],'found %d/%d'%(f,len(n)),'dt %.1f dlen %.2f dlevel %.1f'%(np.median(dt)*1000,np.median(dl),np.median(dv)) if f else '',lab)
ex=[nb[i][2] for i in range(len(nb)) if i not in hit];print('extra notes',len(ex),'sure',sum(q['sure'] for q in ex),'of',len(nb));
from collections import Counter
print('extra by pitch',Counter((q['note']) for q in ex).most_common(14))
print('extra by beat',Counter(round(q['beat']*2)/2 for q in ex).most_common(9))
print([ (q['bar'],q['beat'],q['beats'],q['note'],q['db'],q['sure']) for q in ex[::max(1,len(ex)//14)]])
