"""an instrument heard on its own clearly sounds in another octave than its label: move the label. Same rule for every song"""
import sys,json,os; sys.path.insert(0,'/home/user/w/v5')
import numpy as np,soundfile as sf,librosa
sys.argv=['x']; from analyse import note_net; from truths import SETS
from concurrent.futures import ProcessPoolExecutor
def one(n):
    F=[f for f in (f'/home/user/w/ref/ex/{n}.truth.json',f'/home/user/w/ref/ex/{n}_b.truth.json') if os.path.exists(f)]; D=json.load(open(F[0])); o={}
    if 'fixed' in D: return n,'done'
    for s in D['info']:
        L=[q for q in D['notes'] if q['sound']==s and q['held']>.07]
        if len(L)<4: continue
        y,sr=sf.read(f'/home/user/w/ref/ms/x/{n}/{n}_{s}.flac',dtype='float32',start=int(D['start']*44100),stop=int((D['start']+60)*44100)); y=y if y.ndim==1 else y.mean(1); r=librosa.resample(y,orig_sr=44100,target_sr=22050); r*=.5/(np.percentile(abs(r),99.5)+1e-9); note,_,_=note_net(r); R=[]
        for q in L:
            i=max(0,int(round(q['time']*22050/256))); a=note[i:i+max(3,min(30,int(q['held']*86)))]
            if len(a): R.append([a[:,p].mean() if 0<=(p:=q['pitch']-21+d)<88 else 0 for d in(-24,-12,0,12,24)])
        m=np.mean(R,0); b=int(m.argmax())
        if m[b]>m[2]+.25: o[s]=(-24,-12,0,12,24)[b]
    for f in F:
        D=json.load(open(f)); D['fixed']=o
        for q in D['notes']: q['pitch']+=o.get(q['sound'],0)
        json.dump(D,open(f,'w'))
    return n,o
if __name__=='__main__':
    with ProcessPoolExecutor(4) as x:
        for r in x.map(one,SETS['DEV']+SETS['VAL']+SETS['FIN']): print(*r)
