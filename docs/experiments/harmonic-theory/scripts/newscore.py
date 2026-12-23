from feats import *
# weights fitted on listener ratings (Bowling 2018 chords split in two parts), leave-one-chord-out r=.73-.82
W=dict(Dx=-1.47,own=-2.68,Hmix=1.37)
TRI={'':[0,4,7],'m':[0,3,7]}
def chord(root,q='',bass=True):
    v=np.zeros(36)
    for i in TRI[q]: v[12+(root+i)%12]=1
    if bass: v[root%12]=1
    return v
def raw(a,b):
    f=feats(a,b);return sum(W[k]*f[k] for k in W),f
r_same=raw(chord(0),chord(0))[0];r_bad=raw(chord(0),chord(1))[0]
def new_s(a,b,lo=r_bad,hi=r_same):
    r,f=raw(a,b);return float(np.clip(5+90*(r-lo)/(hi-lo),0,100)),f
if __name__=='__main__':
    A=chord(0)
    for name,(r,q) in {'C (same)':(0,''),'Am (=Am7)':(9,'m'),'Em (=Cmaj7)':(4,'m'),'G (=Cmaj9)':(7,''),'F (F over E)':(5,''),'Dm (cluster)':(2,'m'),'Fm':(5,'m'),'D (F#)':(2,''),'Bb':(10,''),'Ab':(8,''),'Db':(1,''),'F#':(6,'')}.items():
        B=chord(r,q);s,f=new_s(A,B);print(f'{name:14s} new {s:5.1f}  today {cur_s(A/A.sum(),B/B.sum()):5.1f}')
