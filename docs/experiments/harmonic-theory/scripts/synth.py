from proto import *
TRI={'':[0,4,7],'m':[0,3,7],'dim':[0,3,6]}
def chord(root,q,bass=True,lvl=1.):
    v=np.zeros(36)
    for i in TRI[q]: v[12+(root+i)%12]=lvl
    if bass: v[root%12]=lvl
    return v/v.sum()
KP=kern()   # physical: bass at C2, mid C4, high C5, bass-bass on
def rho(w,K): return w@K@w/(w.sum()**2)
A=chord(0,'')
print('A = C major (bass C).  B chord ->  current score s | added roughness (app kernel / physical w/ bass) | harmonicity mix vs avg')
for name,(r,q) in {'C (same)':(0,''),'Am (=Am7)':(9,'m'),'Em (=Cmaj7)':(4,'m'),'G (=Cmaj9)':(7,''),'F (avoid F over E)':(5,''),'Dm (=Dm9/C cluster)':(2,'m'),'Bdim':(11,'dim'),'Fm (borrowed)':(5,'m'),'D (II, F#)':(2,''),'Bb (bVII)':(10,''),'Ab (bVI)':(8,''),'Db (bII)':(1,''),'F# (tritone)':(6,'')}.items():
    B=chord(r,q);M=(A+B)/2
    Ka=KS/12  # not used
    r_app=rho(M,K0)-.5*(rho(A,K0)+rho(B,K0))
    r_phy=rho(M,KP)-.5*(rho(A,KP)+rho(B,KP))
    h=harmonicity(fold(M))-.5*(harmonicity(fold(A))+harmonicity(fold(B)))
    print(f'{name:22s} s={cur_s(A,B):5.1f} | dR_app={r_app:+.3f} dR_phys={r_phy:+.3f} | dH={h:+.3f}')
