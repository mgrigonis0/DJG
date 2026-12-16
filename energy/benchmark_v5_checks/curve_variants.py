import pickle,numpy as np,importlib.util
s=importlib.util.spec_from_file_location('v5','/mnt/project-files/energy/benchmark_v5_checks/energy_v5_candidate.py'); en=importlib.util.module_from_spec(s); s.loader.exec_module(en)
F=pickle.load(open('/tmp/cache/feats.pkl','rb')); T=pickle.load(open('/tmp/cache/timbre.pkl','rb')); AR=pickle.load(open('/tmp/cache/arr2.pkl','rb'))
def curve(f,kick,gate,tense,kw):
    n=min(len(kick),len(f['loud'])); kick=kick[:n]; num=0; den=0
    for a,w in en.WEIGHTS.items():
        v=en.scale(f[a][:n],*en.ANCHORS[a])
        if a in tense: v=v*((1-gate)+gate*kick)
        num=num+w*v; den+=w
    num=num+kw*kick; den+=kw
    return 1+9*en._smooth(num/den,en.CURVE_SMOOTH_S)
def natural(c,k):
    k=np.convolve(k,np.ones(4)/4,'same')[:len(c)]; absent=k<0.12; n=len(c); dips=[];rises=[];i=0
    while i<n:
        if absent[i]:
            j=i
            while j<n and absent[j]: j+=1
            if j-i>=24 and i>16 and j<n-16:
                dips.append(np.mean(c[max(0,i-48):i-8])-np.mean(c[i+8:j-4] if j-i>16 else c[i:j]))
                rises.append(np.mean(c[j:j+16])-np.mean(c[max(i,j-16):j]))
            i=j
        else: i+=1
    return dips,rises
nat={}
for key,(f,_b) in F.items():
    if key.startswith('merp'): continue
    f=dict(f); k=f['kick']; fl=np.asarray(T[key]['flat_floor'])[:len(f['flat'])]; f['flat']=np.pad(fl,(0,len(f['flat'])-len(fl)),mode='edge'); nat[key]=(f,k)
TEN=en.TENSE
V={'now (gate 0.5)':(0.5,TEN,0.15),'gate 0.75':(0.75,TEN,0.15),'gate 1.0':(1.0,TEN,0.15),
   'gate 0.5 + pulse is tension':(0.5,TEN+('pulse',),0.15),'gate 0.75 + pulse':(0.75,TEN+('pulse',),0.15),'gate 1.0 + pulse':(1.0,TEN+('pulse',),0.15)}
for name,(g,t,kw) in V.items():
    D=[];R=[]
    for f,k in nat.values():
        d,r=natural(curve(f,k,g,t,kw),k); D+=d; R+=r
    D=np.array(D);R=np.array(R)
    ok=0;gaps=[]
    for key,(f,k,_) in AR.items():
        c=curve(f,k,g,t,kw); n=int(32/en.STEP_S); e=8; m=[c[i*n+e:(i+1)*n-e].mean() for i in range(3)]
        ok+=m[2]>m[1]>m[0]; gaps.append((m[2]-m[1],m[1]-m[0]))
    gaps=np.array(gaps)
    print(f'{name:30s} natural: dip>=1 {np.mean(D>=1):.2f} rise>0 {np.mean(R>0):.2f} (n={len(D)}) | arrangement: order ok {ok}/24, drop-build {np.median(gaps[:,0]):+.2f}, build-breakdown {np.median(gaps[:,1]):+.2f}')
print('kick read in drop / build / breakdown (median):',np.round(np.median([[k[i*64+8:(i+1)*64-8].mean() for i in (2,1,0)] for f,k,_ in AR.values()],0),2))
