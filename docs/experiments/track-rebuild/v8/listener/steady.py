import pickle,glob,sys,numpy as np; sys.path.insert(0,'own'); import score
def feats(q):
    f=[]
    for nm in('o2','o4','o8'):
        if nm in q:
            o=q[nm]; z=o[6:-6] if len(o)>16 else o; core=o[8:-9] if len(o)>21 else z; d=np.diff(o[6:-6]) if len(o)>15 else np.diff(o); f+=[np.ptp(z),np.ptp(core),np.std(core),abs(np.median(core)),abs(core[-1]-core[0]),(abs(np.convolve(z,[1,0,0,0,-1],'valid'))>.35).mean() if len(z)>5 else 0]
        else: f+=[np.nan]*6
    return f
names=[a+b for a in('o2','o4','o8') for b in(' range',' core range',' core std',' off centre',' drift',' moving share')]
if __name__=='__main__':
    R=[]
    for f in glob.glob('st/9*.pk'):
        k=int(f[3:6]); T=score.truth(k)
        for q in pickle.load(open(f,'rb')): R.append([(((abs(T[:,0]-q['t'])<.06)&(T[:,1]==q['p'])).any()),q['e']-q['t'],q['p'],q['conf']]+feats(q))
    R=np.array(R,float); print(len(R),'notes, right',R[:,0].mean().round(2)); B=[]
    for v in('blue','ari'):
        for q in pickle.load(open(f'st/{v}.pk','rb')): B.append([v=='blue' and 50.5<q['t']<52.8 and q['p']>50,q['e']-q['t'],q['p'],q['conf']]+feats(q))
    B=np.array(B,float)
    for lo,hi in((0,.12),(.12,.25),(.25,9)):
        s=(R[:,1]>=lo)&(R[:,1]<hi)&(R[:,2]>=48)
        print('length',lo,hi,'n',s.sum(),'right',R[s,0].mean().round(2))
        for i,n in enumerate(names[:12]):
            x=R[s,4+i]; r=R[s,0]>0; ok=np.isfinite(x); print(f'   {n:18}right 50/90/97%',np.nanpercentile(x[r],[50,90,97]).round(2),'wrong 50/75/90%',np.nanpercentile(x[~r],[50,75,90]).round(2),'singer',np.round(B[(B[:,0]>0)&(B[:,1]>=lo)&(B[:,1]<hi),4+i],2))
