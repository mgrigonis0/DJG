import sys,numpy as np; sys.path.insert(0,'/home/user/w/own'); import score,torch; from net import *; torch.set_num_threads(4)
def load(tag,c,**k): m=Listener(c,**k); m.load_state_dict(torch.load(f'/home/user/w/own/{tag}.pt')); m.eval(); return m
def hear(m,k,d=0):
    X=np.load(f'/home/user/w/own/x/syn{k:03d}.npz')['X'].astype(np.float32); 
    if d: X=np.roll(X,3*d,1)
    with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16): O=m(((torch.from_numpy(X)[None]-110)/45).to(memory_format=torch.channels_last))[0].float().sigmoid().numpy()
    return np.roll(O,-d,1) if d else O
if __name__=='__main__':
    for tag in('a1','a2'):
        m=load(tag,56)
        for nm,S in(('heard before',range(2000,2200,8)),('never heard',range(3000,3200,8))): R=score.table(lambda k:hear(m,k)[0].T,list(S)); b=int(score.f1(R)[0].argmax()); print(tag,nm,score.THS[b],score.line(R,b),flush=True)
    A={k:np.load(f'/home/user/w/own/a1_{k}.npy')[0].T for k in score.DEV}; B={k:np.load(f'/home/user/w/own/a2_{k}.npy')[0].T for k in score.DEV}
    for nm,f in(('a1',lambda k:A[k]),('a2',lambda k:B[k]),('mean a1 a2',lambda k:(A[k]+2*B[k])/3),('a2 shifted too',lambda k:(B[k]*2+hear(m,k,1)[0].T+hear(m,k,-1)[0].T)/4)): R=score.table(f,score.DEV); b=int(score.f1(R)[0].argmax()); print(nm,score.THS[b],score.line(R,b),flush=True)
