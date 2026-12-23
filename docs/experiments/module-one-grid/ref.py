"""whole-track evidence on grid.py's own grid: for building the answer list"""
import sys; from ship import *
def allev(k,g):
    y,z=load(k); t0,ibi=g['beat0'],60/g['bpm']; X=G.beat_levels(y,max(t0,0),ibi); n=len(X); f=np.clip(np.round((t0+np.arange(n)*ibi)*50).astype(int),2,len(z['fb'])-3)
    P={}
    for q in('fd','sd'): P[q]=1/(1+np.exp(-np.max([z[q][f+j] for j in range(-2,3)],0)))
    return X,P['fd'],P['sd'],g
if __name__=='__main__':
    a,n,S=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]; O=S+'_ev'; os.makedirs(O,exist_ok=True)
    for i,f in enumerate(sorted(glob.glob(S+'/*.pkl'))):
        k=os.path.basename(f)[:-4]; o=f'{O}/{k}.pkl'
        if i%n!=a or os.path.exists(o): continue
        g=pickle.load(open(f,'rb'))
        if g: pickle.dump(allev(k,g),open(o,'wb'))
