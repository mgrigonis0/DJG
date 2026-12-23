import sys,pickle; from ship import *; from ev import mel50
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def sheet(ks,out,S='../data/s2'):
    fig=plt.figure(figsize=(20,4.3*len(ks))); gs=fig.add_gridspec(len(ks)*2,5,height_ratios=[1,1.7]*len(ks),hspace=.28,wspace=.08,left=.02,right=.995,top=.985,bottom=.01)
    for r,k in enumerate(ks):
        g=pickle.load(open(f'{S}/{k}.pkl','rb')); X,pf,ps,_=pickle.load(open(f'{S}_ev/{k}.pkl','rb')); y,z=load(k); t0,ibi=g['beat0'],60/g['bpm']
        M=mel50(y[:int((t0+37*ibi)*22050)]); ax=fig.add_subplot(gs[2*r,:]); T=len(M)/50; ax.imshow(M.T,origin='lower',aspect='auto',extent=[0,T,0,128],cmap='magma')
        for i in range(37):
            x=t0+i*ibi; ax.axvline(x,c='c' if i%4==0 else 'w',lw=1.3 if i%4==0 else .4); 
            if i%2==0: ax.text(x,113,str(i),color='w',fontsize=8)
            p=pf[i] if i<len(pf) else 0; ax.plot([x,x],[0,p*60],c='lime',lw=3)
        ax.set_xlim(0,T); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{k} {g['bpm']:.2f} one={g['one']} big={cnt(pf)} sec={np.round(g['sections'],2)} snd={np.round(g['sound'],1)} start={(g['start']-t0)/ibi:.2f}",fontsize=10,pad=2)
        n=len(X); N=int(np.ceil(n/16)); ix=np.arange(n)%16
        for j,(nm,sel) in enumerate((('low',slice(0,3)),('mid',slice(3,9)),('himid',slice(9,18)),('high',slice(18,32)),('net',None))):
            a=fig.add_subplot(gs[2*r+1,j]); v=np.full(N*16,np.nan); v[:n]=X[:,sel].mean(1) if sel else np.maximum(pf,0)
            a.imshow(v.reshape(N,16),aspect='auto',cmap='viridis',interpolation='nearest',vmin=None if not sel else np.nanpercentile(v,3),vmax=None if not sel else np.nanpercentile(v,98)); a.set_xticks(range(16)); a.tick_params(labelsize=7,length=0,pad=1); a.set_yticks([])
            for q in (3.5,7.5,11.5): a.axvline(q,c='w',lw=.8)
    plt.savefig(out,dpi=60); plt.close()
def cnt(p,w=32):
    n=len(p); ix=np.arange(n)%4; s=''
    for a in range(0,n-w//2,w):
        v=np.array([p[a:a+w][ix[a:a+w]==q].mean() for q in range(4)]); o=np.sort(v); s+=str(v.argmax()) if o[-1]>.2 and o[-1]-o[-2]>.15 else '.'
    return s
if __name__=='__main__':
    ks=sys.argv[1:]
    for i in range(0,len(ks),4): sheet(ks[i:i+4],f'sh_{ks[i]}.png'); print(f'sh_{ks[i]}.png')
