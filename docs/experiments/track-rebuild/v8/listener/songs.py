import sys,numpy as np; sys.path.insert(0,'/home/user/w/own'); import score,torch,os,json; from net import *; torch.set_num_threads(4)
tag,c=sys.argv[1],int(sys.argv[2]); S=getattr(score,sys.argv[3]); m=Listener(c,more=eval(__import__("os").environ.get("MORE","()"))); m.load_state_dict(torch.load(f'/home/user/w/own/{tag}.pt')); m.eval()
G={900+i:q for i,q in enumerate(sorted([q for q in json.load(open('/home/user/w/cc0/oga/good.json')) if q['author']!='Tozan' and q['sec']>=20],key=lambda q:q['mid']))}
for k in S:
    X=np.load(f'/home/user/w/own/x/syn{k:03d}.npz')['X']
    with torch.no_grad(): O=m((torch.from_numpy(X.astype(np.float32))[None]-110)/45)[0].sigmoid().numpy()
    np.save(f'/home/user/w/own/{tag}_{k}.npy',O); T=score.truth(k); r=[]
    for f,h in((np.load(f'/home/user/w/own/bp_{k}.npy'),.6),(O[0].T,.4)):
        t,p,s=score.peaks(f); g=s>h; ok,u=score.match(T[:,0],T[:,1],t[g],p[g],1); r+=[round(100*ok.mean()),round(100*(~u).mean())]
    print(k,G.get(k,{}).get('title','')[:30],'notes',len(T),'| Basic Pitch found/false',*r[:2],'| ours',*r[2:],flush=True)
