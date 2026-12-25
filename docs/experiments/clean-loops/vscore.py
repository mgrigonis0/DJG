"""is a voice sounding across the edges of a loop, and does the loop carry it on? Writes an/NAME.voc.json for every loop inside the separated parts"""
import json,sys,numpy as np,soundfile as sf
n=sys.argv[1]; D=json.load(open(f'an/{n}.loops.json')); z=np.load(f'an/{n}.voc.npz'); c=z['c']; y,sr=sf.read(f'tr/{n}.wav',dtype='float32')
H=441; v=(z['v'].astype('f4')/32767).mean(1); m=y.mean(1); T0,ib=D['T0'],D['ib']
k=len(m)//H; e=lambda x:np.convolve((x[:k*H].reshape(k,H)**2).mean(1),np.ones(3)/3,'same')
ev=10*np.log10(e(v)+1e-9); ref=np.percentile(10*np.log10(e(m)+1e-9),95)
on=ev>ref-24                                    # voice plainly audible
w=np.hanning(4096)
def spec(b):                                    # half a beat of voice from beat b
    i=int((T0+b*ib)*sr); S=0
    for j in range(0,max(1,int(ib*sr/2)-2048),2048): S=S+abs(np.fft.rfft(v[i+j:i+j+4096]*w))[10:600]
    return S
through=lambda b:(lambda i:float(on[i-5:i+6].mean()>.95)*float(np.clip((ev[i-5:i+6].min()-(ref-26))/12,0,1)))(int((T0+b*ib)*100))
O={}
for r in D['loops']:
    s,E=r['s'],r['s']+r['L']; a,b=T0+(s-1)*ib,T0+(E+1)*ib
    if s<1 or not c[int(a*sr):int(b*sr)].all(): continue
    A,B=spec(s),spec(E); like=float((A*B).sum()/np.sqrt((A*A).sum()*(B*B).sum()+1e-12)); p,q=through(E),through(s)
    O[f"{s}_{r['L']}"]=dict(cut=round(max(p,q)*(1-like),2),end=round(p,2),start=round(q,2),like=round(like,2),share=round(float(on[int((T0+s*ib)*100):int((T0+E*ib)*100)].mean()),2))
json.dump(O,open(f'an/{n}.voc.json','w')); print(n,len(O))
