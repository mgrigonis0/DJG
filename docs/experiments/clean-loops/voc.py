import json,sys,os,numpy as np,soundfile as sf,onnxruntime as o
name=sys.argv[1]; D=json.load(open(f'an/{name}.loops.json')); y,sr=sf.read(f'tr/{name}.wav',dtype='float32'); N=343980; ib,T0=D['ib'],D['T0']
so=o.SessionOptions(); so.intra_op_num_threads=4; S=o.InferenceSession('dm/v.onnx',so,providers=['CPUExecutionProvider'])
iv=sorted((T0+(r['s']-4)*ib,min(D['dur'],T0+(r['s']+r['L']+4)*ib)) for r in json.load(open(f'an/{name}.pick.json')))
out=np.zeros_like(y); W=np.zeros(len(y),'f4'); w=np.clip(np.minimum(np.arange(N),np.arange(N)[::-1])/(.5*sr),1e-3,1).astype('f4'); e=0
for a,b in iv:
    a=max(a,e)
    while a<b-.05:
        i=max(0,min(int((a-.4)*sr),len(y)-N)); st=S.run(None,{'mix':y[i:i+N].T[None]})[0][0,3].T; out[i:i+N]+=st*w[:,None]; W[i:i+N]+=w; a=i/sr+7.4
    e=max(e,a)
out/=np.maximum(W,1e-3)[:,None]; np.savez(f'an/{name}.voc.npz',v=(out*32767).clip(-32768,32767).astype('i2'),c=W>0); print(name,round(float((W>0).mean()),2),flush=True)
