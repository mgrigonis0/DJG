import json,subprocess,sys,numpy as np,soundfile as sf,librosa; sys.path.insert(0,'/home/user/w/own'); from spots import spots
I=[]; todo=sys.argv[1:]
for v in todo:
    f=f'v7/r/{v}2.json'; subprocess.run([sys.executable,'/home/user/djg/docs/experiments/track-rebuild/play.py',f,f'rb/{v}.wav'],check=True,cwd='/home/user/w')      # reads the file and nothing else
    S=spots(f); r=sf.read(f'rb/{v}.wav',dtype='float32')[0]; o,_=librosa.load(f'bg/{v}.mp3',sr=44100,mono=False)
    for n,s in enumerate(S):
        a,b=int(s['start']*44100),int(s['end']*44100); R=r[a:b]; O=o[:,a:b]; g=np.sqrt((O**2).mean()/(R**2).mean()); R=np.stack([R,R])*g; pk=max(abs(R).max(),abs(O).max()); k=min(1,.98/pk); e=dict(track=v,start=float(s['start']),end=float(s['end']),notes=int(s['notes']),hits=int(s['hits']),drums=int(s['drums'])); print(v,n,s,'gain dB',round(20*np.log10(g),1),'both turned down dB',round(20*np.log10(k),1))
        for nm,x in(('original',O),('rebuild',R)):
            x=x*k; w=abs(x).max(0); w=w[:len(w)//800*800].reshape(800,-1).max(1); e[nm]=[round(float(u),3) for u in w]; sf.write('/tmp/p.wav',x.T,44100); subprocess.run(['ffmpeg','-v','error','-y','-i','/tmp/p.wav','-b:a','256k',f'rb/page/{v}{n}_{nm}.mp3'],check=True)
        e['id']=f'{v}{n}'; I.append(e)
json.dump(I,open('rb/page/info.json','w'),separators=(',',':'))
