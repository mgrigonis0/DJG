"""python3 make3.py blue=new.json,old.json ari=new.json,old.json : the same six spots, original, new and previous rebuild"""
import json,subprocess,sys,numpy as np,soundfile as sf,librosa
OLD=json.load(open('rb/page/info.json')); I=[]
db=lambda x:round(float(20*np.log10(x)),1)
for arg in sys.argv[1:]:
    v,f=arg.split('='); F=dict(zip(('rebuild','before'),f.split(','))); r={}; J={}
    for nm,p in F.items():
        subprocess.run([sys.executable,'/home/user/djg/docs/experiments/track-rebuild/play.py',p,f'rb/{v}_{nm}.wav'],check=True); r[nm]=sf.read(f'rb/{v}_{nm}.wav',dtype='float32')[0]; J[nm]=json.load(open(p))      # play.py reads the file and nothing else
    o,_=librosa.load(f'bg/{v}.mp3',sr=44100,mono=False)
    for q in [q for q in OLD if q['track']==v]:
        a,b=int(q['start']*44100),int(q['end']*44100); O=o[:,a:b]; X={'original':O}
        for nm in r: R=r[nm][a:b]; X[nm]=np.stack([R,R])*np.sqrt((O**2).mean()/(R**2).mean())
        k=min(1,.98/max(abs(x).max() for x in X.values())); c=lambda nm:sum(q['start']<=n['time']<q['end'] for n in J[nm]['notes'])
        e={x:q[x] for x in('track','start','end','hits','id')}; e['notes'],e['notes_before']=c('rebuild'),c('before'); print(e,'all three turned down dB',db(k),'loudness match dB',{nm:db(np.sqrt((O**2).mean()/(r[nm][a:b]**2).mean())) for nm in r})
        for nm,x in X.items():
            x=x*k; w=abs(x).max(0); w=w[:len(w)//800*800].reshape(800,-1).max(1); e[nm]=[round(float(u),3) for u in w]; sf.write('/tmp/p.wav',x.T,44100); subprocess.run(['ffmpeg','-v','error','-y','-i','/tmp/p.wav','-b:a','256k',f"rb/page2/{q['id']}_{nm}.mp3"],check=True)
        I.append(e)
json.dump(I,open('rb/page2/info.json','w'),separators=(',',':'))
