"""cut the picked loops: 4 beats of run-up, then two passes with the jump baked in; check the jump and write data.json"""
import json,sys,os,subprocess,numpy as np,soundfile as sf
names=[l.strip() for l in open('names')]; os.makedirs('site/a',exist_ok=True); T=[]
TI={'Back_To_Jazz':('Back To Jazz','Sometimes Jah'),'Devotion_Origina':('Devotion (Original Mix)','Lance Savali'),'I_Felt_Love':('I Felt Love','Blue Hawaii'),'I_Go':('I Go','Peggy Gou'),'Loos':('Loos','Ari Bald'),'Lowrider':('Lowrider','Voigtmann'),'Petu_Masalo_Remi':('Petu (Masalo Remix)','Palms Trax & Nonku Phiri'),'Right_Here_Right':('Right Here! Right Now!','Shinichiro Yokota')}
d,f=int(.005*44100),int(.004*44100)
for n in names:
    D=json.load(open(f'an/{n}.loops.json')); y,sr=sf.read(f'tr/{n}.wav',dtype='float32'); T0,ib=D['T0'],D['ib']; V=json.load(open(f'an/{n}.voc.json')); L=[]
    pk=json.load(open(f'an/{n}.pickv.json')); G=np.array(D['grp'])
    m=np.abs(y).max(1); k=len(m)//360; w=np.sqrt((y.mean(1)[:k*360].reshape(360,k)**2).mean(1)); w/=w.max()
    for i,r in enumerate(pk,1):
        a=int(round((T0+r['s']*ib)*sr))-d; P=int(round(r['L']*ib*sr)); u=int(round(4*ib*sr)); one=y[a:a+P].copy(); g=np.linspace(0,1,f)[:,None]
        one[-f:]=y[a+P-f:a+P]*(1-g)+y[a-f:a]*g
        x=np.vstack([y[max(0,a-u):a],one,one,one[:int(.2*sr)]]); up=min(u,a)
        j=up+P; step=np.abs(np.diff(x,axis=0)).max(1); click=step[j-f-4:j+4].max()/(np.percentile(np.abs(np.diff(y[a:a+P],axis=0)).max(1),99.9)+1e-6)
        fn=f'a/{n}-{i}.mp3'; sf.write('/tmp/w/x.wav',x,sr); subprocess.run(['ffmpeg','-v','error','-y','-i','/tmp/w/x.wav','-b:a','192k',f'site/{fn}'],check=True)
        q=subprocess.run(['ffmpeg','-v','error','-i',f'site/{fn}','-f','f32le','-ac','2','-ar','44100','-'],capture_output=True).stdout; q=np.frombuffer(q,'f4').reshape(-1,2)
        A=up+P//2; e1,e2=q[A-500:A+500],q[A+P-500:A+P+500]; codec=10*np.log10(((e1-e2)**2).mean()/((e1**2).mean()+1e-9)+1e-9)
        v=V[f"{r['s']}_{r['L']}"]; t=T0+r['s']*ib; pos=r['s']%4+1
        N=[]
        N.append('the track repeats itself exactly here' if r['nxt']<.5 else 'the track nearly repeats itself here' if r['nxt']<1.7 else 'what came next in the track is close to the start' if r['nxt']<3 else 'what came next in the track differs from the start')
        N.append('no vocal' if v['share']<.06 else ('vocal cut at the jump' if v['cut']>.3 else 'vocal runs over the jump and carries on' if max(v['end'],v['start'])>.3 else 'vocal inside the loop, not cut'))
        if r['low']<-14: N.append('little or no kick and bass')
        if r['one']>2.4 or r['hi']>3: N.append(f"some sounds change around beat {r['one_at']+1}")
        L.append(dict(f=fn,n=i,L=r['L'],s=round(t,2),beat=pos,run=up/sr,len=P/sr,grade=round(r['total']),note=N,x=round(t/D['dur'],4),w=round(r['L']*ib/D['dur'],4)))
        print(n,i,r['L'],f"{int(t//60)}:{t%60:05.2f} b{pos} tot={r['total']:.0f} nxt={r['nxt']} bef={r['bef']} seam={r['seam']} one={r['one']}@{r['one_at']+1} hi={r['hi']} low={r['low']} mid={r['mid']} voc={v} click={click:.2f} codec={codec:.0f}dB")
    T.append(dict(t=TI[n][0],a=TI[n][1],bpm=round(60/ib),dur=D['dur'],w=[round(float(q),2) for q in w],loops=L))
json.dump(T,open('site/data.json','w'),ensure_ascii=False)
