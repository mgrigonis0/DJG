import sys,json,glob,os,soundfile as sf,numpy as np; sys.path.insert(0,'/home/user/w/v5'); from truths import SETS
for n in SETS[__import__('sys').argv[1] if len(__import__('sys').argv)>1 else 'DEV']:
    for b in('','_b'):
        if not os.path.exists(f'/home/user/w/ref/ex/{n}{b}.truth.json'): continue
        a=json.load(open(f'/home/user/w/ref/ex/{n}{b}.truth.json'))['start']; y=0
        for f in glob.glob(f'/home/user/w/ref/ms/x/{n}/{n}_*.flac'):
            if 'drum' in f: continue
            x=sf.read(f,dtype='float32',start=int(a*44100),stop=int((a+60)*44100))[0]; x=x if x.ndim==1 else x.mean(1); y=y+x
        sf.write(f'/home/user/w/ref/ex/{n}{b}_nd.wav',y/abs(y).max()*.9,44100,subtype='FLOAT'); os.system(f'cp "/home/user/w/ref/ex/{n}{b}.grid.json" "/home/user/w/ref/ex/{n}{b}_nd.grid.json"')
