import sys,os,numpy as np; sys.path.insert(0,'/home/user/w/v6'); A=sys.argv; sys.argv=['x']; from analyse import note_net; import soundfile as sf,librosa; from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,'/home/user/w/own'); import score
def job(k):
    o=f'/home/user/w/own/bp_{k}.npy'
    if not os.path.exists(o):
        y=librosa.resample(sf.read(f'/home/user/w/syn/syn{k:03d}.wav',dtype='float32')[0].mean(1),orig_sr=44100,target_sr=22050); y=y*.5/(np.percentile(abs(y),99.5)+1e-9); np.save(o,note_net(y)[1])
if __name__=='__main__':
    with ProcessPoolExecutor(4) as x: list(x.map(job,score.DEV+score.FINAL+score.HOUSE+score.WIDE))
    score.report('BasicPitch',lambda k:np.load(f'/home/user/w/own/bp_{k}.npy'))
