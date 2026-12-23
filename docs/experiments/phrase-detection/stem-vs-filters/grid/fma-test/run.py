import sys, os, json, glob, time
sys.path.insert(0, '/home/user/djg/pipeline')
import djg_fast
src = '/mnt/project-files/energy/test_tracks_fma'
files = sorted(glob.glob(src + '/*.mp3'))
part, nparts = int(sys.argv[1]), int(sys.argv[2])
for i, f in enumerate(files):
    if i % nparts != part: continue
    out = f'/home/user/fmatest/raw/{i:02d}.json'
    if os.path.exists(out): continue
    t0 = time.time(); r = djg_fast.analyse_track(f); raw = r['raw']; raw['name'] = os.path.basename(f)[:-4]
    json.dump(raw, open(out, 'w')); print(i, raw['name'], round(time.time() - t0, 1), flush=True)
