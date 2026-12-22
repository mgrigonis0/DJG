import sys, os, json, glob, time
sys.path.insert(0, '/home/user/beatfix'); import fix; fix.install()
sys.path.insert(0, '/home/user/djg/pipeline'); import djg_fast
jobs = [(f, f'fma{i:02d}') for i, f in enumerate(sorted(glob.glob('/mnt/project-files/energy/test_tracks_fma/*.mp3')))]
jobs += [(glob.glob(f'/mnt/project-files/uploads/hearth/{u}*')[0], 'own_' + u) for u in ['5e2d8df7','bfa5f4ce','688044aa','efced297','dc1da3ac','6cf39823','0bf5c893','77205119','f892e413','ed2e3eff','4ba8e721','ca4a68fe','c9600174','ed676072']]
part, np_ = int(sys.argv[1]), int(sys.argv[2]); os.makedirs('raw2', exist_ok=True)
for i, (f, k) in enumerate(jobs):
    if i % np_ != part or os.path.exists(f'raw2/{k}.json'): continue
    fix.LOG.clear(); t0 = time.time(); r = djg_fast.analyse_track(f)['raw']; r['name'] = os.path.basename(f)
    r['fixlog'] = {k_: (v if not isinstance(v, float) else round(v, 3)) for k_, v in fix.LOG.items()}
    json.dump(r, open(f'raw2/{k}.json', 'w')); print(k, round(r['bpm'], 2), r['fixlog'], round(time.time() - t0, 1), flush=True)
