import glob, csv, re, numpy as np, json, sys
sys.path.insert(0, '/home/user/djg/pipeline'); import beatthis as B
ref = {x['id']: float(x['bpm']) for x in csv.DictReader(open('/mnt/project-files/energy/benchmark_house/fma_house_results_with_mik.csv'))}
meta = json.load(open('/mnt/project-files/energy/meta.json'))
names = sorted(glob.glob('/mnt/project-files/energy/test_tracks_fma/*.mp3'))
def rayleigh(t, w, bpms):
    Z = (w[None] * np.exp(2j * np.pi * t[None] * bpms[:, None] / 60)).sum(1) / w.sum(); return np.abs(Z)
def analyse(k):
    z = np.load(f'dump/{k}.npz'); BL, D = z['BL'], z['D']; have = BL > -49
    f = B._peaks(BL, have); t = f / 50; w = 1 / (1 + np.exp(-BL[np.round(f).astype(int)]))
    bpms = np.arange(60, 200.01, 0.1); R = rayleigh(t, w, bpms)
    ours = 60 / float(z['g'][1]) if len(z['g']) else 60 / float(z['ibi_lib'])
    net = bpms[np.argmax(R)]
    # downbeat peaks: median spacing in beats at our tempo
    fd = B._peaks(D, have); pd = 1 / (1 + np.exp(-D[np.round(fd).astype(int)])); fd = fd[pd > .5]
    dd = np.diff(fd / 50) * ours / 60; bpb = np.median(dd) if len(dd) else np.nan
    # share of downbeat gaps that are ~4 beats at our tempo
    four = np.mean(np.abs(dd - 4) < .4) if len(dd) else np.nan
    Rs = lambda b: float(rayleigh(t, w, np.array([b]))[0])
    return ours, net, bpb, four, Rs
for i, n in enumerate(names):
    k = f'fma{i:02d}'; rid = re.search(r'\[(\d+)\]', n).group(1); r = ref[rid]
    ours, net, bpb, four, Rs = analyse(k)
    flag = '  <-- mismatch' if abs(ours / r - 1) > .04 else ''
    print(f"{k} {n.split('/')[-1][:34]:34s} ours {ours:6.1f} ref {r:6.1f} netbest {net:6.1f} | beat-fit ours {Rs(ours):.2f} ref {Rs(r):.2f} | downbeats every {bpb:.2f} beats, {four:.0%} at 4{flag}")
for f in sorted(glob.glob('dump/own_*.npz')):
    k = f[5:-4]; u = k[4:]; r = next((v['bpm'] for kk, v in meta.items() if kk.startswith(u)), float('nan'))
    ours, net, bpb, four, Rs = analyse(k)
    print(f"{k} {'':34s} ours {ours:6.1f} ref {r:6.1f} netbest {net:6.1f} | beat-fit ours {Rs(ours):.2f} ref {Rs(r):.2f} | downbeats every {bpb:.2f} beats, {four:.0%} at 4")
