"""The grid module's own output, as a file: python grid_out.py track.mp3 grid.json"""
import sys, json, librosa, numpy as np
sys.path.insert(0, '/home/user/w/grid/pipeline')
import grid as G
y, sr = librosa.load(sys.argv[1], sr=None, mono=False); y = np.atleast_2d(y); m = librosa.load(sys.argv[1], sr=22050)[0]
s = librosa.resample(y[0], orig_sr=sr, target_sr=22050)
if (m ** 2).mean() < .3 * (s ** 2).mean(): m = s                    # the sides cancel out when summed
g = G.find_grid(m)
json.dump([] if g is None else [dict(time=round(g['first'], 4), bpm=round(g['bpm'], 3), sure=bool(g['sure']))], open(sys.argv[2], 'w'))
