"""Scores grid.py on every downloadable track with a clear answer: python rescore.py PART N WORK_DIR OUT
Downloads what is missing (as auditions.py), one json line a track. Sums: python rescore.py OUT_0 OUT_1 ..."""
import os
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMBA_NUM_THREADS='1')
import csv, io, json, sys, zipfile


def answers():
    out = []
    for f, s in (('answers', 'first set'), ('answers-fresh', 'fresh 1'), ('answers-fresh2', 'fresh 2')):
        for r in csv.DictReader(open(f'{os.path.dirname(os.path.abspath(__file__))}/{f}.csv')):
            if r['track'][0] == 'x' and r.get('clear', '1') == '1': out.append((r['track'], s, r))
    return out


def run(part, n, work, out):
    from auditions import Remote, URL                                                    # puts pipeline/ on the path
    import librosa, soundfile as sf
    from grid import AWAY, CLEAR, HEARD, find_grid
    z = zipfile.ZipFile(io.BufferedReader(Remote(URL), 1 << 20)); names = {os.path.basename(i.filename): i for i in z.infolist()}
    with open(out, 'w') as o:
        for k, s, r in answers()[part::n]:
            p = f'{work}/{k[1:]}.mp3'
            if not os.path.exists(p):
                data = z.read(names[k[1:] + '.mp3'])
                with open(p, 'wb') as f: f.write(data)
            y, sr = sf.read(p, dtype='float32', always_2d=True); y = y.mean(1)
            if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050, res_type='soxr_hq')
            g = find_grid(y[:22050 * 600]); d = dict(track=k, set=s)
            if g:
                ib = 60 / float(r['bpm']); one = float(r['grid_beat0_s']) + int(r['one']) * ib
                x = (g['first'] - one) / ib
                d.update(right=round(x) % 4 == 0, before=bool(g['steady'] and g['margin'] >= CLEAR and g['on_grid'] >= HEARD),
                         sure=bool(g['sure']), away=g['away'], bpm=round(g['bpm'], 3), answer=float(r['bpm']), slices=g['slices'])
            o.write(json.dumps(d) + '\n'); o.flush()


def total(files):
    R = [json.loads(l) for f in files for l in open(f)]
    for s in ('first set', 'fresh 1', 'fresh 2', None):
        q = [r for r in R if s in (None, r['set'])]
        print(s or 'all', len(q), 'right', sum(r.get('right', False) for r in q), '| sure before', sum(r.get('before', False) for r in q),
              'wrong', sum(r.get('before', False) and not r['right'] for r in q), '| sure now', sum(r.get('sure', False) for r in q),
              'wrong', sum(r.get('sure', False) and not r['right'] for r in q))
    for r in R:
        if not r.get('right') or r['away'] or r['sure'] != r['before']: print(r)


if __name__ == '__main__':
    if sys.argv[1].isdigit(): run(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:5])
    else: total(sys.argv[1:])
