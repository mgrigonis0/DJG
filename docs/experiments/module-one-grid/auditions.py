"""Clips to listen to: N random test tracks with module one's metronome (high click = the "1").

    python auditions.py OUT_DIR WORK_DIR [N] [SEED]

Picks from licences.csv, downloads each track from the big FMA zip by byte range, runs pipeline/grid.py as it is, and
writes one mp3 a track (opening, 1 s silence, middle; see clicks.py) plus auditions.csv. Tracks without a steady grid are
skipped and printed. Tracks marked unsure are kept."""
import csv, io, os, random, re, sys, zipfile
import librosa, requests, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '../../../pipeline')]
from clicks import clip
from grid import find_grid

URL = 'https://os.unil.cloud.switch.ch/fma/fma_full.zip'


class Remote(io.RawIOBase):
    """a file on a web server, read by byte range"""
    def __init__(s, url):
        s.url, s.pos, s.http = url, 0, requests.Session()
        r = s.http.head(url, timeout=60, allow_redirects=True); r.raise_for_status()
        s.size = int(r.headers['Content-Length'])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0):
        s.pos = o + (0, s.pos, s.size)[w]; return s.pos
    def readinto(s, b):
        n = min(len(b), s.size - s.pos)
        if n <= 0: return 0
        r = s.http.get(s.url, headers={'Range': f'bytes={s.pos}-{s.pos + n - 1}'}, timeout=120)
        if r.status_code != 206: raise OSError(f'HTTP {r.status_code}')
        b[:len(r.content)] = r.content; s.pos += len(r.content); return len(r.content)


def main(out, work, n=10, seed=2026):
    os.makedirs(out, exist_ok=True); os.makedirs(work, exist_ok=True)
    rows = list(csv.DictReader(open(f'{HERE}/licences.csv')))
    random.Random(seed).shuffle(rows)
    z = zipfile.ZipFile(io.BufferedReader(Remote(URL), 1 << 20))
    names = {os.path.basename(i.filename): i for i in z.infolist()}
    done = []
    for r in rows:
        if len(done) == n: break
        k = f"{int(r['fma_track_id']):06d}.mp3"; p = f'{work}/{k}'
        if not os.path.exists(p):
            data = z.read(names[k])
            with open(p, 'wb') as f: f.write(data)
        y, sr = sf.read(p, dtype='float32', always_2d=True); y = y.mean(1)
        if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050, res_type='soxr_hq')
        g = find_grid(y[:22050 * 600])
        if g is None or not g['steady']:
            print('no steady grid, skipped:', r['artist'], '-', r['title'], flush=True); continue
        i = len(done) + 1; name = re.sub(r'[^\w ()&,.-]', '', f"{i:02d} {r['artist']} - {r['title']}")[:90] + '.mp3'
        clip(y, g, f'{out}/{name}')
        done.append(dict(n=i, track='x' + k[:-4], artist=r['artist'], title=r['title'], set=r['set'], licence=r['licence'],
                         first_s=round(g['first'], 3), bpm=round(g['bpm'], 3), sure=g['sure'], file=name))
        print(done[-1], flush=True)
    with open(f'{out}/auditions.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, done[0]); w.writeheader(); w.writerows(done)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:5]))
