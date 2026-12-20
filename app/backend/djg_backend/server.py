"""Local HTTP API for the UI. Listens on 127.0.0.1 only, on a free port, and every request must carry the token
printed at start-up (the desktop shell passes both to the UI). Serves:
  GET  /api/state            everything the UI shows (library, your layer, graphs, settings, analysis status)
  GET  /api/status           scan / analysis progress
  GET  /api/detail?track=ID  one track's bulky analysis (bars, beats, phrases, per-beat notes) for harmonic matching
  GET  /api/tracks?since=REV the tracks whose analysis changed since REV (or full=true: reload /api/state)
  GET  /api/harmony?track=ID Harmony filter values of every other track while ID plays (worked out in the background)
  GET  /api/pair?a=ID&b=ID   section-by-section harmonic scores of b coming in over a, all grids (the strips): share of bar pairs that fit
  POST /api/<method>         one change (see METHODS)
  GET  /audio/ID             the track's audio, with range requests, for preview
  GET  /                     the UI files, when started with --ui (development without the desktop shell)
"""
import json
import mimetypes
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from .analysis import scanner
from .analysis.runner import VERSIONS
from .storage.interface import RefusedLink


class App:
    def __init__(self, lib, ana, runner):
        self.lib, self.ana, self.runner = lib, ana, runner
        self.rev = 0
        self.full_rev = 0           # the last change that needs a full reload (scan, your edits)
        self.track_rev = {}         # track id -> rev of its last new analysis
        self._lock = threading.Lock()
        self._tracks = {}           # prepared tracks for the strips, by (id, bass cut) (a few, most recent)
        runner.on_change(self._runner_change)
        threading.Thread(target=self._warm, daemon=True).start()

    @staticmethod
    def _warm():
        """Load the scorer (its kernels take about a second) before the first strips are asked for."""
        try:
            from .harmony import scorer
            scorer.kernels()
        except Exception:
            pass

    def bump(self, full=True):
        self.rev += 1
        if full:
            self.full_rev = self.rev

    def _runner_change(self, what):
        if what.startswith('analysis:'):
            self.bump(full=False)
            self.track_rev[what[9:]] = self.rev
        elif what.startswith('harmony') or what == 'status':
            self.bump(full=False)
        else:
            self.bump()

    # ----- reads
    @staticmethod
    def _entry(t, s, fails):
        files = t['files']
        return dict(
            id=t['id'], artist=t['artist'] or '', title=t['title'] or '', rating=t['rating'],
            files=[f['path'] for f in files], present=[f['path'] for f in files if f['present']],
            missing=bool(files) and not any(f['present'] for f in files),
            edit=t['edit'], analysed=bool(s), failed=fails.get(t['id']),
            dur=(s or {}).get('duration') or t['duration'],
            **({} if not s else dict(bpm=s['bpm'], bpm_energy=s['bpm_energy'], key=s['key'], cam=s['camelot'],
                                     energy=s['energy'], energy_low=s['energy_low'], energy_peak=s['energy_peak'],
                                     curve=s['curve'], tuning=s['tuning'], tconf=s['tconf'], bands=s.get('bands'))))

    def state(self):
        rev = self.rev
        summ = self.ana.list_summaries()
        fails = self.ana.failures(VERSIONS)
        tracks = [self._entry(t, summ.get(t['id']), fails) for t in self.lib.list_tracks()]
        graphs = [self.lib.load_graph(g['id']) for g in self.lib.list_graphs()]
        return dict(
            rev=rev, versions=VERSIONS, folders=self.lib.list_folders(), tracks=tracks,
            tags=self.lib.list_tags(), assignments=self.lib.list_tag_assignments(),
            transitions=self.lib.list_transitions(), notes=self.lib.list_notes(), crates=self.lib.list_crates(),
            presets=self.lib.list_presets(), graphs=graphs,
            settings={k: self.lib.get_setting(k) for k in ('filters', 'harm', 'live', 'ontop', 'scope', 'excluded', 'keyfmt')},
            status=self.runner.status())

    def tracks_since(self, since):
        """Only the tracks whose analysis changed since `since` (during analysis this replaces reloading everything)."""
        rev = self.rev                      # read first: anything newer is sent again next time
        if since < self.full_rev:
            return dict(full=True, rev=rev)
        ids = [t for t, r in list(self.track_rev.items()) if r > since]
        fails = self.ana.failures(VERSIONS) if ids else {}
        out = []
        for tid in ids:
            t = self.lib.get_track(tid)
            if t:
                s = self.ana.get_latest_summary(tid)
                out.append(self._entry(t, s, fails))
        return dict(full=False, rev=rev, tracks=out, status=self.runner.status())

    def harmony(self, track_id):
        vals, complete = self.ana.harm_row(track_id)
        if not complete:
            self.runner.harm_first = track_id
        return dict(values=vals, complete=complete)

    def _prepared(self, tid, nobass=False):
        from .harmony import scorer
        run = self.ana._latest(tid, 'id')
        if not run:
            return None
        with self._lock:
            c = self._tracks.get((tid, nobass))
            if c and c[0] == run['id']:
                return c[1]
        det = self.ana.get_detail(tid)
        t = scorer.Track(det, nobass=nobass)
        with self._lock:
            self._tracks[(tid, nobass)] = (run['id'], t)
            while len(self._tracks) > 16:
                self._tracks.pop(next(iter(self._tracks)))
        return t

    def pair(self, a, b):
        """Rounded Normal and Strict of every section of b (columns) over every section of a (rows, a with its bass cut, as
        in a bass swap; agreed 19 Dec 2026), for each grid:
        the share of their bar pairs that fit (barscore.py). `bass`: the bass clash meter's numbers (bassclash.py)."""
        import numpy as np
        from .harmony import barscore
        An, A, B = self._prepared(a, nobass=True), self._prepared(a), self._prepared(b)
        if A is None or B is None:
            return None
        from .harmony import bassclash
        bass = bassclash.pair_bass(A, B)                 # needs a's bass
        rnd = lambda m: [[None if np.isnan(v) else int(np.floor(v + .5)) for v in row] for row in m]   # None: no notes to compare
        out = {}
        for g, r in barscore.pair_sections(An, B).items():
            out[str(g)] = None if r is None else dict(s=rnd(r[0]), st=rnd(r[1]), bass=bass.get(g))
        return out

    def detail(self, track_id):
        d = self.ana.get_detail(track_id)
        if d is None:
            return None
        T = self._prepared(track_id)
        drums = {str(g): v for g, v in T.drums.items()} if T is not None else {}    # drums-only sections per grid
        return dict(d, keys=self.ana.get_key_candidates(track_id), drums=drums)

    def audio_path(self, track_id):
        t = self.lib.get_track(track_id)
        if not t:
            return None
        return next((f['path'] for f in t['files'] if f['present'] and os.path.exists(f['path'])), None)

    # ----- changes. Each takes the JSON body's fields as keyword arguments.
    def m_add_folder(self, path):
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.isdir(path):
            raise ValueError('Not a folder: ' + path)
        f = scanner.add_folder(self.lib, path)
        self.bump()
        self.runner.request_scan()
        return f

    def m_remove_folder(self, path):
        r = scanner.remove_folder(self.lib, path)
        self.bump()
        self.runner.request_scan()
        return r

    def m_include_folder(self, path):
        scanner.include(self.lib, path)
        self.bump()
        self.runner.request_scan()

    def m_rescan(self):
        self.runner.request_scan()

    def m_relink(self, track, path):
        scanner.relink(self.lib, track, path)
        self.runner.request_scan()     # analyses it if it never was

    def m_set_track_rating(self, track, rating):
        self.lib.set_track_rating(track, rating)

    def m_set_track_edit(self, track, camelot=None, bpm=None, energy=None):
        self.lib.set_track_edit(track, camelot, bpm, energy)

    def m_set_transition_rating(self, a, b, rating):
        return self.lib.set_transition_rating(a, b, rating)

    def m_add_note(self, target, text, id=None):
        return self.lib.add_note(target, text, id)

    def m_delete_note(self, id):
        self.lib.delete_note(id)

    def m_create_tag(self, symbol=None, name=None, id=None):
        return self.lib.create_tag(symbol, name, id)

    def m_delete_tag(self, id):
        self.lib.delete_tag(id)

    def m_assign_tag(self, tag, target, rating=None):
        self.lib.assign_tag(tag, target, rating)

    def m_unassign_tag(self, tag, target):
        self.lib.unassign_tag(tag, target)

    def m_create_crate(self, name, id=None):
        return self.lib.create_crate(name, id)

    def m_delete_crate(self, id):
        self.lib.delete_crate(id)

    def m_add_to_crate(self, crate, track):
        self.lib.add_to_crate(crate, track)

    def m_remove_from_crate(self, crate, track):
        self.lib.remove_from_crate(crate, track)

    def m_save_preset(self, name, settings, id=None):
        return self.lib.save_preset(name, settings, id)

    def m_delete_preset(self, id):
        self.lib.delete_preset(id)

    def m_set_setting(self, key, value):
        if key not in ('filters', 'harm', 'live', 'ontop', 'scope', 'keyfmt'):
            raise ValueError('unknown setting')
        self.lib.set_setting(key, value)

    def m_create_graph(self, name, id=None, kind='graph', meta=None):
        return self.lib.create_graph(name, kind, meta, id)

    def m_rename_graph(self, id, name):
        self.lib.rename_graph(id, name)

    def m_delete_graph(self, id):
        self.lib.delete_graph(id)

    def m_sync_graph(self, id, nodes, links, name=None, kind='graph', meta=None):
        """Brings a stored graph in line with the UI's copy: adds and removes nodes and links through the storage
        interface, so the not-twice-on-a-route rule is checked on every new link. Creates the graph if needed."""
        g = self.lib.load_graph(id)
        if g is None:
            self.lib.create_graph(name or 'Untitled', kind, meta, id)
            g = self.lib.load_graph(id)
        elif name is not None and name != g['name']:
            self.lib.rename_graph(id, name)
        have_n = {n['id']: n['track'] for n in g['nodes']}
        want_n = {n['id']: n['track'] for n in nodes}
        have_l = {tuple(l) for l in g['links']}
        want_l = [tuple(l) for l in links]
        for l in have_l - set(want_l):
            self.lib.remove_link(*l)
        for nid in have_n:
            if nid not in want_n or want_n[nid] != have_n[nid]:
                self.lib.remove_node(nid)
        for n in nodes:
            if n['id'] not in have_n or have_n[n['id']] != n['track']:
                self.lib.add_node(id, n['track'], n['id'])
        refused = []
        for l in want_l:
            if l not in have_l:
                try:
                    self.lib.add_link(*l)
                except RefusedLink as e:
                    refused.append(dict(link=list(l), track=e.track_id))
        return dict(refused=refused)


METHODS = {name[2:]: name for name in dir(App) if name.startswith('m_')}


def make_handler(app, token, ui_dir):
    class H(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *a):
            pass

        def _cors(self):
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Access-Control-Allow-Headers', 'Content-Type, X-DJG-Token, Range')
            self.send_header('Access-Control-Expose-Headers', 'Content-Range, Content-Length, Accept-Ranges')

        def _json(self, code, obj):
            b = json.dumps(obj, separators=(',', ':')).encode()
            self.send_response(code)
            self._cors()
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _authed(self, q):
            return secrets.compare_digest(self.headers.get('X-DJG-Token') or (q.get('t') or [''])[0], token)

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.send_header('Content-Length', '0')
            self.end_headers()

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path.startswith('/api/') or u.path.startswith('/audio/'):
                if not self._authed(q):
                    return self._json(403, dict(error='bad token'))
                if u.path == '/api/state':
                    return self._json(200, app.state())
                if u.path == '/api/status':
                    return self._json(200, dict(rev=app.rev, status=app.runner.status()))
                if u.path == '/api/tracks':
                    return self._json(200, app.tracks_since(int(q.get('since', ['0'])[0] or 0)))
                if u.path == '/api/harmony':
                    return self._json(200, app.harmony(q.get('track', [''])[0]))
                if u.path == '/api/pair':
                    d = app.pair(q.get('a', [''])[0], q.get('b', [''])[0])
                    return self._json(200 if d else 404, d or dict(error='not analysed'))
                if u.path == '/api/detail':
                    d = app.detail(q.get('track', [''])[0])
                    return self._json(200 if d else 404, d or dict(error='not analysed'))
                if u.path.startswith('/audio/'):
                    p = app.audio_path(unquote(u.path[7:]))
                    return self._file(p) if p else self._json(404, dict(error='file missing'))
                return self._json(404, dict(error='not found'))
            if ui_dir:
                rel = unquote(u.path).lstrip('/') or 'index.html'
                p = os.path.realpath(os.path.join(ui_dir, rel))
                if p.startswith(os.path.realpath(ui_dir)) and os.path.isfile(p):
                    return self._file(p, cache=False)
            self._json(404, dict(error='not found'))

        def do_POST(self):
            u = urlparse(self.path)
            if not self._authed(parse_qs(u.query)):
                return self._json(403, dict(error='bad token'))
            name = u.path[len('/api/'):] if u.path.startswith('/api/') else ''
            if name not in METHODS:
                return self._json(404, dict(error='unknown method'))
            n = int(self.headers.get('Content-Length') or 0)
            try:
                args = json.loads(self.rfile.read(n) or b'{}')
                res = getattr(app, METHODS[name])(**args)
                app.bump()
                self._json(200, dict(ok=True, result=res))
            except (ValueError, TypeError, KeyError) as e:
                self._json(400, dict(ok=False, error=str(e)))
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._json(500, dict(ok=False, error=f'{type(e).__name__}: {e}'))

        def _file(self, path, cache=True):
            size = os.path.getsize(path)
            ctype = mimetypes.guess_type(path)[0] or 'application/octet-stream'
            rng = self.headers.get('Range')
            start, end = 0, size - 1
            if rng and rng.startswith('bytes='):
                a, _, b = rng[6:].split(',')[0].partition('-')
                if a:
                    start = int(a); end = int(b) if b else size - 1
                else:
                    start = max(0, size - int(b))
                end = min(end, size - 1)
                self.send_response(206)
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            else:
                self.send_response(200)
            self._cors()
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(end - start + 1))
            if not cache:
                self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            with open(path, 'rb') as f:
                f.seek(start)
                left = end - start + 1
                try:
                    while left > 0:
                        b = f.read(min(1 << 16, left))
                        if not b:
                            break
                        self.wfile.write(b)
                        left -= len(b)
                except (BrokenPipeError, ConnectionResetError):
                    pass
    return H


def serve(app, port=0, token=None, ui_dir=None):
    token = token or secrets.token_urlsafe(24)
    httpd = ThreadingHTTPServer(('127.0.0.1', port), make_handler(app, token, ui_dir))
    httpd.daemon_threads = True
    return httpd, token
