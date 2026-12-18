"""Default storage: SQLite, in two files (data model section 8): library.db (your data) and analysis.db (rebuildable).
Only this module knows about SQL."""
import json
import sqlite3
import threading
import uuid
import zlib
from datetime import datetime, timezone

from .interface import AnalysisStore, LibraryStore, RefusedLink


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def _id():
    return uuid.uuid4().hex[:12]


def _rating(r):
    if r is None:
        return None
    r = int(r)
    if not 1 <= r <= 5:
        raise ValueError('rating must be 1 to 5 or empty')
    return r


class _DB:
    def __init__(self, path):
        self.c = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.c.row_factory = sqlite3.Row
        self.c.execute('PRAGMA foreign_keys = ON')
        self.c.execute('PRAGMA journal_mode = WAL')
        self.lock = threading.RLock()

    def q(self, sql, args=()):
        with self.lock:
            return self.c.execute(sql, args).fetchall()

    def one(self, sql, args=()):
        r = self.q(sql, args)
        return r[0] if r else None

    def x(self, sql, args=()):
        with self.lock:
            return self.c.execute(sql, args)

    def tx(self):
        return _Tx(self)

    def version(self):
        return self.one('PRAGMA user_version')[0]

    def migrate(self, steps):
        """steps[i] brings the layout from version i to i+1."""
        with self.tx():
            v = self.version()
            for i in range(v, len(steps)):
                for stmt in steps[i]:
                    self.c.execute(stmt)
                self.c.execute(f'PRAGMA user_version = {i + 1}')


class _Tx:
    def __init__(self, db):
        self.db = db

    def __enter__(self):
        self.db.lock.acquire()
        self.outer = not self.db.c.in_transaction      # inside another transaction: part of it
        if self.outer:
            self.db.c.execute('BEGIN')
        return self.db

    def __exit__(self, et, ev, tb):
        try:
            if self.outer:
                self.db.c.execute('ROLLBACK' if et else 'COMMIT')
        finally:
            self.db.lock.release()


LIBRARY_LAYOUT = [[
    """CREATE TABLE folder (id TEXT PRIMARY KEY, path TEXT NOT NULL UNIQUE, added_at TEXT NOT NULL)""",
    """CREATE TABLE track (id TEXT PRIMARY KEY, fingerprint TEXT, artist TEXT, title TEXT, duration_s REAL,
         rating INTEGER CHECK (rating BETWEEN 1 AND 5), added_at TEXT NOT NULL)""",
    """CREATE INDEX track_fp ON track(fingerprint)""",
    """CREATE TABLE track_file (path TEXT PRIMARY KEY, track_id TEXT NOT NULL REFERENCES track(id) ON DELETE CASCADE,
         size INTEGER, mtime REAL, present INTEGER NOT NULL DEFAULT 1)""",
    """CREATE INDEX track_file_track ON track_file(track_id)""",
    # your corrections (mockup: "Correct key, BPM or energy"); the key is the data model's track_key_choice (2.3)
    """CREATE TABLE track_edit (track_id TEXT PRIMARY KEY REFERENCES track(id) ON DELETE CASCADE,
         camelot TEXT, bpm REAL, energy REAL, updated_at TEXT NOT NULL)""",
    """CREATE TABLE transition (id TEXT PRIMARY KEY, from_track TEXT NOT NULL REFERENCES track(id),
         to_track TEXT NOT NULL REFERENCES track(id), rating INTEGER CHECK (rating BETWEEN 1 AND 5),
         created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE (from_track, to_track))""",
    """CREATE TABLE note (id TEXT PRIMARY KEY, track_id TEXT REFERENCES track(id), transition_id TEXT REFERENCES transition(id),
         text TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
         CHECK ((track_id IS NULL) <> (transition_id IS NULL)))""",
    """CREATE TABLE tag (id TEXT PRIMARY KEY, symbol TEXT, name TEXT, created_at TEXT NOT NULL,
         CHECK (symbol IS NOT NULL OR name IS NOT NULL))""",
    """CREATE TABLE tag_assignment (id INTEGER PRIMARY KEY, tag_id TEXT NOT NULL REFERENCES tag(id) ON DELETE CASCADE,
         track_id TEXT REFERENCES track(id), transition_id TEXT REFERENCES transition(id),
         rating INTEGER CHECK (rating BETWEEN 1 AND 5), created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
         CHECK ((track_id IS NULL) <> (transition_id IS NULL)), UNIQUE (tag_id, track_id), UNIQUE (tag_id, transition_id))""",
    """CREATE TABLE crate (id TEXT PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL)""",
    """CREATE TABLE crate_track (crate_id TEXT NOT NULL REFERENCES crate(id) ON DELETE CASCADE,
         track_id TEXT NOT NULL REFERENCES track(id), position INTEGER NOT NULL, PRIMARY KEY (crate_id, track_id))""",
    """CREATE TABLE filter_preset (id TEXT PRIMARY KEY, name TEXT NOT NULL, settings TEXT NOT NULL,
         created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""",
    """CREATE TABLE graph (id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL DEFAULT 'graph', meta TEXT,
         created_at TEXT NOT NULL, updated_at TEXT NOT NULL)""",
    """CREATE TABLE node (id TEXT PRIMARY KEY, graph_id TEXT NOT NULL REFERENCES graph(id) ON DELETE CASCADE,
         track_id TEXT NOT NULL REFERENCES track(id), position INTEGER NOT NULL)""",
    """CREATE INDEX node_graph ON node(graph_id)""",
    """CREATE TABLE link (graph_id TEXT NOT NULL REFERENCES graph(id) ON DELETE CASCADE,
         from_node TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE, to_node TEXT NOT NULL REFERENCES node(id) ON DELETE CASCADE,
         position INTEGER NOT NULL, PRIMARY KEY (from_node, to_node))""",
    """CREATE TABLE setting (key TEXT PRIMARY KEY, value TEXT)""",
]]


def _target_cols(db, target, create=False, store=None):
    """target -> (track_id, transition_id)."""
    if 'track' in target:
        return target['track'], None
    if create:
        tr = store.get_or_create_transition(target['from'], target['to'])
    else:
        tr = store.get_transition(target['from'], target['to'])
    return None, (tr['id'] if tr else None)


class SQLiteLibraryStore(LibraryStore):
    def __init__(self, path):
        self.db = _DB(path)
        self.db.migrate(LIBRARY_LAYOUT)

    def batch(self):
        """Several changes saved together (one write to disk instead of one per change)."""
        return self.db.tx()

    # ----- folders
    def add_folder(self, path):
        r = self.db.one('SELECT id, path FROM folder WHERE path=?', (path,))
        if r:
            return dict(r)
        fid = _id()
        self.db.x('INSERT INTO folder VALUES (?,?,?)', (fid, path, _now()))
        return dict(id=fid, path=path)

    def remove_folder(self, folder_id):
        self.db.x('DELETE FROM folder WHERE id=?', (folder_id,))

    def list_folders(self):
        return [dict(r) for r in self.db.q('SELECT id, path FROM folder ORDER BY path')]

    # ----- tracks
    def _track(self, r, files, edits):
        return dict(id=r['id'], fingerprint=r['fingerprint'], artist=r['artist'], title=r['title'], duration=r['duration_s'],
                    rating=r['rating'], added_at=r['added_at'], files=files.get(r['id'], []), edit=edits.get(r['id']))

    def _files_edits(self, track_id=None):
        w, a = ('WHERE track_id=?', (track_id,)) if track_id else ('', ())
        files, edits = {}, {}
        for f in self.db.q(f'SELECT * FROM track_file {w} ORDER BY path', a):
            files.setdefault(f['track_id'], []).append(dict(path=f['path'], size=f['size'], mtime=f['mtime'], present=bool(f['present'])))
        for e in self.db.q(f'SELECT * FROM track_edit {w}', a):
            edits[e['track_id']] = dict(camelot=e['camelot'], bpm=e['bpm'], energy=e['energy'])
        return files, edits

    def add_track(self, fingerprint, artist, title, duration, id=None):
        tid = id or _id()
        self.db.x('INSERT INTO track (id, fingerprint, artist, title, duration_s, added_at) VALUES (?,?,?,?,?,?)',
                  (tid, fingerprint, artist, title, duration, _now()))
        return self.get_track(tid)

    def get_track(self, track_id):
        r = self.db.one('SELECT * FROM track WHERE id=?', (track_id,))
        if not r:
            return None
        files, edits = self._files_edits(track_id)
        return self._track(r, files, edits)

    def list_tracks(self):
        files, edits = self._files_edits()
        return [self._track(r, files, edits) for r in self.db.q('SELECT * FROM track ORDER BY added_at, id')]

    def find_track_by_fingerprint(self, fingerprint):
        r = self.db.one('SELECT id FROM track WHERE fingerprint=?', (fingerprint,))
        return self.get_track(r['id']) if r else None

    def update_track_meta(self, track_id, artist=None, title=None, duration=None):
        self.db.x('UPDATE track SET artist=COALESCE(?,artist), title=COALESCE(?,title), duration_s=COALESCE(?,duration_s) WHERE id=?',
                  (artist, title, duration, track_id))

    def set_file(self, track_id, path, size, mtime, present=True):
        self.db.x('INSERT INTO track_file VALUES (?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET track_id=excluded.track_id, '
                  'size=excluded.size, mtime=excluded.mtime, present=excluded.present', (path, track_id, size, mtime, int(present)))

    def set_file_present(self, path, present):
        self.db.x('UPDATE track_file SET present=? WHERE path=?', (int(present), path))

    def remove_file(self, path):
        self.db.x('DELETE FROM track_file WHERE path=?', (path,))

    def find_file(self, path):
        r = self.db.one('SELECT * FROM track_file WHERE path=?', (path,))
        return dict(track_id=r['track_id'], path=r['path'], size=r['size'], mtime=r['mtime'], present=bool(r['present'])) if r else None

    def set_track_rating(self, track_id, rating):
        self.db.x('UPDATE track SET rating=? WHERE id=?', (_rating(rating), track_id))

    def set_track_edit(self, track_id, camelot=None, bpm=None, energy=None):
        if camelot is None and bpm is None and energy is None:
            return self.clear_track_edit(track_id)
        self.db.x('INSERT INTO track_edit VALUES (?,?,?,?,?) ON CONFLICT(track_id) DO UPDATE SET camelot=excluded.camelot, '
                  'bpm=excluded.bpm, energy=excluded.energy, updated_at=excluded.updated_at', (track_id, camelot, bpm, energy, _now()))

    def clear_track_edit(self, track_id):
        self.db.x('DELETE FROM track_edit WHERE track_id=?', (track_id,))

    # ----- transitions
    @staticmethod
    def _tr(r):
        return dict(id=r['id'], **{'from': r['from_track'], 'to': r['to_track']}, rating=r['rating'],
                    created_at=r['created_at'], updated_at=r['updated_at'])

    def get_transition(self, from_track, to_track):
        r = self.db.one('SELECT * FROM transition WHERE from_track=? AND to_track=?', (from_track, to_track))
        return self._tr(r) if r else None

    def get_or_create_transition(self, from_track, to_track):
        t = self.get_transition(from_track, to_track)
        if t:
            return t
        n = _now()
        self.db.x('INSERT OR IGNORE INTO transition VALUES (?,?,?,NULL,?,?)', (_id(), from_track, to_track, n, n))
        return self.get_transition(from_track, to_track)

    def list_transitions(self, from_track=None, to_track=None, min_rating=None, tag=None):
        w, a = [], []
        if from_track: w.append('t.from_track=?'); a.append(from_track)
        if to_track: w.append('t.to_track=?'); a.append(to_track)
        if min_rating: w.append('t.rating>=?'); a.append(min_rating)
        if tag: w.append('t.id IN (SELECT transition_id FROM tag_assignment WHERE tag_id=?)'); a.append(tag)
        return [self._tr(r) for r in self.db.q('SELECT * FROM transition t' + (' WHERE ' + ' AND '.join(w) if w else ''), a)]

    def set_transition_rating(self, from_track, to_track, rating):
        t = self.get_or_create_transition(from_track, to_track)
        self.db.x('UPDATE transition SET rating=?, updated_at=? WHERE id=?', (_rating(rating), _now(), t['id']))
        return self.get_transition(from_track, to_track)

    # ----- notes and tags: targets
    def _target_of(self, track_id, transition_id):
        if track_id:
            return {'track': track_id}
        r = self.db.one('SELECT from_track, to_track FROM transition WHERE id=?', (transition_id,))
        return {'from': r['from_track'], 'to': r['to_track']}

    def add_note(self, target, text, id=None):
        tr, tx = _target_cols(self.db, target, True, self)
        nid, n = id or _id(), _now()
        self.db.x('INSERT INTO note VALUES (?,?,?,?,?,?)', (nid, tr, tx, text, n, n))
        return dict(id=nid, target=target, text=text, created_at=n, updated_at=n)

    def update_note(self, note_id, text):
        self.db.x('UPDATE note SET text=?, updated_at=? WHERE id=?', (text, _now(), note_id))

    def delete_note(self, note_id):
        self.db.x('DELETE FROM note WHERE id=?', (note_id,))

    def list_notes(self, target=None):
        if target is None:
            rows = self.db.q('SELECT * FROM note ORDER BY created_at, id')
        else:
            tr, tx = _target_cols(self.db, target, False, self)
            if tr is None and tx is None:
                return []
            rows = self.db.q('SELECT * FROM note WHERE track_id IS ? AND transition_id IS ? ORDER BY created_at, id', (tr, tx))
        return [dict(id=r['id'], target=self._target_of(r['track_id'], r['transition_id']), text=r['text'],
                     created_at=r['created_at'], updated_at=r['updated_at']) for r in rows]

    def create_tag(self, symbol=None, name=None, id=None):
        symbol, name = (symbol or None), (name or None)
        if not symbol and not name:
            raise ValueError('a tag needs a symbol, a name, or both')
        tid = id or _id()
        self.db.x('INSERT INTO tag VALUES (?,?,?,?)', (tid, symbol, name, _now()))
        return dict(id=tid, symbol=symbol, name=name)

    def update_tag(self, tag_id, symbol=None, name=None):
        self.db.x('UPDATE tag SET symbol=?, name=? WHERE id=?', (symbol or None, name or None, tag_id))

    def delete_tag(self, tag_id):
        self.db.x('DELETE FROM tag WHERE id=?', (tag_id,))

    def list_tags(self):
        return [dict(id=r['id'], symbol=r['symbol'], name=r['name']) for r in self.db.q('SELECT * FROM tag ORDER BY created_at, id')]

    def search_tags(self, text):
        p = f'%{text}%'
        return [dict(id=r['id'], symbol=r['symbol'], name=r['name'])
                for r in self.db.q('SELECT * FROM tag WHERE symbol LIKE ? OR name LIKE ? ORDER BY created_at', (p, p))]

    def assign_tag(self, tag_id, target, rating=None):
        tr, tx = _target_cols(self.db, target, True, self)
        n = _now()
        self.db.x('INSERT INTO tag_assignment (tag_id, track_id, transition_id, rating, created_at, updated_at) VALUES (?,?,?,?,?,?) '
                  'ON CONFLICT DO UPDATE SET rating=excluded.rating, updated_at=excluded.updated_at',
                  (tag_id, tr, tx, _rating(rating), n, n))

    def unassign_tag(self, tag_id, target):
        tr, tx = _target_cols(self.db, target, False, self)
        self.db.x('DELETE FROM tag_assignment WHERE tag_id=? AND track_id IS ? AND transition_id IS ?', (tag_id, tr, tx))

    def list_tag_assignments(self, tag_id=None, target=None):
        w, a = [], []
        if tag_id: w.append('tag_id=?'); a.append(tag_id)
        if target is not None:
            tr, tx = _target_cols(self.db, target, False, self)
            if tr is None and tx is None:
                return []
            w.append('track_id IS ? AND transition_id IS ?'); a += [tr, tx]
        rows = self.db.q('SELECT * FROM tag_assignment' + (' WHERE ' + ' AND '.join(w) if w else '') + ' ORDER BY id', a)
        return [dict(tag=r['tag_id'], target=self._target_of(r['track_id'], r['transition_id']), rating=r['rating'],
                     created_at=r['created_at'], updated_at=r['updated_at']) for r in rows]

    # ----- crates
    def create_crate(self, name, id=None):
        cid = id or _id()
        self.db.x('INSERT INTO crate VALUES (?,?,?)', (cid, name, _now()))
        return dict(id=cid, name=name, tracks=[])

    def delete_crate(self, crate_id):
        self.db.x('DELETE FROM crate WHERE id=?', (crate_id,))

    def list_crates(self):
        out = []
        for c in self.db.q('SELECT * FROM crate ORDER BY created_at, id'):
            ts = [r['track_id'] for r in self.db.q('SELECT track_id FROM crate_track WHERE crate_id=? ORDER BY position', (c['id'],))]
            out.append(dict(id=c['id'], name=c['name'], tracks=ts))
        return out

    def add_to_crate(self, crate_id, track_id):
        p = self.db.one('SELECT COALESCE(MAX(position),0)+1 FROM crate_track WHERE crate_id=?', (crate_id,))[0]
        self.db.x('INSERT OR IGNORE INTO crate_track VALUES (?,?,?)', (crate_id, track_id, p))

    def remove_from_crate(self, crate_id, track_id):
        self.db.x('DELETE FROM crate_track WHERE crate_id=? AND track_id=?', (crate_id, track_id))

    # ----- presets
    def save_preset(self, name, settings, id=None):
        pid, n = id or _id(), _now()
        self.db.x('INSERT INTO filter_preset VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name, '
                  'settings=excluded.settings, updated_at=excluded.updated_at', (pid, name, json.dumps(settings), n, n))
        return dict(id=pid, name=name, settings=settings)

    def delete_preset(self, preset_id):
        self.db.x('DELETE FROM filter_preset WHERE id=?', (preset_id,))

    def list_presets(self):
        return [dict(id=r['id'], name=r['name'], settings=json.loads(r['settings']))
                for r in self.db.q('SELECT * FROM filter_preset ORDER BY created_at, id')]

    # ----- graphs
    @staticmethod
    def _g(r):
        return dict(id=r['id'], name=r['name'], kind=r['kind'], meta=json.loads(r['meta']) if r['meta'] else None,
                    created_at=r['created_at'], updated_at=r['updated_at'])

    def _touch(self, graph_id):
        self.db.x('UPDATE graph SET updated_at=? WHERE id=?', (_now(), graph_id))

    def create_graph(self, name, kind='graph', meta=None, id=None):
        gid, n = id or _id(), _now()
        self.db.x('INSERT INTO graph VALUES (?,?,?,?,?,?)', (gid, name, kind, json.dumps(meta) if meta is not None else None, n, n))
        return self._g(self.db.one('SELECT * FROM graph WHERE id=?', (gid,)))

    def rename_graph(self, graph_id, name):
        self.db.x('UPDATE graph SET name=?, updated_at=? WHERE id=?', (name, _now(), graph_id))

    def delete_graph(self, graph_id):
        self.db.x('DELETE FROM graph WHERE id=?', (graph_id,))

    def list_graphs(self):
        return [self._g(r) for r in self.db.q('SELECT * FROM graph ORDER BY created_at, id')]

    def load_graph(self, graph_id):
        r = self.db.one('SELECT * FROM graph WHERE id=?', (graph_id,))
        if not r:
            return None
        g = self._g(r)
        g['nodes'] = [dict(id=n['id'], track=n['track_id']) for n in self.db.q('SELECT * FROM node WHERE graph_id=? ORDER BY position', (graph_id,))]
        g['links'] = [[l['from_node'], l['to_node']] for l in self.db.q('SELECT * FROM link WHERE graph_id=? ORDER BY position', (graph_id,))]
        return g

    def add_node(self, graph_id, track_id, id=None):
        nid = id or _id()
        p = self.db.one('SELECT COALESCE(MAX(position),0)+1 FROM node WHERE graph_id=?', (graph_id,))[0]
        self.db.x('INSERT INTO node VALUES (?,?,?,?)', (nid, graph_id, track_id, p))
        self._touch(graph_id)
        return dict(id=nid, track=track_id)

    def remove_node(self, node_id):
        r = self.db.one('SELECT graph_id FROM node WHERE id=?', (node_id,))
        self.db.x('DELETE FROM node WHERE id=?', (node_id,))
        if r:
            self._touch(r['graph_id'])

    def _reach(self, graph_id, start, forward):
        col_a, col_b = ('from_node', 'to_node') if forward else ('to_node', 'from_node')
        edges = {}
        for l in self.db.q(f'SELECT {col_a} a, {col_b} b FROM link WHERE graph_id=?', (graph_id,)):
            edges.setdefault(l['a'], []).append(l['b'])
        seen, st = set(), [start]
        while st:
            x = st.pop()
            if x in seen:
                continue
            seen.add(x)
            st.extend(edges.get(x, []))
        return seen

    def check_link(self, from_node, to_node):
        """The one rule (data model 5.1), "for now": refuse X->Y if a track that can come at or before X also comes
        at or after Y. Returns None if allowed, else the track id that would repeat. Kept in one place so it can be lifted."""
        a = self.db.one('SELECT graph_id, track_id FROM node WHERE id=?', (from_node,))
        b = self.db.one('SELECT graph_id, track_id FROM node WHERE id=?', (to_node,))
        if not a or not b or a['graph_id'] != b['graph_id']:
            raise ValueError('both nodes must exist in the same graph')
        g = a['graph_id']
        tracks = lambda ids: {r['track_id'] for r in self.db.q(f'SELECT track_id FROM node WHERE id IN ({",".join("?" * len(ids))})', list(ids))}
        before = tracks(self._reach(g, from_node, False))
        after = tracks(self._reach(g, to_node, True))
        both = before & after
        return next(iter(sorted(both))) if both else None

    def add_link(self, from_node, to_node):
        with self.db.tx():
            if self.db.one('SELECT 1 FROM link WHERE from_node=? AND to_node=?', (from_node, to_node)):
                return
            bad = self.check_link(from_node, to_node)
            if bad is not None:
                raise RefusedLink(bad)
            a = self.db.one('SELECT graph_id, track_id FROM node WHERE id=?', (from_node,))
            b = self.db.one('SELECT track_id FROM node WHERE id=?', (to_node,))
            p = self.db.one('SELECT COALESCE(MAX(position),0)+1 FROM link WHERE graph_id=?', (a['graph_id'],))[0]
            self.db.x('INSERT INTO link VALUES (?,?,?,?)', (a['graph_id'], from_node, to_node, p))
            self.get_or_create_transition(a['track_id'], b['track_id'])     # every link is the transition A->B (F4)
            self._touch(a['graph_id'])

    def remove_link(self, from_node, to_node):
        r = self.db.one('SELECT graph_id FROM link WHERE from_node=? AND to_node=?', (from_node, to_node))
        self.db.x('DELETE FROM link WHERE from_node=? AND to_node=?', (from_node, to_node))
        if r:
            self._touch(r['graph_id'])

    def graphs_using_transition(self, from_track, to_track):
        rows = self.db.q('SELECT DISTINCT l.graph_id FROM link l JOIN node a ON a.id=l.from_node JOIN node b ON b.id=l.to_node '
                         'WHERE a.track_id=? AND b.track_id=?', (from_track, to_track))
        return [r['graph_id'] for r in rows]

    # ----- settings
    def get_setting(self, key, default=None):
        r = self.db.one('SELECT value FROM setting WHERE key=?', (key,))
        return json.loads(r['value']) if r else default

    def set_setting(self, key, value):
        if value is None:
            self.db.x('DELETE FROM setting WHERE key=?', (key,))
        else:
            self.db.x('INSERT INTO setting VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value', (key, json.dumps(value)))


ANALYSIS_LAYOUT = [[
    """CREATE TABLE analysis (id INTEGER PRIMARY KEY, track_id TEXT NOT NULL, versions TEXT NOT NULL, created_at TEXT NOT NULL,
         ok INTEGER NOT NULL, error TEXT, summary TEXT, key_candidates TEXT, detail BLOB)""",
    """CREATE INDEX analysis_track ON analysis(track_id, id)""",
], [
    # Harmony filter values for every ordered pair of analysed tracks, worked out in the background (harmony/job.py).
    # Each analysis run gets a small number n; a pair is stored under k = n_playing << 20 | n_incoming, as 8 uint16:
    # 100 x value (green bars) for grids 4, 8, 16, 32, each Normal then Strict (65535 = no value). upto: this track (as the playing
    # one) has values for every incoming track numbered up to upto.
    """CREATE TABLE harm_track (track_id TEXT PRIMARY KEY, n INTEGER NOT NULL UNIQUE, run INTEGER NOT NULL, upto INTEGER NOT NULL DEFAULT 0)""",
    """CREATE TABLE harm (k INTEGER PRIMARY KEY, v BLOB NOT NULL)""",
    """CREATE TABLE harm_meta (key TEXT PRIMARY KEY, value TEXT)""",
]]
HARM_BITS = 20
HARM_NONE = 65535


class SQLiteAnalysisStore(AnalysisStore):
    """One row per track per analysis run, labelled with the algorithm versions. The newest successful run is used.
    The bulky part (curves, beats, phrases, per-beat notes) is one zlib-compressed JSON block per row."""

    def __init__(self, path):
        self.path = path
        self.db = _DB(path)
        self.db.migrate(ANALYSIS_LAYOUT)

    @staticmethod
    def _v(versions):
        return json.dumps(versions, sort_keys=True)

    def save_analysis(self, track_id, versions, summary, key_candidates, detail):
        with self.db.tx():
            self.db.x('DELETE FROM analysis WHERE track_id=? AND ok=0', (track_id,))
            self.db.x('INSERT INTO analysis (track_id, versions, created_at, ok, summary, key_candidates, detail) VALUES (?,?,?,1,?,?,?)',
                      (track_id, self._v(versions), _now(), json.dumps(summary), json.dumps(key_candidates),
                       zlib.compress(json.dumps(detail, separators=(',', ':')).encode(), 6)))
            # keep only the newest successful run per track: older runs can always be rebuilt from the audio
            self.db.x('DELETE FROM analysis WHERE track_id=? AND ok=1 AND id < (SELECT MAX(id) FROM analysis WHERE track_id=? AND ok=1)',
                      (track_id, track_id))

    def save_failure(self, track_id, versions, error):
        self.db.x('INSERT INTO analysis (track_id, versions, created_at, ok, error) VALUES (?,?,?,0,?)',
                  (track_id, self._v(versions), _now(), str(error)[:2000]))

    def _latest(self, track_id, cols):
        return self.db.one(f'SELECT {cols} FROM analysis WHERE track_id=? AND ok=1 ORDER BY id DESC LIMIT 1', (track_id,))

    def get_latest_summary(self, track_id):
        r = self._latest(track_id, 'summary, versions')
        return dict(json.loads(r['summary']), versions=json.loads(r['versions'])) if r else None

    def list_summaries(self):
        rows = self.db.q('SELECT a.track_id, a.summary FROM analysis a JOIN (SELECT track_id, MAX(id) m FROM analysis WHERE ok=1 '
                         'GROUP BY track_id) z ON a.id=z.m')
        return {r['track_id']: json.loads(r['summary']) for r in rows}

    def get_key_candidates(self, track_id):
        r = self._latest(track_id, 'key_candidates')
        return json.loads(r['key_candidates']) if r else None

    def get_detail(self, track_id):
        r = self._latest(track_id, 'detail')
        return json.loads(zlib.decompress(r['detail'])) if r else None

    def status(self, track_id, current_versions):
        v = self._v(current_versions)
        r = self.db.one('SELECT ok FROM analysis WHERE track_id=? AND versions=? ORDER BY id DESC LIMIT 1', (track_id, v))
        return 'missing' if not r else 'done' if r['ok'] else 'failed'

    def tracks_needing_analysis(self, track_ids, current_versions):
        v = self._v(current_versions)
        have = {r['track_id'] for r in self.db.q('SELECT DISTINCT track_id FROM analysis WHERE versions=?', (v,))}
        return [t for t in track_ids if t not in have]

    def failures(self, current_versions):
        v = self._v(current_versions)
        return {r['track_id']: r['error'] for r in self.db.q('SELECT track_id, error FROM analysis WHERE ok=0 AND versions=?', (v,))}

    def forget(self, track_id):
        self.db.x('DELETE FROM analysis WHERE track_id=?', (track_id,))

    # ----- harmony values (pairs)
    def _hmeta(self, key, value=None):
        if value is None:
            r = self.db.one('SELECT value FROM harm_meta WHERE key=?', (key,))
            return r['value'] if r else None
        self.db.x('INSERT INTO harm_meta VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value', (key, str(value)))

    def harm_sync(self, scorer_version):
        """Numbers the newest analysis run of every track; a re-analysed track gets a new number, so its old values are
        dropped and it is worked out again. Returns {track_id: (n, run, upto)}."""
        with self.db.tx():
            if self._hmeta('scorer') != str(scorer_version):
                self.db.x('DELETE FROM harm')
                self.db.x('DELETE FROM harm_track')
                self._hmeta('scorer', scorer_version)
                self._hmeta('next', 1)
            nxt = int(self._hmeta('next') or 1)
            runs = {r['track_id']: r['m'] for r in self.db.q('SELECT track_id, MAX(id) m FROM analysis WHERE ok=1 GROUP BY track_id')}
            have = {r['track_id']: (r['n'], r['run'], r['upto']) for r in self.db.q('SELECT * FROM harm_track')}
            changed = False
            for tid in have:
                if tid not in runs:
                    self.db.x('DELETE FROM harm_track WHERE track_id=?', (tid,))
                    changed = True
            for tid, run in runs.items():
                h = have.get(tid)
                if h is None or h[1] != run:
                    self.db.x('INSERT INTO harm_track VALUES (?,?,?,0) ON CONFLICT(track_id) DO UPDATE SET n=excluded.n, run=excluded.run, upto=0',
                              (tid, nxt, run))
                    nxt += 1
                    changed = changed or h is not None
            self._hmeta('next', nxt)
            if changed:   # values of runs that are gone, on either side
                m = (1 << HARM_BITS) - 1
                self.db.x(f'DELETE FROM harm WHERE (k >> {HARM_BITS}) NOT IN (SELECT n FROM harm_track) OR (k & {m}) NOT IN (SELECT n FROM harm_track)')
            return {r['track_id']: (r['n'], r['run'], r['upto']) for r in self.db.q('SELECT * FROM harm_track')}

    def harm_save(self, track_id, n, values, upto):
        """values: [(n_incoming, 8 numbers or None)]. Ignored if the track was re-analysed meanwhile."""
        import struct
        with self.db.tx():
            r = self.db.one('SELECT n FROM harm_track WHERE track_id=?', (track_id,))
            if not r or r['n'] != n:
                return False
            rows = [((n << HARM_BITS) | bn, struct.pack('<8H', *[HARM_NONE if x is None or x != x else min(HARM_NONE - 1, int(round(x * 100))) for x in v]))
                    for bn, v in values]
            self.db.c.executemany('INSERT INTO harm VALUES (?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v', rows)
            self.db.x('UPDATE harm_track SET upto=? WHERE track_id=? AND upto<?', (upto, track_id, upto))
            return True

    def harm_row(self, track_id):
        """Harmony values of every incoming track while track_id plays: ({incoming_id: [8 values or None]}, complete)."""
        import struct
        r = self.db.one('SELECT n, upto, run FROM harm_track WHERE track_id=?', (track_id,))
        if not r:
            return {}, False
        # only values of the newest analysis runs (a re-analysed track is left out until it is redone)
        runs = {x['track_id']: x['m'] for x in self.db.q('SELECT track_id, MAX(id) m FROM analysis WHERE ok=1 GROUP BY track_id')}
        rows = self.db.q('SELECT track_id, n, run FROM harm_track')
        ids = {x['n']: x['track_id'] for x in rows if runs.get(x['track_id']) == x['run']}
        stale = len(ids) < len(rows) or len(runs) > len(rows)
        if r['n'] not in ids:
            return {}, False
        lo = r['n'] << HARM_BITS
        out = {}
        for x in self.db.q('SELECT k, v FROM harm WHERE k >= ? AND k < ?', (lo, lo + (1 << HARM_BITS))):
            b = ids.get(x['k'] & ((1 << HARM_BITS) - 1))
            if b:
                out[b] = [None if u == HARM_NONE else u / 100 for u in struct.unpack('<8H', x['v'])]
        return out, not stale and r['upto'] >= max(ids)


def read_latest_detail(conn, track_id):
    """(run, detail) of a track's newest successful analysis, from a plain sqlite3 connection (background workers)."""
    r = conn.execute('SELECT id, detail FROM analysis WHERE track_id=? AND ok=1 ORDER BY id DESC LIMIT 1', (track_id,)).fetchone()
    return (r[0], json.loads(zlib.decompress(r[1]))) if r else (None, None)
