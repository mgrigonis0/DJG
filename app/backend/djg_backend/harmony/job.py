"""Background work for the Harmony filter: the value (longest green run in bars, barscore.pair_runs) of every analysed track as the
incoming one, while every other analysed track plays (with its bass cut, as in a bass swap), at all four grids, Normal and Strict. Worked out once after analysis and saved, so the app only
looks them up. A new track adds its own pairs (about 1 ms each on an older Mac); a re-analysed one is redone."""
import os
import sqlite3

SCORER_VERSION = 'bar by bar 2 (section key score, chord fit, 4 scales, playing track without bass)'

_conn = None
_cache = {}        # (track_id, without bass) -> (run, Track), kept for the life of the worker


def worker_init(cache_dir, ana_path):
    from ..analysis.runner import worker_env
    worker_env(cache_dir)
    global _conn
    _conn = sqlite3.connect(f'file:{ana_path}?mode=ro', uri=True, check_same_thread=False)


def _track(tid, nobass=False):
    """nobass: as the playing track, with its bass cut (scorer.without_bass)"""
    from ..storage.sqlite_store import read_latest_detail
    from . import scorer
    r = _conn.execute('SELECT MAX(id) FROM analysis WHERE track_id=? AND ok=1', (tid,)).fetchone()
    c = _cache.get((tid, nobass))
    if c and r and c[0] == r[0]:
        return c[1]
    run, det = read_latest_detail(_conn, tid)
    if det is None:
        return None
    f = scorer.without_bass if nobass else (lambda d: d)
    t = scorer.Track(f(det), loader=lambda: f(read_latest_detail(_conn, tid)[1]))
    _cache[(tid, nobass)] = (run, t)
    return t


def values(a_id, b_ids):
    """[8 numbers or None] for each incoming track: green bars at grids 4, 8, 16, 32, each Normal then Strict."""
    from . import scorer, barscore
    A = _track(a_id, nobass=True)              # the playing track with its bass cut, against the whole incoming one
    out = []
    for b in b_ids:
        B = _track(b) if A is not None else None
        if A is None or B is None:
            out.append(None)
            continue
        h = barscore.pair_runs(A, B)
        out.append([x for g in scorer.GRIDS for x in (h[g] if h[g] is not None else (None, None))])
    return out


def plan(ana, first=None):
    """[(track_id, n, [incoming ids], [their n])] still to do, and the number they are complete up to."""
    have = ana.harm_sync(SCORER_VERSION)
    if not have:
        return [], 0
    top = max(n for n, _, _ in have.values())
    by_n = sorted((n, tid) for tid, (n, _, _) in have.items())
    jobs = []
    for tid, (n, _, upto) in have.items():
        if upto >= top:
            continue
        bs = [(bn, b) for bn, b in by_n if bn > upto and b != tid]
        if bs:
            jobs.append((tid, n, [b for _, b in bs], [bn for bn, _ in bs]))
        else:
            ana.harm_save(tid, n, [], top)
    jobs.sort(key=lambda j: (j[0] != first, -len(j[2])))
    return jobs, top
