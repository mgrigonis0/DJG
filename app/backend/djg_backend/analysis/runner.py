"""Background analysis: runs the pipeline on tracks that have no analysis for the current algorithm versions,
a few at a time, and stores the results. Only new or changed audio is analysed; everything else comes from the cache."""
import os
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

from . import scanner

# Bump a value when its algorithm changes: tracks are then re-analysed in the background, your layer is untouched.
VERSIONS = {'key_pipeline': 'djg_fast 22 Dec 2026 (Beat This downbeats, network beat grid, tempo ratio and drift fixes)', 'energy': '3.1', 'app_postprocess': '4'}


def _sysctl(name):
    try:
        return int(subprocess.check_output(['sysctl', '-n', name], text=True, stderr=subprocess.DEVNULL).strip())
    except Exception:
        return None


def default_workers():
    """DJG_WORKERS in the environment overrides the count below (for trying other counts on a given Mac:
    launchctl setenv DJG_WORKERS 3, then reopen the app; launchctl unsetenv DJG_WORKERS to go back)."""
    try:
        n = int(os.environ.get('DJG_WORKERS', ''))
        if n > 0:
            return n
    except ValueError:
        pass
    return _auto_workers()


def _auto_workers():
    """One worker per core, more on a Mac with spare memory.
    Physical cores, or every hardware thread (Intel Hyper-Threading: two per core) when there are at least 3 GB of RAM
    per thread: a second worker on a core adds throughput as long as nothing swaps, and the largest tracks need up to
    about 2 GB per worker (a 10-minute track; 0.9 GB for a 4-minute one). Never more than (RAM in GB) / 2."""
    cores = _sysctl('hw.physicalcpu') or max(1, (os.cpu_count() or 2) // 2)
    threads = _sysctl('hw.logicalcpu') or os.cpu_count() or cores
    mem = _sysctl('hw.memsize')
    if mem is None:
        try:
            mem = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
        except (ValueError, OSError, AttributeError):
            mem = 8 << 30
    gb = mem / (1 << 30)
    n = threads if threads > cores and gb / threads >= 3 else cores
    return max(1, min(n, int(gb // 2)))


THREAD_VARS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
               'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS')


def worker_env(cache_dir):
    """Settings for a worker process, before it imports numpy: one maths thread per worker (the workers already fill
    the cores; extra threads per worker only compete), and a lower priority so the Mac stays responsive (the UI, or
    other music software) while analysis uses whatever CPU is left."""
    for v in THREAD_VARS:
        os.environ.setdefault(v, '1')
    if cache_dir:
        os.environ['NUMBA_CACHE_DIR'] = cache_dir
    try:
        os.nice(5)
    except (AttributeError, OSError):
        pass


def _worker_init(cache_dir):
    worker_env(cache_dir)


def _analyse(path):
    """Runs in a worker process. Returns the app records and how long each step took (written to the log)."""
    from . import postprocess
    import djg_fast
    t0, c0 = time.perf_counter(), time.process_time()
    r = djg_fast.analyse_track(path)
    out = postprocess.build(r)
    stats = dict(wall=time.perf_counter() - t0, cpu=time.process_time() - c0, steps=r.get('timings') or {},
                 audio_min=(r.get('raw') or {}).get('dur', 0) / 60, pid=os.getpid())
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        stats['peak_gb'] = rss / (1 << 30) if sys.platform == 'darwin' else rss / (1 << 20)     # bytes on macOS, KB on Linux
    except Exception:
        pass
    return out, stats


def _log_track(path, st):
    """One line per analysed track in the background process's log (~/Library/Logs/SHP-Harmo/backend.log on a Mac):
    the time it took and where it went, so a slow machine can be diagnosed from the log alone."""
    try:
        m = st.get('audio_min') or 0
        steps = ', '.join(f'{k} {v:.1f}' for k, v in st['steps'].items())
        print(f"analysed {os.path.basename(path)!r}: {m:.1f} min of audio in {st['wall']:.1f} s "
              f"({st['wall'] / m if m else 0:.1f} s per audio minute, CPU {st['cpu'] / max(st['wall'], 1e-9):.0%}, "
              f"peak {st.get('peak_gb', 0):.2f} GB, worker {st['pid']}) | {steps}", file=sys.stderr, flush=True)
    except Exception:
        pass


class Runner:
    def __init__(self, lib, ana, workers=None, cache_dir=None):
        self.lib, self.ana = lib, ana
        self.workers = workers or default_workers()
        print(f'analysis workers: {self.workers}', file=sys.stderr, flush=True)
        self.cache_dir = cache_dir
        self.state = dict(phase='idle', scan_done=0, scan_total=0, total=0, done=0, failed=0, current=[], last_scan=None,
                          harm_done=0, harm_total=0)
        self.harm_first = None          # the playing track: its Harmony values are worked out first
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._listeners = []
        threading.Thread(target=self._loop, daemon=True).start()

    def on_change(self, fn):
        self._listeners.append(fn)

    def _changed(self, what):
        for fn in self._listeners:
            try:
                fn(what)
            except Exception:
                pass

    def request_scan(self):
        self._wake.set()

    def status(self):
        with self._lock:
            return dict(self.state, current=list(self.state['current']), workers=self.workers)

    def _set(self, **kw):
        with self._lock:
            self.state.update(kw)

    def _loop(self):
        while True:
            self._wake.wait()
            self._wake.clear()
            try:
                self._set(phase='scanning', scan_done=0, scan_total=0)
                res = scanner.scan(self.lib, progress=lambda i, n, p: self._set(scan_done=i + 1, scan_total=n))
                self._set(last_scan=res)
                self._changed('library')
                self._analyse_pending()
                self._harmony_pending()
            except Exception:
                traceback.print_exc()
            finally:
                self._set(phase='idle', current=[])
                self._changed('status')

    def _pending(self):
        tracks = {t['id']: t for t in self.lib.list_tracks()}
        ids = self.ana.tracks_needing_analysis(list(tracks), VERSIONS)
        out = []
        for i in ids:
            f = next((f for f in tracks[i]['files'] if f['present']), None)
            if f:
                out.append((i, f['path']))
        return out

    def _analyse_pending(self):
        todo = self._pending()
        if not todo:
            return
        self._set(phase='analysing', total=len(todo), done=0, failed=0, current=[])
        ctx = mp.get_context('spawn')
        with ProcessPoolExecutor(self.workers, mp_context=ctx, initializer=_worker_init, initargs=(self.cache_dir,)) as ex:
            futs = {}
            it = iter(todo)

            def submit():
                try:
                    tid, path = next(it)
                except StopIteration:
                    return False
                futs[ex.submit(_analyse, path)] = (tid, path)
                with self._lock:
                    self.state['current'].append(os.path.basename(path))
                return True

            # The first track runs alone: numba compiles the pipeline's kernels into its cache then, and several
            # processes compiling into the same cache at once can crash. After that the cache is only read.
            submit()
            started = False
            from concurrent.futures import wait, FIRST_COMPLETED
            while futs:
                done, _ = wait(list(futs), return_when=FIRST_COMPLETED)
                for f in done:
                    tid, path = futs.pop(f)
                    with self._lock:
                        try:
                            self.state['current'].remove(os.path.basename(path))
                        except ValueError:
                            pass
                    try:
                        (summary, keys, detail), stats = f.result()
                        _log_track(path, stats)
                        self.ana.save_analysis(tid, VERSIONS, summary, keys, detail)
                        if summary.get('duration'):
                            self.lib.update_track_meta(tid, duration=summary['duration'])
                        self._set(done=self.state['done'] + 1)
                    except Exception as e:
                        self.ana.save_failure(tid, VERSIONS, f'{type(e).__name__}: {e}')
                        self._set(done=self.state['done'] + 1, failed=self.state['failed'] + 1)
                    self._changed('analysis:' + tid)
                    submit()
                if not started:
                    started = True
                    while len(futs) < self.workers and submit():
                        pass

    def _harmony_pending(self):
        """Harmony filter values for every pair not done yet (harmony/job.py). Stops early when a scan is asked for,
        so new music is analysed first; the rest is picked up after."""
        from ..harmony import job
        jobs, top = job.plan(self.ana, self.harm_first)
        if not jobs:
            return
        total = sum(len(j[2]) for j in jobs)
        self._set(phase='harmony', harm_total=total, harm_done=0, current=[])
        ctx = mp.get_context('spawn')
        from concurrent.futures import wait, FIRST_COMPLETED
        with ProcessPoolExecutor(self.workers, mp_context=ctx, initializer=job.worker_init,
                                 initargs=(self.cache_dir, self.ana.path)) as ex:
            pending = list(jobs)
            futs = {}

            def submit():
                if not pending or self._wake.is_set():
                    return False
                i = next((k for k, j in enumerate(pending) if j[0] == self.harm_first), 0)
                j = pending.pop(i)
                futs[ex.submit(job.values, j[0], j[2])] = j
                return True

            submit()                    # first alone: numba compiles into its cache (see _analyse_pending)
            started = False
            while futs:
                done, _ = wait(list(futs), return_when=FIRST_COMPLETED)
                for f in done:
                    tid, n, bids, bns = futs.pop(f)
                    try:
                        self.ana.harm_save(tid, n, list(zip(bns, f.result())), top)
                    except Exception:
                        traceback.print_exc()
                    self._set(harm_done=self.state['harm_done'] + len(bids))
                    if tid == self.harm_first:
                        self._changed('harmony:' + tid)
                    submit()
                if not started:
                    started = True
                    while len(futs) < self.workers and submit():
                        pass
        self._changed('harmony')
