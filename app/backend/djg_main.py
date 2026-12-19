"""SHP-Harmo background process (the "sidecar"): storage, library scan, analysis and the local API for the UI.

Started by the desktop shell. Prints one JSON line {"port": ..., "token": ...} on stdout once it is listening, and
exits when its stdin closes (the shell quit).

Development without the shell:
    python app/backend/djg_main.py --ui app/ui --port 8765 --token dev
then open http://127.0.0.1:8765/?t=dev
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import threading


def default_data_dir():
    if sys.platform == 'darwin':
        base = os.path.expanduser('~/Library/Application Support')
        new, old = os.path.join(base, 'SHP-Harmo'), os.path.join(base, 'DJ Graph')
    else:
        base = os.environ.get('XDG_DATA_HOME', os.path.expanduser('~/.local/share'))
        new, old = os.path.join(base, 'shp-harmo'), os.path.join(base, 'dj-graph')
    # the app was called DJ Graph until 19 Dec 2026: move its library over once, so nothing is lost
    if not os.path.exists(new) and os.path.isdir(old):
        try:
            os.rename(old, new)
        except OSError:
            return old
    return new


def setup_paths():
    here = os.path.dirname(os.path.abspath(__file__))
    if not getattr(sys, 'frozen', False):
        sys.path.insert(0, here)
        sys.path.insert(0, os.path.join(here, '..', '..', 'pipeline'))   # the repo's pipeline/ (djg_fast, energy_core, fast*)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.environ.get('DJG_DATA') or default_data_dir())
    ap.add_argument('--port', type=int, default=0)
    ap.add_argument('--token', default=os.environ.get('DJG_TOKEN'))
    ap.add_argument('--ui', default=None, help='serve the UI from this folder (development)')
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--watch-stdin', action='store_true', help='exit when stdin closes (set by the desktop shell)')
    a = ap.parse_args()

    os.makedirs(a.data, exist_ok=True)
    cache = os.path.join(a.data, 'numba-cache')
    os.environ['NUMBA_CACHE_DIR'] = cache        # numba must not write next to its modules inside the app bundle
    setup_paths()

    from djg_backend.analysis.runner import Runner
    from djg_backend.server import App, serve
    from djg_backend.storage.sqlite_store import SQLiteAnalysisStore, SQLiteLibraryStore

    lib = SQLiteLibraryStore(os.path.join(a.data, 'library.db'))
    ana = SQLiteAnalysisStore(os.path.join(a.data, 'analysis.db'))
    runner = Runner(lib, ana, a.workers, cache)
    app = App(lib, ana, runner)
    httpd, token = serve(app, a.port, a.token, a.ui)
    print(json.dumps(dict(port=httpd.server_address[1], token=token, data=a.data)), flush=True)
    if a.watch_stdin:
        def watch():
            try:
                while sys.stdin.read(1):
                    pass
            finally:
                os._exit(0)
        threading.Thread(target=watch, daemon=True).start()
    runner.request_scan()        # pick up files added, moved or removed while the app was closed
    httpd.serve_forever()


if __name__ == '__main__':
    mp.freeze_support()
    main()
