"""Runs the player with every file access watched: anything that is not Python itself, the representation or the output is refused."""
import sys, os, runpy
here = os.path.dirname(os.path.abspath(__file__)); seen = set(); ok_in = os.path.join(here, 'representation.json'); outs = (os.path.join(here, 'out'),)
def hook(ev, args):
    if ev in ('subprocess.Popen', 'os.system', 'socket.connect', 'os.exec', 'os.posix_spawn'): raise PermissionError(ev)
    if ev == 'open' and isinstance(args[0], (str, bytes)):
        p = os.path.abspath(os.fsdecode(args[0]))
        if p.startswith((sys.prefix, sys.base_prefix + '/lib', '/usr/lib', '/usr/local/lib', '/proc', '/sys', '/dev', '/etc')) or p.endswith(('.py', '.pyc')): return
        if p == ok_in or p.startswith(outs): seen.add(p); return
        raise PermissionError('refused: ' + p)
import numpy, wave, json
os.makedirs(os.path.join(here, 'out'), exist_ok=True); sys.addaudithook(hook)
sys.argv = ['play.py', ok_in, os.path.join(here, 'out/rebuilt.wav'), '--parts', os.path.join(here, 'out/parts')]
runpy.run_path(os.path.join(here, 'play.py'), run_name='__main__'); print('files touched:', *sorted(os.path.relpath(p, here) for p in seen), sep='\n  ')
