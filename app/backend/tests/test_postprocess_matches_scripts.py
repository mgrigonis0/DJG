"""The app's analysis post-processing must give exactly what harmonic-meshing/score.py + merge_stable.py give.
Needs real output of those scripts, so it runs only when DJG_SCRIPT_OUTPUT points at a folder holding raw.json,
beats_stable.json, energy.json (pipeline/djg_fast.py) and data9.json (score.py then merge_stable.py)."""
import json
import os

import pytest

from djg_backend.analysis import postprocess as P

D = os.environ.get('DJG_SCRIPT_OUTPUT')


@pytest.mark.skipif(not D, reason='set DJG_SCRIPT_OUTPUT to compare with the original scripts')
def test_matches_original_scripts():
    raw = json.load(open(os.path.join(D, 'raw.json')))
    bst = json.load(open(os.path.join(D, 'beats_stable.json')))
    en = json.load(open(os.path.join(D, 'energy.json')))
    d9 = json.load(open(os.path.join(D, 'data9.json')))
    for (path, r), t in zip(raw.items(), d9['tracks']):
        s, keys, det = P.build(dict(raw=r, beats_stable=bst[path], energy=en[os.path.basename(path)]))
        assert (s['key'], s['camelot']) == (t['key'], t['camelot']) == (keys[0]['name'], keys[0]['camelot'])
        assert det['R'] == t['R']
        for L in ('auto', 'auto4'):
            assert det['phrases'][str(L)] == t['phrases'][str(L)]
    # the fixed 4/8/16-bar grid of score.py is still reproducible (the app now cuts those at phrase changes)
    for (path, r), t in zip(raw.items(), d9['tracks']):
        ph, _ = P.merge(P.phrases_score(r, fixed_grid=True), bst[path])
        for L in (4, 8, 16):
            assert ph[str(L)] == t['phrases'][str(L)]
