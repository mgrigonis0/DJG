"""The backend's harmonic scorer gives exactly the numbers of app/ui/vendor/score2.js. The fixture holds three real
tracks (cut short, with a 1-bar section and a section past the end added) and score2.js's scores for every section pair
(made by node from score2.js). The full check on 30 tracks / 606,586 pairs is in the project's harmonic-speed notes."""
import json
import os
from collections import defaultdict

import numpy as np

import pytest

from djg_backend.harmony import scorer as H

FIX = json.load(open(os.path.join(os.path.dirname(__file__), 'data', 'harmony_fixture.json')))
TR = {}


@pytest.fixture(autouse=True)
def score2js_scales():
    """score2.js used all 8 scales; the app now uses 4 (scorer.SCALES), so the identity check runs with all 8"""
    H.use_scales([n for n, _ in H._SC_ALL])
    if not TR:
        TR.update({k: H.Track(d) for k, d in FIX['det'].items()})
    yield
    H.use_scales(H.SCALES)


def test_every_section_pair_matches_score2js():
    res = {}
    bad = []
    for a, b, g, i, j, s, st in FIX['expected']:
        if (a, b) not in res:
            res[(a, b)] = H.pair_scores(TR[a], TR[b])
        S, ST = res[(a, b)][g]
        got = (int(np.floor(S[i, j] + .5)), int(np.floor(ST[i, j] + .5)))
        if got != (s, st):
            bad.append((a, b, g, i, j, (s, st), got))
    assert not bad, bad[:5]


def test_harmony_filter_values_match():
    best = defaultdict(dict)
    for a, b, g, i, j, s, st in FIX['expected']:
        e = best[(a, b, g)].setdefault(j, [0, 0])
        e[0] = max(e[0], s)
        e[1] = max(e[1], st)
    for (a, b, g), cols in best.items():
        v = np.array(list(cols.values()), float)
        h = H.pair_harmony(TR[a], TR[b])[g]
        assert abs(h[0] - v[:, 0].mean()) < 1e-9 and abs(h[1] - v[:, 1].mean()) < 1e-9, (a, b, g, h, v.mean(0))


def test_green_bars_follow_both_tracks_forward():
    import numpy as np
    from djg_backend.harmony.scorer import _green_bars
    yes = np.ones(4, np.bool_)
    la = lb = np.full(4, 8.0)
    v = np.full((4, 4), 40.0)
    assert _green_bars(v, yes, yes, la, lb) == 0                     # all red
    v[1, 1] = 90                                                      # one green spot: 8 bars
    assert _green_bars(v, yes, yes, la, lb) == 8
    v[2, 2] = 65                                                      # its next overlap nearly green: partly counted
    assert _green_bars(v, yes, yes, la, lb) == 8 + 8 * (65 - 55) / 20
    v[0, 0] = 80; v[3, 3] = 30                                        # 30 ends the stretch
    assert _green_bars(v, yes, yes, la, lb) == 8 + 8 + 4
    v[1, 2] = 95                                                      # same row, next column is not played together
    assert _green_bars(v, yes, yes, la, lb) == 20
    quiet = yes.copy(); quiet[2] = False                              # a quiet section neither adds nor breaks
    v2 = np.full((4, 4), 40.0); v2[1, 1] = v2[3, 3] = 90; v2[2, 2] = 10
    assert _green_bars(v2, quiet, yes, la, lb) == 16
    v3 = np.full((4, 4), 40.0); np.fill_diagonal(v3, 90); v3[2, 2] = 50   # an orange overlap breaks it
    assert _green_bars(v3, yes, yes, la, lb) == 16
