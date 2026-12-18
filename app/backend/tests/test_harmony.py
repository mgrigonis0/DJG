"""The backend's harmonic scorer gives exactly the numbers of app/ui/vendor/score2.js. The fixture holds three real
tracks (cut short, with a 1-bar section and a section past the end added) and score2.js's scores for every section pair
(made by node from score2.js). The full check on 30 tracks / 606,586 pairs is in the project's harmonic-speed notes."""
import json
import os
from collections import defaultdict

import numpy as np

from djg_backend.harmony import scorer as H

FIX = json.load(open(os.path.join(os.path.dirname(__file__), 'data', 'harmony_fixture.json')))
TR = {k: H.Track(d) for k, d in FIX['det'].items()}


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
