"""Bar-by-bar harmony (harmony/barscore.py)."""
import numpy as np

from djg_backend.harmony import barscore as BS
from djg_backend.harmony import scorer as S


def _fit(a, b):
    d = BS.anchors()
    return BS._fit(BS._dx(a, b, S.kernels()[1]), *d)


def test_chord_fit_anchors():
    C = BS._chord(0)
    assert abs(_fit(C, C) - 95) < 1e-9                       # same chord
    assert abs(_fit(C, BS._chord(9, True)) - 70) < 1e-9      # C over Am (= Am7): green starts here
    assert abs(_fit(C, BS._chord(1)) - 5) < 1e-9             # C over Db
    assert _fit(C, BS._chord(4, True)) < 70                   # C over Em: yellow
    assert _fit(C, BS._chord(2, True)) < _fit(C, BS._chord(7))  # Dm (cluster) below G


def test_tiers_clash_caps_at_yellow_never_zero():
    F = np.array([[95.0, 40.0, 0.0, 95.0]])
    ks = np.array([[90.0, 30.0]])
    sa = np.array([0], np.int64)
    sb = np.array([0, 0, 0, 1], np.int64)
    V = BS._final(F, ks, sa, sb, 90.0)
    assert V[0, 0] == 90                                      # right key, no clash: key score
    assert abs(V[0, 1] - (55 + 15 * 40 / 70)) < 1e-9          # clash: yellow/orange at most
    assert V[0, 2] == 55                                      # worst clash alone never goes below 55
    assert V[0, 3] == 30                                      # wrong key stays red


def test_runs_follow_both_tracks_bar_by_bar():
    V = np.full((6, 6), 40.0)
    TE = np.ones((6, 6))
    for i in range(4):
        V[i, i + 1] = 85                                      # A bar i with B bar i+1: 4 green bars
    assert BS._runs(V, TE, 64.0) == (4.0, 4.0)
    V[2, 3] = 75                                              # 70-80: keeps going, half credit; Strict breaks
    assert BS._runs(V, TE, 64.0) == (3.5, 2.0)
    TE[1, 2] = .5                                             # a quiet bar neither adds nor breaks
    assert BS._runs(V, TE, 64.0) == (2.5, 1.0)
    V[:] = 95
    TE[:] = 1
    assert BS._runs(V, TE, 3.0) == (3.0, 3.0)                 # capped


def test_section_share():
    V = np.array([[90.0, 60.0], [40.0, 90.0]])
    TE = np.ones((2, 2))
    sN, sS, _, _ = BS._sections(V, TE, np.array([0]), np.array([2]), np.array([0]), np.array([2]), 90.0)
    assert sN[0, 0] == 100 * (1 + .5 + 0 + 1) / 4 and sS[0, 0] == 50
