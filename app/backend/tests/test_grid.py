"""Module one (pipeline/grid.py): the first marker and the tempo of made-up tracks whose grid is known exactly."""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..', '..', '..')
sys.path.insert(0, os.path.join(ROOT, 'pipeline'))
sys.path.insert(0, os.path.join(ROOT, 'docs', 'experiments', 'module-one-grid'))
import grid                                                                          # noqa: E402
import synth                                                                         # noqa: E402


def check(y, first, bpm):
    g = grid.find_grid(y)
    assert abs(g['bpm'] - bpm) < .003
    assert abs(g['first'] - first) < .002
    assert g['steady']
    return g


@pytest.mark.parametrize('seed,opening', [(909, 'kick'), (910, 'hats'), (911, 'pad'), (914, 'pickup3'), (915, 'fade'),
                                          (916, 'vinyl'), (917, 'silence'), (922, 'pickup2'), (930, 'pickup1')])
def test_first_marker_and_tempo(seed, opening):
    y, t = synth.make(seed, opening)
    check(y, t['first'], t['bpm'])


def test_silence_in_front_moves_the_marker_by_exactly_that_much():
    y, t = synth.make(918, 'kick')
    a, b = grid.find_grid(y), grid.find_grid(np.concatenate([np.zeros(27210, np.float32), y]))
    assert abs(b['first'] - a['first'] - 27210 / 22050) < .001 and abs(a['bpm'] - b['bpm']) < .002


def test_start_cut_off_in_mid_bar():
    y, t = synth.make(918, 'kick')
    ib = 60 / t['bpm']
    n = int((t['first'] + 5.4 * ib) * 22050)                                          # the next "1" is beat 8
    check(y[n:], t['first'] + 8 * ib - n / 22050, t['bpm'])


def test_no_beat_gives_no_grid():
    r = np.random.default_rng(0)
    for y in (np.zeros(0), np.zeros(22050 * 40), .1 * r.standard_normal(22050 * 40), r.standard_normal(22050 * 3)):
        g = grid.find_grid(y.astype(np.float32))
        assert g is None or not g['sure']


def test_tempo_change_is_not_sure():
    a, t = synth.make(918, 'kick', bpm=108., bars=48)
    b, _ = synth.make(918, 'kick', bpm=124., bars=48)
    assert grid.find_grid(a)['away'] == 0
    g = grid.find_grid(np.concatenate([a, b]))
    assert g['away'] >= grid.AWAY and not g['sure']
