"""The numpy downbeat network (pipeline/beatthis.py) gives the same outputs as onnxruntime on the original model.
Reference: tests/data/beatthis_ref.npz, made with onnxruntime 1.32 from openmirlab/beat-this-onnx beat_this_small0.onnx."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'pipeline'))


def test_network_matches_onnxruntime():
    import beatthis
    ref = np.load(os.path.join(os.path.dirname(__file__), 'data', 'beatthis_ref.npz'))
    b, d = beatthis.network(ref['spect'])
    assert np.abs(b - ref['beat']).max() < 1e-3 and np.abs(d - ref['downbeat']).max() < 1e-3


def test_phase_path_changes_once_for_a_stray_half_bar():
    import beatthis
    ev = np.zeros(200)
    ev[0:100:4] = 1                                            # bar 1 on beats 0, 4, 8, ...
    ev[102:200:4] = 1                                          # two beats inserted: then on 102, 106, ...
    ph, n = beatthis.phase_path(ev, 4.0)
    assert n == 1 and ph[0] == 0 and ph[-1] == 2


def test_grid_fit_finds_the_tempo_librosa_rounded():
    """Network beats at 126.0 BPM heard in three 10 s slices a minute apart; librosa says 126.19. The grid must take
    126.0 and sit on the network's beats, or bars slide most of a beat over a track (19 Dec 2026)."""
    import beatthis
    n = 50 * 200
    bl = np.full(n, -50., np.float32)
    have = np.zeros(n, bool)
    ibi, a0 = 60 / 126.0, .31
    for st in (0, 3000, 6000):
        have[st:st + 500] = True
        bl[st:st + 500] = -5.
    for k in range(int(200 / ibi)):
        f = (a0 + k * ibi) * 50
        i = int(round(f))
        if i < n and have[i]:
            bl[max(0, i - 2):i + 3] = 6. - 2 * np.abs(np.arange(max(0, i - 2), min(n, i + 3)) - f)
    g = beatthis.grid_fit(bl, have, 60 / 126.19)
    assert g is not None
    assert abs(60 / g[1] - 126.0) < .02 and abs(g[0] - a0) < .01
