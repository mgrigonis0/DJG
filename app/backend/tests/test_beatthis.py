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
