"""Bass clash meter (harmony/bassclash.py) on made-up tracks: each beat is 3 registers (bass, mid, high) x 12 notes."""
import numpy as np

from djg_backend.harmony import scorer as H, bassclash as BC

NN = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def track(bass, mid, high, bars=16):
    beats = []
    for _ in range(bars * 4):
        R = np.zeros((3, 12))
        for reg, notes in enumerate((bass, mid, high)):
            for n in notes:
                R[reg, NN.index(n)] = 10
        beats.append(R.tolist())
    ch = np.array(beats).sum((0, 1))
    return H.Track(dict(R=beats, phrases={'16': [dict(b0=0, b1=bars, chroma=(ch / ch.max()).tolist())]}), grids=(16,))


def cell(r, k):
    return r[k][0][0], r[k + 'p'][0][0]


def test_bass_on_flat_2nd_under_leads_on_g_sharp():
    """Cap-like: F# minor with the bass on G; invercargirl-like: F# minor, bass on F#, leads C# and G#"""
    cap = track(['G'], ['F#', 'C#'], ['C#'])
    inv = track(['F#'], ['C#'], ['G#', 'C#'])
    r = BC.pair_bass(cap, inv, grids=(16,))[16]
    o, op = cell(r, 'o')
    n, _ = cell(r, 'n')
    assert o < 57 and n >= 74                            # Now's bass is the problem, Next's is fine
    assert [NN[x] for x in op] == ['G', 'G#']
    b, bp = cell(r, 'b')
    assert b < 74 and [NN[x] for x in bp] == ['G', 'F#']  # G and F# basses a semitone apart: don't cross
    assert r['w']['o'][0][0] == o                         # one section = the whole track


def test_same_track_basses_can_cross():
    t = track(['A'], ['A', 'C#', 'E'], ['E'])
    r = BC.pair_bass(t, t, grids=(16,))[16]
    assert min(r['o'][0][0], r['n'][0][0], r['b'][0][0]) >= 74


def test_no_bass_is_safe():
    a = track([], ['C', 'E', 'G'], [])
    b = track(['C#'], ['C#', 'F'], ['G#'])
    r = BC.pair_bass(a, b, grids=(16,))[16]
    assert r['o'][0][0] == H.P['safe'] and r['b'][0][0] == H.P['safe']
