"""Bass clash meter (harmony/bassclash.py) and the playing track without its bass (scorer.without_bass), on made-up
tracks: each beat is 3 registers (bass, mid, high) x 12 notes."""
import numpy as np

from djg_backend.harmony import scorer as H, bassclash as BC, barscore

NN = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def det(bass, mid, high, bars=16):
    beats = []
    for _ in range(bars * 4):
        R = np.zeros((3, 12))
        for reg, notes in enumerate((bass, mid, high)):
            for n in notes:
                R[reg, NN.index(n)] = 10
        beats.append(R.tolist())
    ch = np.array(beats).sum((0, 1))
    return dict(R=beats, phrases={'16': [dict(b0=0, b1=bars, chroma=(ch / ch.max()).tolist())]})


def track(*a, nobass=False):
    d = det(*a)
    return H.Track(d, grids=(16,), nobass=nobass)


def both(a, b):
    r = BC.pair_bass(a, b, grids=(16,))[16]
    return r['b'][0][0], [NN[x] for x in r['bp'][0][0]], r


def test_basses_a_semitone_apart_clash():
    v, notes, r = both(track(['G'], ['F#', 'C#'], ['C#']), track(['F#'], ['C#'], ['G#', 'C#']))
    assert v < 57 and notes == ['G', 'F#']
    assert r['w']['b'][0][0] == v                          # one section = the whole track


def test_same_bass_can_cross():
    t = track(['A'], ['A', 'C#', 'E'], ['E'])
    assert both(t, t)[0] >= 74


def test_no_bass_is_safe():
    assert both(track([], ['C', 'E', 'G'], []), track(['C#'], ['C#', 'F'], ['G#']))[0] == H.P['safe']


def test_without_bass_drops_the_bass_and_its_notes():
    d = H.without_bass(det(['G'], ['F#', 'C#'], ['C#']))
    R = np.array(d['R'])
    assert not R[:, 0].any() and R[:, 1:].any()
    ch = d['phrases']['16'][0]['chroma']
    assert ch[NN.index('G')] == 0 and ch[NN.index('C#')] == 1


def test_strip_hears_the_playing_bass_only_when_it_is_kept():
    """Cap-like playing track (bass on G) over invercargirl-like leads on G#: red with the bass, better once it is cut"""
    nxt = track(['F#'], ['C#', 'F#', 'A'], ['G#', 'C#'])
    full = barscore.pair_sections(track(['G'], ['F#', 'C#'], ['C#']), nxt, grids=(16,))[16][0][0, 0]
    cut = barscore.pair_sections(track(['G'], ['F#', 'C#'], ['C#'], nobass=True), nxt, grids=(16,))[16][0][0, 0]
    assert cut > full


def test_track_over_itself_stays_perfect_with_the_bass_cut():
    """A bass swap of a track with itself adds no new roughness: the chord fit's baseline must have the same shape as
    the cut playing track against the whole incoming one (the 19 Dec build compared it with whole-bar self roughness,
    which pulled every bass-heavy pair down)."""
    a = (['A'], ['C#', 'E', 'G#'], ['E', 'B'])
    full, cut = track(*a), track(*a, nobass=True)
    F = barscore.bar_matrix(cut, full)[2]
    assert np.allclose(F, 95)
    assert barscore.pair_runs(cut, full, grids=(16,))[16] == barscore.pair_runs(full, full, grids=(16,))[16]
