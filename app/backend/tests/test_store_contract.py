"""The shared test suite every storage implementation must pass (data model 8.1, rule 5).
To test another store, add a factory to STORES."""
import pytest

from djg_backend.storage.interface import RefusedLink
from djg_backend.storage.sqlite_store import SQLiteAnalysisStore, SQLiteLibraryStore

STORES = {'sqlite': lambda tmp: (SQLiteLibraryStore(str(tmp / 'library.db')), SQLiteAnalysisStore(str(tmp / 'analysis.db')))}


@pytest.fixture(params=list(STORES))
def stores(request, tmp_path):
    return STORES[request.param](tmp_path)


@pytest.fixture
def lib(stores):
    return stores[0]


@pytest.fixture
def ana(stores):
    return stores[1]


def tracks(lib, n):
    return [lib.add_track(f'fp{i}', f'Artist {i}', f'Title {i}', 200 + i)['id'] for i in range(n)]


def test_tracks_files_and_fingerprint(lib):
    a, = tracks(lib, 1)
    lib.set_file(a, '/m/a.mp3', 10, 1.0)
    lib.set_file(a, '/old/a.mp3', 10, 1.0)          # same audio in a second folder: one track, two files
    t = lib.get_track(a)
    assert [f['path'] for f in t['files']] == ['/m/a.mp3', '/old/a.mp3']
    assert lib.find_track_by_fingerprint('fp0')['id'] == a
    lib.set_file_present('/m/a.mp3', False)
    assert [f['present'] for f in lib.get_track(a)['files']] == [False, True]
    assert lib.find_file('/old/a.mp3')['track_id'] == a


def test_transitions_are_directed_and_rated(lib):
    a, b = tracks(lib, 2)
    lib.set_transition_rating(a, b, 4)
    assert lib.get_transition(a, b)['rating'] == 4
    assert lib.get_transition(b, a) is None
    lib.set_transition_rating(a, b, None)
    assert lib.get_transition(a, b)['rating'] is None
    with pytest.raises(ValueError):
        lib.set_transition_rating(a, b, 6)


def test_notes_and_tags_on_tracks_and_transitions(lib):
    a, b = tracks(lib, 2)
    lib.add_note({'track': a}, 'long intro')
    n = lib.add_note({'from': a, 'to': b}, 'swap bass on the 1')
    assert [x['text'] for x in lib.list_notes({'from': a, 'to': b})] == ['swap bass on the 1']
    assert lib.list_notes({'from': b, 'to': a}) == []
    lib.delete_note(n['id'])
    assert lib.list_notes({'from': a, 'to': b}) == []
    t = lib.create_tag('🔥', 'peak time')
    with pytest.raises(ValueError):
        lib.create_tag('', '')
    lib.assign_tag(t['id'], {'track': a})                  # rating left untouched
    lib.assign_tag(t['id'], {'from': a, 'to': b}, 5)
    lib.assign_tag(t['id'], {'track': a}, 3)               # re-assigning changes the rating
    asg = lib.list_tag_assignments(tag_id=t['id'])
    assert sorted((('track' in x['target']), x['rating']) for x in asg) == [(False, 5), (True, 3)]
    assert [x['id'] for x in lib.search_tags('peak')] == [t['id']]
    assert [x['id'] for x in lib.list_transitions(tag=t['id'])] == [lib.get_transition(a, b)['id']]
    lib.unassign_tag(t['id'], {'track': a})
    assert len(lib.list_tag_assignments(tag_id=t['id'])) == 1
    lib.delete_tag(t['id'])
    assert lib.list_tag_assignments() == []


def test_track_rating_and_edit(lib):
    a, = tracks(lib, 1)
    lib.set_track_rating(a, 5)
    lib.set_track_edit(a, camelot='8A', bpm=None, energy=6.5)
    t = lib.get_track(a)
    assert t['rating'] == 5 and t['edit'] == {'camelot': '8A', 'bpm': None, 'energy': 6.5}
    lib.clear_track_edit(a)
    assert lib.get_track(a)['edit'] is None


def test_branching_graph_rejoin_and_refusal(lib):
    a, b, c1, c2, f = tracks(lib, 5)
    g = lib.create_graph('Branch and rejoin')['id']
    n = {k: lib.add_node(g, t)['id'] for k, t in dict(a=a, b=b, c1=c1, c2=c2, f=f).items()}
    for x, y in [('a', 'b'), ('b', 'c1'), ('b', 'c2'), ('c1', 'f'), ('c2', 'f')]:
        lib.add_link(n[x], n[y])
    full = lib.load_graph(g)
    assert len(full['nodes']) == 5 and len(full['links']) == 5
    # every link is a transition
    assert lib.get_transition(b, c1) is not None
    assert lib.graphs_using_transition(c2, f) == [g]
    # a loop would play a track twice
    with pytest.raises(RefusedLink):
        lib.add_link(n['f'], n['a'])
    # the same track on two branches that rejoin is fine...
    x1 = lib.add_node(g, a)['id']
    # ...but not twice on one route: a -> b -> ... -> f -> a(again)
    with pytest.raises(RefusedLink):
        lib.add_link(n['f'], x1)
    lib.remove_link(n['b'], n['c2'])
    assert len(lib.load_graph(g)['links']) == 4
    lib.remove_node(n['f'])
    assert len(lib.load_graph(g)['links']) == 2


def test_same_track_on_two_branches(lib):
    a, b, c, d = tracks(lib, 4)
    g = lib.create_graph('g')['id']
    na, nb, nc = (lib.add_node(g, t)['id'] for t in (a, b, c))
    nd1, nd2 = lib.add_node(g, d)['id'], lib.add_node(g, d)['id']
    lib.add_link(na, nb); lib.add_link(na, nc)
    lib.add_link(nb, nd1); lib.add_link(nc, nd2)            # d on both branches: allowed


def test_recorded_play_is_a_graph(lib):
    a, b, c = tracks(lib, 3)
    g = lib.create_graph('Last set', kind='autosave', meta={'from': 'free play'})['id']
    prev = None
    for t in (a, b, c):
        nid = lib.add_node(g, t)['id']
        if prev:
            lib.add_link(prev, nid)
        prev = nid
    full = lib.load_graph(g)
    assert full['kind'] == 'autosave' and full['meta'] == {'from': 'free play'} and len(full['links']) == 2
    lib.rename_graph(g, 'Kept')
    assert [x['name'] for x in lib.list_graphs()] == ['Kept']
    lib.delete_graph(g)
    assert lib.list_graphs() == []


def test_crates_presets_settings(lib):
    a, b = tracks(lib, 2)
    c = lib.create_crate('Friday')['id']
    lib.add_to_crate(c, b); lib.add_to_crate(c, a); lib.add_to_crate(c, a)
    assert lib.list_crates()[0]['tracks'] == [b, a]
    lib.remove_from_crate(c, b)
    assert lib.list_crates()[0]['tracks'] == [a]
    p = lib.save_preset('Harmonic first', {'filters': [{'type': 'key', 'w': 100}]})
    assert lib.list_presets()[0]['settings']['filters'][0]['type'] == 'key'
    lib.delete_preset(p['id'])
    assert lib.list_presets() == []
    lib.set_setting('harm', {'grid': 16})
    assert lib.get_setting('harm') == {'grid': 16}
    lib.set_setting('harm', None)
    assert lib.get_setting('harm', 'x') == 'x'


def test_reanalysis_keeps_your_layer(lib, ana):
    a, b = tracks(lib, 2)
    lib.set_track_rating(a, 4)
    lib.set_transition_rating(a, b, 5)
    lib.add_note({'track': a}, 'keep me')
    v1, v2 = {'energy': '3.1'}, {'energy': '3.2'}
    ana.save_analysis(a, v1, {'energy': 6.0}, [{'name': 'A minor'}], {'R': [1]})
    assert ana.tracks_needing_analysis([a, b], v1) == [b]
    assert ana.tracks_needing_analysis([a, b], v2) == [a, b]
    ana.save_analysis(a, v2, {'energy': 6.4}, [{'name': 'A minor'}], {'R': [2]})
    assert ana.get_latest_summary(a)['energy'] == 6.4 and ana.get_detail(a) == {'R': [2]}
    assert ana.list_summaries() == {a: {'energy': 6.4}}
    assert lib.get_track(a)['rating'] == 4 and lib.get_transition(a, b)['rating'] == 5
    assert lib.list_notes({'track': a})[0]['text'] == 'keep me'
    ana.save_failure(b, v2, 'cannot decode')
    assert ana.status(b, v2) == 'failed' and ana.failures(v2) == {b: 'cannot decode'}
    assert ana.tracks_needing_analysis([b], v2) == []
    ana.forget(a)
    assert ana.get_detail(a) is None
