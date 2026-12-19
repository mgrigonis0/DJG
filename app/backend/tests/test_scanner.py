import os

from djg_backend.analysis import scanner
from djg_backend.storage.sqlite_store import SQLiteLibraryStore


def write(p, audio, tag=b''):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'wb') as f:
        f.write(tag + audio)


def id3(n=20):
    size = n
    return b'ID3\x04\x00\x00' + bytes([(size >> 21) & 0x7f, (size >> 14) & 0x7f, (size >> 7) & 0x7f, size & 0x7f]) + b'x' * n


def test_scan_duplicates_missing_moved_relink(tmp_path):
    lib = SQLiteLibraryStore(str(tmp_path / 'l.db'))
    root = tmp_path / 'Music'
    write(str(root / 'House' / 'Artist A - One.mp3'), b'audio-one' * 100)
    write(str(root / 'Old' / 'one copy.mp3'), b'audio-one' * 100, id3())     # same audio, different tags
    write(str(root / 'House' / 'Artist B - Two.mp3'), b'audio-two' * 100)
    lib.add_folder(str(root))
    r = scanner.scan(lib)
    assert r['added'] == 2 and r['moved'] == 1
    ts = {t['title']: t for t in lib.list_tracks()}
    assert ts['One']['artist'] == 'Artist A' and len(ts['One']['files']) == 2
    # a file disappears: its track is missing, nothing of yours is deleted
    two = str(root / 'House' / 'Artist B - Two.mp3')
    os.rename(two, str(tmp_path / 'two.mp3'))
    assert scanner.scan(lib)['missing'] == 1
    t2 = lib.get_track(ts['Two']['id'])
    assert not any(f['present'] for f in t2['files'])
    # you relink it
    scanner.relink(lib, t2['id'], str(tmp_path / 'two.mp3'))
    t2 = lib.get_track(t2['id'])
    assert [f['path'] for f in t2['files']] == [str(tmp_path / 'two.mp3')] and t2['files'][0]['present']
    # moving it back into the folder is recognised as the same track
    os.rename(str(tmp_path / 'two.mp3'), str(root / 'Two moved.mp3'))
    r = scanner.scan(lib)
    assert r['added'] == 0 and len(lib.list_tracks()) == 2


def test_remove_linked_folder_and_leave_out_subfolder(tmp_path):
    lib = SQLiteLibraryStore(str(tmp_path / 'l.db'))
    root = tmp_path / 'Music'
    write(str(root / 'House' / 'A - One.mp3'), b'audio-one' * 100)
    write(str(root / 'House' / 'Deep' / 'B - Two.mp3'), b'audio-two' * 100)
    write(str(root / 'Techno' / 'C - Three.mp3'), b'audio-three' * 100)
    other = tmp_path / 'Other'
    write(str(other / 'C - Three copy.mp3'), b'audio-three' * 100)
    scanner.add_folder(lib, str(root))
    scanner.add_folder(lib, str(other))
    scanner.scan(lib)
    ts = {t['title']: t for t in lib.list_tracks()}
    lib.set_track_rating(ts['Two']['id'], 5)
    in_lib = lambda: sorted(t['title'] for t in lib.list_tracks() if t['files'])

    # linking a folder inside a linked one: already in
    try:
        scanner.add_folder(lib, str(root / 'House'))
        assert False
    except ValueError as e:
        assert 'Already' in str(e)

    # leave out a subfolder: its tracks go, and stay gone after a rescan
    r = scanner.remove_folder(lib, str(root / 'House' / 'Deep'))
    assert r == dict(removed='subfolder', files=1)
    scanner.scan(lib)
    assert in_lib() == ['One', 'Three']
    # include it again: back, with your rating
    scanner.include(lib, str(root / 'House' / 'Deep'))
    scanner.scan(lib)
    assert in_lib() == ['One', 'Three', 'Two'] and lib.get_track(ts['Two']['id'])['rating'] == 5

    # linking the left-out subfolder also includes it again
    scanner.remove_folder(lib, str(root / 'House'))
    assert scanner.add_folder(lib, str(root / 'House'))['included']
    assert scanner.excluded(lib) == []

    # unlink a whole folder: its tracks leave, a track with a copy in another linked folder stays
    scanner.remove_folder(lib, str(root / 'House'))
    r = scanner.remove_folder(lib, str(root))
    assert r['removed'] == 'folder' and [f['path'] for f in lib.list_folders()] == [str(other)]
    assert scanner.excluded(lib) == []
    scanner.scan(lib)
    assert in_lib() == ['Three']

    # linking a folder that holds a linked folder takes its place
    scanner.add_folder(lib, str(tmp_path))
    assert [f['path'] for f in lib.list_folders()] == [str(tmp_path)]
    scanner.scan(lib)
    assert in_lib() == ['One', 'Three', 'Two']
