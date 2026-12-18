"""Library scan: finds audio files in the folders you added, recognises tracks by their audio (so a moved, renamed or
duplicated file is the same track), and marks files that are gone as missing. Never deletes anything of yours."""
import contextlib
import hashlib
import os

AUDIO_EXT = {'.mp3', '.wav', '.aif', '.aiff', '.flac', '.ogg'}   # what the bundled decoder (libsndfile) reads


def _audio_span(path):
    """Byte range of the audio itself: skips an ID3v2 header and an ID3v1 trailer, so editing tags doesn't make the
    same audio look like a new track."""
    size = os.path.getsize(path)
    start, end = 0, size
    with open(path, 'rb') as f:
        head = f.read(10)
        if len(head) == 10 and head[:3] == b'ID3':
            n = ((head[6] & 0x7f) << 21) | ((head[7] & 0x7f) << 14) | ((head[8] & 0x7f) << 7) | (head[9] & 0x7f)
            start = 10 + n + (10 if head[5] & 0x10 else 0)
        if size >= 128:
            f.seek(size - 128)
            if f.read(3) == b'TAG':
                end = size - 128
    return start, max(start, end)


def fingerprint(path):
    start, end = _audio_span(path)
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        f.seek(start)
        left = end - start
        while left > 0:
            b = f.read(min(1 << 20, left))
            if not b:
                break
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def read_tags(path):
    """artist, title, duration from the file's tags; falls back to "Artist - Title" in the file name."""
    artist = title = None
    duration = None
    try:
        from tinytag import TinyTag
        t = TinyTag.get(path)
        artist, title, duration = (t.artist or None), (t.title or None), t.duration
    except Exception:
        pass
    if not title:
        stem = os.path.splitext(os.path.basename(path))[0]
        if ' - ' in stem and not artist:
            artist, title = stem.split(' - ', 1)
        else:
            title = stem
    return (artist or '').strip(), title.strip(), duration


def walk(folder):
    # sorted, so a scan always meets files in the same order (the first copy of a duplicate gives the track its tags)
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.'))
        for f in sorted(files):
            if f.startswith('.'):
                continue
            if os.path.splitext(f)[1].lower() in AUDIO_EXT:
                yield os.path.join(root, f)


def under(path, folders):
    return any(path == f or path.startswith(f.rstrip(os.sep) + os.sep) for f in folders)


def scan(lib, progress=None):
    """Brings the library in line with the folders on disk. Returns counts."""
    folders = [f['path'] for f in lib.list_folders()]
    seen = set()
    added = moved = 0
    paths = []
    for folder in folders:
        if os.path.isdir(folder):
            paths.extend(walk(folder))
    for i, p in enumerate(paths):
        if progress:
            progress(i, len(paths), p)
        seen.add(p)
        try:
            st = os.stat(p)
        except OSError:
            continue
        known = lib.find_file(p)
        if known and known['size'] == st.st_size and abs((known['mtime'] or 0) - st.st_mtime) < 1e-3:
            if not known['present']:
                lib.set_file_present(p, True)
            continue
        try:
            fp = fingerprint(p)
        except OSError:
            continue
        with batch(lib):          # this file's changes saved together (reading and hashing stay outside)
            added, moved = _record(lib, p, st, known, fp, added, moved)
    # files we know about that weren't found (inside the scanned folders, or anywhere if the file is gone)
    missing = 0
    with batch(lib):
        missing = _missing(lib, seen)
    return dict(files=len(paths), added=added, moved=moved, missing=missing)


def batch(lib):
    b = getattr(lib, 'batch', None)
    return b() if b else contextlib.nullcontext()


def _record(lib, p, st, known, fp, added, moved):
    t = lib.find_track_by_fingerprint(fp)
    if t is None:
        if known:   # the file at this path was replaced by different audio: it's a new track now
            lib.remove_file(p)
        artist, title, dur = read_tags(p)
        t = lib.add_track(fp, artist, title, dur)
        added += 1
    elif not known:
        moved += 1  # same audio found at a new path (moved, renamed, or a second copy)
    lib.set_file(t['id'], p, st.st_size, st.st_mtime, True)
    return added, moved


def _missing(lib, seen):
    missing = 0
    for t in lib.list_tracks():
        for f in t['files']:
            if f['path'] in seen:
                continue
            exists = os.path.exists(f['path'])   # a relinked file can sit outside your folders and still be fine
            if f['present'] and not exists:
                lib.set_file_present(f['path'], False)
                missing += 1
            elif not f['present'] and exists:
                lib.set_file_present(f['path'], True)
    return missing


def relink(lib, track_id, new_path):
    """You picked the file for a missing track. Its missing paths are replaced by the new one."""
    st = os.stat(new_path)
    for f in lib.get_track(track_id)['files']:
        if not f['present']:
            lib.remove_file(f['path'])
    lib.set_file(track_id, new_path, st.st_size, st.st_mtime, True)
