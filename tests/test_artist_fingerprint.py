"""The artist fingerprint digest must not change shape.

Refresh states (upgrade, downsample, quality) persist fingerprints keyed by
artist name and skip artists whose fingerprint matches. A different digest
algorithm would mark every artist changed on first refresh (harmless but
wasteful) - or worse, miss real changes - so the scandir walker here is held
byte-for-byte to the os.walk algorithm the saved states were written with.
"""
import hashlib
import os
import stat as stat_mod
from pathlib import Path

from qobuz_librarian.library.artist_fingerprint import artist_fingerprint


def _reference_fingerprint(artist_dir: Path) -> str:
    """The original os.walk implementation, kept as the digest spec."""
    h = hashlib.sha256()
    rows: list[tuple[str, int, int, int]] = []

    for dirpath, dirnames, filenames in os.walk(artist_dir, followlinks=False):
        dp = Path(dirpath)
        for name in [*dirnames, *filenames]:
            path = dp / name
            try:
                st = path.stat()
            except OSError:
                continue
            if stat_mod.S_ISREG(st.st_mode):
                rows.append((path.relative_to(artist_dir).as_posix(),
                             int(st.st_mtime_ns), int(st.st_size),
                             int(st.st_ctime_ns)))

    for rel, mtime_ns, size, ctime_ns in sorted(rows):
        h.update(rel.encode("utf-8", "surrogateescape"))
        h.update(b"\0")
        h.update(str(mtime_ns).encode("ascii"))
        h.update(b"\0")
        h.update(str(size).encode("ascii"))
        h.update(b"\0")
        h.update(str(ctime_ns).encode("ascii"))
        h.update(b"\0")
    return h.hexdigest()


def _build_artist_tree(tmp_path: Path) -> Path:
    """Nesting, symlinks of every kind, an empty folder and non-audio files."""
    artist = tmp_path / "Artist"
    album = artist / "2011 Album"
    deep = album / "cd2" / "sub"
    deep.mkdir(parents=True)
    (album / "01 Song.flac").write_bytes(b"a" * 10)
    (album / "cover.jpg").write_bytes(b"j" * 3)
    (deep / "02 Song.flac").write_bytes(b"b" * 7)
    (artist / "empty").mkdir()
    # A symlinked file counts through its target; a symlinked directory is
    # never descended into (its target's files belong to another artist); a
    # broken link is simply not a regular file.
    os.symlink(album / "cover.jpg", artist / "linked-cover.jpg")
    outside = tmp_path / "Elsewhere"
    outside.mkdir()
    (outside / "not mine.flac").write_bytes(b"x")
    os.symlink(outside, artist / "linked-album")
    os.symlink(tmp_path / "missing-target", album / "broken.flac")
    (album / "café - live").mkdir()
    (album / "café - live" / "03 Été.flac").write_bytes(b"c")
    return artist


def test_digest_matches_the_os_walk_reference(tmp_path):
    artist = _build_artist_tree(tmp_path)
    assert artist_fingerprint(artist) == _reference_fingerprint(artist)


def test_fingerprint_is_stable_and_detects_changes(tmp_path):
    artist = _build_artist_tree(tmp_path)
    song = artist / "2011 Album" / "01 Song.flac"

    first = artist_fingerprint(artist)
    assert artist_fingerprint(artist) == first

    song.write_bytes(b"a" * 11)  # size change
    second = artist_fingerprint(artist)
    assert second != first

    os.utime(song, ns=(1_000_000_000_000_000_000, 1_000_000_000_000_000_000))
    assert artist_fingerprint(artist) != second


def test_an_unreadable_subtree_raises_like_the_walk_did(
        tmp_path, monkeypatch):
    import pytest

    artist = _build_artist_tree(tmp_path)
    album = artist / "2011 Album"

    real_scandir = os.scandir

    def denied(path, *args, **kwargs):
        if str(path) == str(album / "cd2"):
            raise PermissionError(13, "Permission denied")
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr(os, "scandir", denied)
    # The scan flow distinguishes an unreadable artist from an empty one by
    # the fingerprint raising; the walker must not swallow the failure.
    with pytest.raises(PermissionError):
        artist_fingerprint(artist)


def test_empty_artist_folder_hashes_like_the_reference(tmp_path):
    artist = tmp_path / "Empty Artist"
    artist.mkdir()
    assert artist_fingerprint(artist) == _reference_fingerprint(artist)
