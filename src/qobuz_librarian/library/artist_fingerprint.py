"""Cheap local fingerprint for an artist folder.

The library refresh uses this to skip unchanged artist folders after a full
baseline exists. It deliberately uses only local file facts, not audio parsing,
so the check stays fast on large libraries and network mounts. Every file
counts, not only audio, and its ctime with it, because a review's receipt
covers the whole album folder and only a refresh rebuilds it.

The walk is a d_type-driven os.scandir recursion rather than an os.walk over
Path objects: directories are never statted (they were filtered out of the
digest anyway, so skipping their stat is the whole win on network mounts,
where it was half the round trips), and regular files are recognised from the
dirent where the filesystem provides that. The digest inputs - the same file
rows, the same separators, the same sort - are unchanged, so fingerprints
saved by earlier refresh states stay valid.
"""
import hashlib
import os
from pathlib import Path


def _walk_artist_files(root: str, prefix: str, rows: list) -> None:
    """Collect (relative path, mtime_ns, size, ctime_ns) for every regular
    file under root.

    Symlinked directories are never descended into, and file symlinks are
    statted through their target - exactly what iter_tree_no_symlinks plus
    Path.stat() produced, so the digest is byte-identical to the old one. A
    failed scandir propagates, like the os.walk onerror handler with no
    errors list: an unreadable subtree must surface, not hash as "empty"."""
    with os.scandir(root) as it:
        for entry in it:
            # A failed classification (no d_type and an unreadable dirent)
            # surfaces, the way os.walk routes it to its onerror handler;
            # only the per-file stat below is tolerated, like path.stat().
            if entry.is_dir(follow_symlinks=False):
                _walk_artist_files(entry.path, f"{prefix}{entry.name}/",
                                   rows)
                continue
            try:
                if entry.is_file(follow_symlinks=True):
                    st = entry.stat(follow_symlinks=True)
                    rows.append((
                        f"{prefix}{entry.name}",
                        int(st.st_mtime_ns), int(st.st_size),
                        int(st.st_ctime_ns)))
            except OSError:
                continue


def artist_fingerprint(artist_dir: Path) -> str:
    """Return a stable signature for the files under ``artist_dir``."""
    rows: list[tuple[str, int, int, int]] = []
    _walk_artist_files(os.fspath(artist_dir), "", rows)
    rows.sort()

    h = hashlib.sha256()
    for rel, mtime_ns, size, ctime_ns in rows:
        h.update(rel.encode("utf-8", "surrogateescape"))
        h.update(f"\0{mtime_ns}\0{size}\0{ctime_ns}\0".encode("ascii"))
    return h.hexdigest()
