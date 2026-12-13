"""Shared downsample scan state."""
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from qobuz_librarian import config as cfg
from qobuz_librarian.library import (
    artist_scan_store,
    candidate_premise,
    downsample,
    generation_state,
)
from qobuz_librarian.library import hidden as hidden_mod
from qobuz_librarian.library.artist_fingerprint import artist_fingerprint
from qobuz_librarian.library.downsample import DownsampleCandidate

STATE_VERSION = 1
_STATE_LOCK = threading.Lock()


@dataclass
class RefreshResult(artist_scan_store.RefreshResult):
    candidates: list[DownsampleCandidate]
    refresh_started_revision: int = 0


def _candidate_to_dict(c: DownsampleCandidate):
    value = {
        "album_dir": str(c.album_dir),
        "artist": c.artist,
        "title": c.title,
        "n_hires": c.n_hires,
        "n_flac": c.n_flac,
        "source_rates": list(c.source_rates),
        "target_rates": list(c.target_rates),
        "est_saving": c.est_saving,
        "detail": c.detail,
    }
    if c.album:
        value["album"] = c.album
    if c.year:
        value["year"] = c.year
    premise = candidate_premise.capture("downsample", c.album_dir)
    if premise is not None:
        value["_premise"] = premise
    return value


def _candidate_from_dict(data):
    return DownsampleCandidate(
        album_dir=Path(data.get("album_dir") or ""),
        artist=data.get("artist") or "",
        title=data.get("title") or "",
        n_hires=int(data.get("n_hires") or 0),
        n_flac=int(data.get("n_flac") or 0),
        source_rates=list(data.get("source_rates") or []),
        target_rates=list(data.get("target_rates") or []),
        est_saving=int(data.get("est_saving") or 0),
        album=data.get("album") or "",
        year=data.get("year") or "",
    )


_store = artist_scan_store.ArtistScanStore(
    path=lambda: cfg.DOWNSAMPLE_STATE_FILE,
    lock=_STATE_LOCK,
    version=STATE_VERSION,
    what="the saved downsample scan",
    lost="the Downsample results from your last Library refresh",
    surface="downsample",
    write_failure="downsample state write failed ({e}); saved downsample view may be stale",
    candidate_to_dict=_candidate_to_dict,
    candidate_from_dict=_candidate_from_dict,
)


def load():
    return _store.load()


def _write_state(data):
    return _store.write_state(data)


def save(
    result: RefreshResult,
    *,
    preserve_concurrent: bool = False,
    refresh_started_at=None,
    refresh_started_revision=None,
    generation=None,
    revision=None,
):
    return _store.save(
        result,
        load=load,
        write_state=_write_state,
        preserve_concurrent=preserve_concurrent,
        refresh_started_at=refresh_started_at,
        refresh_started_revision=refresh_started_revision,
        generation=generation,
        revision=revision,
    )


def visible_of(candidates, hidden=None):
    """The candidates a user should see. The snapshot keeps kept-hi-res albums
    so bringing one back has a record to restore from, so every path that shows
    scan results filters here."""
    hidden = hidden_mod.load() if hidden is None else hidden
    return [
        cand for cand in candidates
        if not hidden_mod.is_hidden(
            hidden_mod.SCOPE_DOWNSAMPLE, cand.artist, cand.title, hidden)
    ]


def visible_candidates(state=None, hidden=None):
    state = load() if state is None else state
    if not state.get("complete"):
        return []
    hidden = hidden_mod.load() if hidden is None else hidden
    return [
        c for c in state.get("candidates") or []
        if not hidden_mod.is_hidden(
            hidden_mod.SCOPE_DOWNSAMPLE, c.get("artist"), c.get("title"), hidden)
    ]


def update_artist(
    artist_dir: Path,
    *,
    scan_artist: Callable[[Path], list[DownsampleCandidate]] | None = None,
):
    """Re-scan one artist and merge it into the saved downsample snapshot."""
    return _store.update_artist(
        artist_dir, scan_artist or downsample.scan_artist_for_downsample,
        load=load, write_state=_write_state)


def remove_album_dir(album_dir) -> bool:
    """Drop one exact album folder from the saved results without a scan."""
    return _store.remove_album_dir(
        album_dir,
        load=load,
        write_state=_write_state,
        folder_of=lambda c: c.get("album_dir"),
    )


def reseal(resealed) -> bool:
    """Replace each saved row's seal that ``resealed`` gives a fresh one for."""
    def rewrite(rows):
        out = []
        for row in rows:
            fresh = resealed(row.get("_premise"))
            out.append(row if fresh is None else {**row, "_premise": fresh})
        return out

    return _store.rewrite_candidates(
        rewrite, load=load, write_state=_write_state)


def remove_artist(name: str):
    """Remove one artist from the saved downsample snapshot."""
    return _store.remove_artist(name, load=load, write_state=_write_state)


def refresh_for_artists(
    artists: Iterable[Path],
    *,
    hidden=None,
    scan_artist: Callable[[Path], list[DownsampleCandidate]] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_artist: Callable[[Path, list[DownsampleCandidate], Exception | None, int, int], None] | None = None,
    workers: int = 1,
    pool_kwargs: dict | None = None,
    persist: bool = True,
    skip_unchanged: bool = False,
    discovery_errors: dict[str, str] | None = None,
    known_fingerprints: dict[str, str] | None = None,
):
    """Refresh downsample candidates for ``artists`` and persist the result.
    ``known_fingerprints`` are ones this refresh already took, reused instead
    of reading the same folders again; with ``workers`` above one the scans
    overlap in a thread pool, like the upgrade refresh does."""
    refresh_started_at = time.time()
    refresh_started_revision = generation_state.revision()
    if scan_artist is None:
        scan_artist = downsample.scan_artist_for_downsample

    artist_list = list(artists)
    candidates: list[DownsampleCandidate] = []
    artists_scanned: list[str] = []
    errors: dict[str, str] = dict(discovery_errors or {})
    complete = not errors
    total = len(artist_list)
    fingerprints: dict[str, str] = {}
    previous = load() if skip_unchanged else {}
    # Keeping or bringing back a hi-res album is a filter over the saved
    # candidates, not a reason to re-read every artist's files.
    can_reuse = skip_unchanged and previous.get("complete")
    to_scan: list[Path] = []
    reused: list[tuple[Path, list[DownsampleCandidate]]] = []
    fingerprint_failures: list[tuple[Path, Exception]] = []

    for artist_dir in artist_list:
        try:
            fingerprint = ((known_fingerprints or {}).get(artist_dir.name)
                           or artist_fingerprint(artist_dir))
        except Exception as exc:
            fingerprint_failures.append((artist_dir, exc))
            continue
        fingerprints[artist_dir.name] = fingerprint
        if can_reuse and (previous.get("fingerprints") or {}).get(artist_dir.name) == fingerprint:
            reused.append((
                artist_dir,
                _store.candidates_for_artist(previous, artist_dir.name),
            ))
        else:
            to_scan.append(artist_dir)

    def _handle(artist_dir, found, error, done):
        nonlocal complete
        filtered: list[DownsampleCandidate] = []
        if error is None:
            found_list = list(found)
            candidates.extend(found_list)
            filtered = visible_of(found_list, hidden)
        else:
            errors[artist_dir.name] = str(error)
            complete = False
        artists_scanned.append(artist_dir.name)
        if on_artist is not None:
            on_artist(artist_dir, filtered, error, done, total)

    done_count = 0
    for artist_dir, error in fingerprint_failures:
        done_count += 1
        _handle(artist_dir, [], error, done_count)
    for artist_dir, existing in reused:
        done_count += 1
        _handle(artist_dir, existing, None, done_count)

    if workers <= 1 or len(to_scan) <= 1:
        for artist_dir in to_scan:
            if cancel_check is not None and cancel_check():
                complete = False
                break
            done_count += 1
            try:
                _handle(artist_dir, scan_artist(artist_dir), None, done_count)
            except Exception as exc:
                _handle(artist_dir, [], exc, done_count)
    else:
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="downsamplestate",
                                **(pool_kwargs or {})) as ex:
            futures = {ex.submit(scan_artist, artist_dir): artist_dir
                       for artist_dir in to_scan}
            for fut in as_completed(list(futures)):
                artist_dir = futures.pop(fut)
                if cancel_check is not None and cancel_check():
                    complete = False
                    for pending in futures:
                        pending.cancel()
                    break
                done_count += 1
                try:
                    _handle(artist_dir, fut.result(), None, done_count)
                except Exception as exc:
                    _handle(artist_dir, [], exc, done_count)

    result = RefreshResult(
        candidates, artists_scanned, errors, complete, fingerprints,
        refresh_started_at, refresh_started_revision)
    return artist_scan_store.finish_refresh(result, persist=persist, save=save)
