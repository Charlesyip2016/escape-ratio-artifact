"""Shared helpers for the analysis scripts.

The escape datasets are read from the repositories that publish them rather than
vendored here, so this repository does not have to mirror someone else's release.
What it does instead is **pin** them: every fetch is made at a commit recorded in
``pins.json``, never at the default branch.  A re-run therefore reads the same
bytes the committed artifacts under ``results/`` were produced from, and a
disagreement between a re-run and those artifacts means the code changed rather
than the upstream data having moved underneath.

Set ``ESCAPE_RATIO_UNPINNED=1`` to fetch from the default branch instead.  That
is for deliberately checking whether upstream has moved, not for producing
results: an unpinned run is not reproducible and must not be committed.

Set ``ESCAPE_RATIO_OFFLINE=1`` to refuse the network altogether: a file that is
not already in the on-disk cache is then an error rather than a download.  That
is for a re-run that is meant to read only bytes it has already seen -- the
sensitivity analyses that re-read the same selections as the committed
artifacts, where a miss would mean the selection had drifted, not that the
network was down.

The only vendored inputs are the AAV ones under ``data/aav/``, which come from a
repository that distributes processed tables rather than raw reads.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
RESULTS = HERE / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
PINS_FILE = HERE / "pins.json"

#: Cached tree listings, keyed by repository and ref.
#:
#: A tree listing costs one API request against an unauthenticated limit of 60
#: per hour, and the pipeline needs a tree for every dataset it reads -- more
#: than the hourly budget allows in one sitting.  A pinned commit's tree is
#: immutable, so caching it is exact rather than an approximation: the cached
#: listing is the same list the API would return.  Unpinned (``HEAD``) listings
#: are deliberately *not* cached, because those do change.
CACHE = HERE / ".cache" / "trees"

#: Cached raw file contents, keyed by the full URL (which carries the commit).
#: A commit's bytes cannot change, so this is exact; see ``http``.
FILE_CACHE = HERE / ".cache" / "files"

#: URLs ``http`` had to fetch rather than serve from the cache, so a run can
#: report what it read off the network instead of asserting that it read nothing.
NETWORK_READS: list[str] = []

#: the organisation whose members run a common escape pipeline and publish, per
#: selection, the numerator, the denominator and the derived escape value
ORG = "dms-vep"

#: The ref used for repositories with no pin -- the discovery step, which asks
#: what exists before a pin can apply.
#:
#: ``HEAD`` rather than ``main``: the API and the raw endpoint both resolve it to
#: whatever the default branch is called, and several of these repositories use
#: ``master``.  Hardcoding ``main`` silently excluded every one of them -- ten of
#: the 52 repositories failed to list in the run this repository shipped, five of
#: which had the multi-library structure the analysis was looking for.
DEFAULT_BRANCH = "HEAD"

#: the only hosts this module will fetch from.  Repository names and file paths
#: come from pins.json and from API responses, so they are not trusted to
#: determine *where* a request goes -- only what is asked of these hosts.
ALLOWED_HOSTS = frozenset({"api.github.com", "raw.githubusercontent.com"})


def _pins() -> dict:
    if not PINS_FILE.exists():
        return {}
    payload = json.loads(PINS_FILE.read_text(encoding="utf-8"))
    return payload.get("repositories", {})


def unpinned() -> bool:
    """True when the caller has deliberately opted out of the pins."""
    return os.environ.get("ESCAPE_RATIO_UNPINNED", "") not in ("", "0", "false")


def offline() -> bool:
    """True when the caller has refused the network: a cache miss is an error."""
    return os.environ.get("ESCAPE_RATIO_OFFLINE", "") not in ("", "0", "false")


def full_repo(repo: str) -> str:
    """``RSV_Long_F_DMS`` -> ``dms-vep/RSV_Long_F_DMS``."""
    return repo if "/" in repo else f"{ORG}/{repo}"


def ref_for(repo: str, required: bool = True) -> str:
    """The commit to fetch ``repo`` at, or the default branch if unpinned.

    ``required=False`` is for the discovery step, which asks the API what exists
    before any pin can apply.  Every analysis script uses the default: fetching
    an unpinned repository would silently make its results irreproducible.
    """
    if unpinned():
        return DEFAULT_BRANCH
    pin = _pins().get(full_repo(repo))
    if pin and pin.get("commit"):
        return pin["commit"]
    if not required:
        return DEFAULT_BRANCH
    raise RuntimeError(
        f"no pin for {full_repo(repo)} in {PINS_FILE.name}.  Add one with "
        f"analysis/10_manage_pins.py, or set ESCAPE_RATIO_UNPINNED=1 to fetch "
        f"the default branch (not reproducible).")


def pin_of(repo: str) -> dict:
    """The full pin record for a repository, or an empty dict."""
    return _pins().get(full_repo(repo), {})


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects.

    A redirect could leave the allowlisted host, and it would do so after the
    host check has already passed.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        raise urllib.error.HTTPError(req.full_url, code, "redirect blocked",
                                     headers, fp)


_OPENER = urllib.request.build_opener(_NoRedirect)


def _check_url(url: str) -> None:
    """Allow only https URLs to the allowlisted hosts, resolving to public IPs."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https":
        raise ValueError(f"refusing non-https URL: {url}")
    if parts.hostname not in ALLOWED_HOSTS:
        raise ValueError(f"refusing host {parts.hostname!r} (not allowlisted)")
    for info in socket.getaddrinfo(parts.hostname, 443,
                                   type=socket.SOCK_STREAM):
        address = ipaddress.ip_address(info[4][0])
        if not address.is_global or address.is_multicast:
            raise ValueError(f"refusing non-public address {address} "
                             f"for {parts.hostname}")


def http(url: str, attempts: int = 6, timeout: int = 90,
         cache: bool = True) -> bytes:
    """GET with retries, restricted to the two GitHub hosts this analysis uses.

    The link to github.com from the machine this was developed on was
    intermittent -- blocked outright at one point, reachable later, dropping
    mid-run at others -- so nothing is fetched once and trusted.

    Raw-content URLs that name a commit are cached on disk.  A commit's content
    cannot change, so the cache is exact rather than an approximation, and it
    makes a re-run cost minutes instead of the hour the downloads take.  The
    cache key is the URL, which contains the commit, so moving a pin misses the
    cache by construction rather than serving stale bytes.

    API listings are not cached here -- ``dataset_tree`` handles those, and a
    ``HEAD`` listing must stay live.
    """
    _check_url(url)
    key = None
    if cache and "raw.githubusercontent.com" in url:
        key = FILE_CACHE / (hashlib.sha256(
            url.encode("utf-8")).hexdigest()[:32] + ".bin")
        if key.exists():
            return key.read_bytes()
        if key is not None and offline():
            raise RuntimeError(f"not in the file cache, and offline: {url}")
        if key is not None:
            NETWORK_READS.append(url)

    request = urllib.request.Request(
        url, headers={"User-Agent": "escape-ratio-artifact/1.0"})
    last = None
    for attempt in range(attempts):
        try:
            with _OPENER.open(request, timeout=timeout) as response:
                payload = response.read()
                if key is not None:
                    FILE_CACHE.mkdir(parents=True, exist_ok=True)
                    key.write_bytes(payload)
                return payload
        except Exception as exc:                                # noqa: BLE001
            last = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed {attempts} times: {last}")


def tree_url(repo: str, ref: str | None = None) -> str:
    """The API URL listing every blob in a repository at one revision.

    The Git Trees API accepts a commit SHA wherever it accepts a branch name, so
    the pinned revision lists exactly the tree the artifacts were built from.
    """
    full = full_repo(repo)
    return (f"https://api.github.com/repos/{full}/git/trees/"
            f"{ref or ref_for(repo)}?recursive=1")


def raw_url(repo: str, path: str, ref: str | None = None) -> str:
    """The raw-content URL of one file at one revision."""
    full = full_repo(repo)
    return (f"https://raw.githubusercontent.com/{full}/"
            f"{ref or ref_for(repo)}/{path}")


def dataset_tree(repo: str, ref: str | None = None,
                 required: bool = True) -> list:
    """Every blob path in one dataset repository.

    A pinned ref is served from the on-disk cache when present, because the tree
    at a commit cannot change and the API budget is small.  A ``HEAD`` listing is
    always fetched, because that one can change.
    """
    full = full_repo(repo)
    resolved = ref or ref_for(repo, required)
    cacheable = resolved not in (DEFAULT_BRANCH, "main", "master")
    cache_file = CACHE / f"{full.replace('/', '__')}__{resolved}.json"

    if cacheable and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    payload = json.loads(http(tree_url(repo, resolved), attempts=3))
    if "tree" not in payload:
        raise RuntimeError(f"no tree for {full}: {str(payload)[:120]}")
    paths = [item["path"] for item in payload["tree"] if item["type"] == "blob"]

    if cacheable:
        CACHE.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(paths, ensure_ascii=False),
                              encoding="utf-8")
    return paths


def dataset_file(repo: str, path: str, ref: str | None = None) -> str:
    """The contents of one file from a dataset repository, at its pinned commit."""
    return http(raw_url(repo, path, ref)).decode("utf-8", errors="ignore")


def variant_table(text: str) -> pd.DataFrame:
    """Per-variant numerator, denominator and their ratio, from one selection.

    Barcodes do not correspond across independently constructed libraries, so
    everything is aggregated to the substitution, which is also the level the
    source pipelines work at.
    """
    frame = pd.read_csv(StringIO(text))
    frame = frame[(frame["antibody_count"] > 0) & (frame["no-antibody_count"] > 0)]
    grouped = frame.groupby("aa_substitutions")[
        ["antibody_count", "no-antibody_count"]].sum()
    grouped = grouped[(grouped > 0).all(axis=1)]
    return grouped


def diagnostics(table: pd.DataFrame) -> dict:
    """The numerator-denominator R2 and what the division does to the variance."""
    from scipy import stats

    log_a = np.log(table["antibody_count"].to_numpy(float))
    log_p = np.log(table["no-antibody_count"].to_numpy(float))
    slope, intercept, r, p, stderr = stats.linregress(log_p, log_a)
    var_a = float(log_a.var())
    var_ratio = float((log_a - log_p).var())
    return {
        "n": int(len(table)),
        "r2": round(float(r ** 2), 3),
        "slope": round(float(slope), 3),
        "slope_stderr": round(float(stderr), 4),
        "spearman": round(float(stats.spearmanr(log_p, log_a).statistic), 3),
        "var_numerator": round(var_a, 3),
        "var_ratio": round(var_ratio, 3),
        "variance_removed_pct": round(100 * (1 - var_ratio / var_a), 1),
        "median_antibody_count": float(table["antibody_count"].median()),
    }


def emit(lines: list, text: str = "") -> None:
    """Print a line and keep it for the transcript file."""
    print(text, flush=True)
    lines.append(text)


def write_transcript(name: str, lines: list) -> None:
    (RESULTS / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(name: str, payload) -> None:
    (RESULTS / f"{name}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
