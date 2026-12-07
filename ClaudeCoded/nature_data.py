"""
nature_data.py - fetches the natural-event data that nature.py trades on.

Source: Open-Meteo (https://open-meteo.com), which needs no API key.
    land   -> historical weather archive (temperature, wind, rain, snow, sunshine, ...)
    marine -> historical wave model (wave height, swell, ...)

Each Feature averages one daily variable over several locations.

Being kind to the free service
------------------------------
Open-Meteo does not just count requests: a request is weighted by how much history it
asks for (roughly one unit per 14 days, so ~15 years of daily data is ~400 units) and
the free tier allows about 600 units a minute, 5,000 an hour and 10,000 a day. So:
  - Pacing: requests are spaced to stay under a per-minute budget (MINUTE_BUDGET),
    with a printed pause when needed. A first run is slow but steady.
  - Incremental cache: every location is saved in `.nature_cache/` together with the
    date range it covers. Later runs download only what is missing (the newest days,
    or an earlier start), usually a few units rather than hundreds.
  - Rate limit hit anyway: a per-minute limit waits and retries. An hourly or daily
    limit stops downloading, keeps everything fetched so far, and uses the cache for
    the rest.
  - Partial results: a failed location or feature does not sink the run. You get
    whatever loaded, plus a note on what did not, and testing.py carries on with the
    signals that have data.

Usage:
    weather, problems = load_weather(strategy.features, start_date, end_date)

Also provides make_synthetic_weather() for testing without a connection.
Only the Python standard library, pandas and numpy are used.
"""

import json
import math
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

URLS = {
    "land": "https://archive-api.open-meteo.com/v1/archive",
    "marine": "https://marine-api.open-meteo.com/v1/marine",
}
MINUTE_BUDGET = 500  # estimated units per minute we allow ourselves (the free limit is ~600)
CHUNK_DAYS = 3000  # long histories are fetched in pieces so no single request is huge


class RateLimited(ValueError):
    """Open-Meteo said no. `scope` is 'minute', 'hour' or 'day'."""

    def __init__(self, message: str, scope: str):
        super().__init__(message)
        self.scope = scope


def _cost(a: date, b: date) -> int:
    """Rough Open-Meteo weight of one single-location, single-variable request."""
    return max(1, math.ceil(((b - a).days + 1) / 14))


class _Pacer:
    """Keeps the estimated units spent in any one minute under MINUTE_BUDGET."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.window_start: Optional[float] = None
        self.spent = 0

    def wait_for(self, cost: int) -> None:
        now = time.monotonic()
        if self.window_start is None or now - self.window_start >= 60:
            self.window_start, self.spent = now, 0
        if self.spent > 0 and self.spent + cost > MINUTE_BUDGET:
            pause = max(1.0, 61 - (now - self.window_start))
            print(f"  Pausing {pause:.0f}s to stay under Open-Meteo's per-minute limit...")
            time.sleep(pause)
            self.window_start, self.spent = time.monotonic(), 0
        self.spent += cost


_pacer = _Pacer()


def _get_json(url: str, params: dict, retries: int = 4) -> dict:
    """GET a JSON document. Raises RateLimited on 429s and ValueError on other failures."""
    full = f"{url}?{urlencode(params)}"
    for attempt in range(retries):
        try:
            with urlopen(Request(full, headers={"User-Agent": "nature-quant/0.2"}), timeout=60) as resp:
                return json.load(resp)
        except HTTPError as err:  # must come before URLError, which it subclasses
            try:
                reason = str(json.load(err).get("reason", ""))
            except Exception:
                reason = ""
            if err.code != 429:
                raise ValueError(f"Open-Meteo returned HTTP {err.code}. {reason}".strip())

            low = reason.lower()
            if "daily" in low:
                raise RateLimited("Open-Meteo daily limit reached", "day")
            if "hourly" in low:
                raise RateLimited("Open-Meteo hourly limit reached", "hour")
            if attempt < retries - 1:  # per-minute limit: wait it out
                print("  Open-Meteo per-minute limit hit; waiting 65s then retrying...")
                time.sleep(65)
                _pacer.reset()
                continue
            raise RateLimited("Open-Meteo per-minute limit kept being hit", "hour")
        except URLError as err:
            raise ValueError(f"Could not reach Open-Meteo ({err.reason}). Check your connection.")
        except TimeoutError:
            raise ValueError("Open-Meteo timed out. Try again in a moment.")
    raise RateLimited("Open-Meteo kept refusing requests", "hour")


def _fetch_range(source: str, variable: str, lat: float, lon: float, a: date, b: date) -> pd.Series:
    """Download one variable at one point for [a, b], in paced chunks. May return empty."""
    parts = []
    cur = a
    while cur <= b:
        stop = min(cur + timedelta(days=CHUNK_DAYS - 1), b)
        _pacer.wait_for(_cost(cur, stop))
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": cur.isoformat(),
            "end_date": stop.isoformat(),
            "daily": variable,
            "timezone": "UTC",
        }
        daily = _get_json(URLS[source], params).get("daily") or {}
        if variable in daily and "time" in daily:
            parts.append(pd.Series(daily[variable], index=pd.to_datetime(daily["time"]), dtype=float).dropna())
        cur = stop + timedelta(days=1)
        time.sleep(0.2)
    return pd.concat(parts) if parts else pd.Series(dtype=float, index=pd.DatetimeIndex([]))


# --------------------------------------------------------------------------- #
# Cache                                                                        #
# --------------------------------------------------------------------------- #
def _cache_paths(cache: Path, source: str, variable: str, lat: float, lon: float) -> tuple[Path, Path]:
    stem = f"{source}_{variable}_{lat:.2f}_{lon:.2f}"
    return cache / f"{stem}.csv", cache / f"{stem}.json"


def _read_cache(csv: Path, meta: Path):
    """Returns (series, (covered_from, covered_to)) or (None, None) if there is no usable cache."""
    try:
        series = pd.read_csv(csv, index_col=0, parse_dates=True)["value"]
        info = json.loads(meta.read_text())
        return series, (date.fromisoformat(info["from"]), date.fromisoformat(info["to"]))
    except Exception:
        return None, None


def _write_cache(csv: Path, meta: Path, series: pd.Series, cov: tuple) -> None:
    csv.parent.mkdir(exist_ok=True)
    series.rename("value").to_frame().to_csv(csv)
    meta.write_text(json.dumps({"from": cov[0].isoformat(), "to": cov[1].isoformat()}))


def _plan(cov, first: date, end: date) -> list:
    """The date ranges still to download, given what the cache already covers."""
    if cov is None:
        return [(first, end)]
    c_from, c_to = cov
    segments = []
    if first < c_from:
        segments.append((first, c_from - timedelta(days=1)))  # earlier start than before
    if (end - c_to).days >= 3:
        # Top up the newest days, re-fetching the last week because the most recent
        # values are first published as estimates and can be revised.
        segments.append((c_to - timedelta(days=7), end))
    return segments


def _load_point(source, variable, lat, lon, first, end, cache, allow_download):
    """
    One variable at one point. Returns (series or None, error or None). The series
    can be usable even when there is an error (for example a stale cache whose
    refresh failed); the caller decides what to report.
    """
    csv, meta = _cache_paths(cache, source, variable, lat, lon)
    series, cov = _read_cache(csv, meta)
    error: Optional[ValueError] = None

    for a, b in _plan(cov, first, end):
        if not allow_download:
            error = RateLimited("download skipped after an earlier rate limit", "hour")
            break
        try:
            new = _fetch_range(source, variable, lat, lon, a, b)
        except ValueError as err:  # includes RateLimited
            error = err
            break
        series = new if series is None else pd.concat([series, new])
        series = series[~series.index.duplicated(keep="last")].sort_index()  # newer values win
        cov = (a, b) if cov is None else (min(cov[0], a), max(cov[1], b))
        if len(series):
            _write_cache(csv, meta, series, cov)  # saved straight away, so progress survives a crash

    if series is None or series.empty:
        return None, error or ValueError(f"the {source} service has no '{variable}' data at ({lat}, {lon})")
    return series, error


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #
def load_weather(features: Sequence, start: date, end: date, cache_dir: str = ".nature_cache"):
    """
    Download (or read from cache) every feature. Returns (weather, problems):
      weather  - DataFrame, calendar days down the side, one column per feature that
                 loaded, each the average over the locations that loaded.
      problems - {feature name: note} for anything that was missing, partial or stale.
    Never raises for a missing feature; weather simply lacks that column.
    """
    cache = Path(cache_dir)
    first = date(start.year, start.month, 1)  # month-aligned so the cache stays valid day to day
    end = min(end, date.today())

    # Tell the user up front what a cold start costs.
    units = 0
    for feature in features:
        for lat, lon in feature.locations:
            csv, meta = _cache_paths(cache, feature.source, feature.variable, lat, lon)
            _, cov = _read_cache(csv, meta)
            units += sum(_cost(a, b) for a, b in _plan(cov, first, end))
    if units > MINUTE_BUDGET:
        print(f"  Needs about {units:,} request units (~{units / MINUTE_BUDGET:.0f} min at the paced rate). "
              "One-off: results are cached.")

    columns, problems, allow = {}, {}, True
    for feature in features:
        points, notes = [], []
        for lat, lon in feature.locations:
            series, err = _load_point(feature.source, feature.variable, lat, lon, first, end, cache, allow)
            if series is not None:
                points.append(series)
            if err is not None:
                notes.append(str(err))
                if isinstance(err, RateLimited) and err.scope in ("hour", "day"):
                    allow = False  # stop asking; keep using the cache for everything else

        total = len(feature.locations)
        if points:
            columns[feature.name] = pd.concat(points, axis=1).mean(axis=1)
            if notes:
                problems[feature.name] = f"{len(points)}/{total} locations loaded cleanly ({notes[0]})"
            status = "ok" if not notes else f"partial ({len(points)}/{total}, see notes)"
        else:
            problems[feature.name] = notes[0] if notes else "no data"
            status = "FAILED"
        print(f"  {feature.name} ({feature.variable}): {status}")

    return pd.DataFrame(columns).sort_index(), problems


def make_synthetic_weather(features: Sequence, start, end, seed: int = 42) -> pd.DataFrame:
    """
    Fake daily data for offline testing: each feature is a seasonal cycle plus
    day-to-day persistence (a hot day tends to be followed by another hot day).
    """
    index = pd.date_range(start, end, freq="D")
    n = len(index)
    t = np.arange(n)
    out = {}
    for i, feature in enumerate(features):
        rng = np.random.default_rng(seed * 1000 + i)
        seasonal = 10 + 8 * np.sin(2 * np.pi * t / 365.25 + rng.uniform(0, 2 * np.pi))
        shocks = rng.normal(0, 3, n)
        noise = np.zeros(n)
        for day in range(1, n):
            noise[day] = 0.8 * noise[day - 1] + shocks[day]
        out[feature.name] = seasonal + noise
    return pd.DataFrame(out, index=index)