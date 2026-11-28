"""
nature.py - a barebones "natural events" strategy: trade stocks that are exposed to
the weather and the sea when conditions turn unusual.

The idea
--------
Some businesses live or die by nature. A cold snap lifts gas demand, a heat wave
strains the power grid, rough seas disrupt cruise itineraries, a dry spell in the
corn belt lifts fertiliser demand. If we can measure the unusual conditions from
public data, we can lean towards (or away from) the exposed stocks while the
unusual conditions last.

How it works, step by step
--------------------------
1. A `Feature` is one daily natural measurement averaged over a few places, e.g.
   "mean temperature across Chicago, New York and Minneapolis" or "daily maximum
   wave height at three points in the Caribbean". Data comes from Open-Meteo.
2. A `Signal` ties one feature to a basket of stocks: "if this reading is
   unusually HIGH (or LOW), go long these stocks and short those". Each signal
   carries a short story for why it should work.
3. "Unusual" is measured against the season. Averaging a feature over the last
   `window` days gives today's reading. We compare it with the same time of year
   in each of the previous `clim_years` years (+/- `clim_halfwidth` days), and
   turn the gap into a z-score: how many normal wiggles from a normal year.
   Without this step a "cold" signal would simply switch on every winter.
4. Enter when z crosses `entry_z`, exit when it falls back inside `exit_z`, and
   leave after `max_hold_days` regardless (weather effects fade, and the market
   may have priced it in). After a time-out the signal must calm down before it
   can fire again.
5. Market hedge: most of these baskets are long-only, so a rising market would
   flatter the results for the wrong reason. By default the net exposure is offset
   with an opposite position in `hedge_symbol` (SPY), leaving mainly the
   weather-driven part. The hedge is by dollars, not beta, so it is rough.

Honest caveats
--------------
- The stock links above are hypotheses, not facts. Most weather-to-stock stories do
  not survive a test, and the point of the harness is to find out which do.
- Backtests use historical reanalysis data. That is cleaner than what you could
  have known in real time, so `data_lag_days` (default 1) makes the strategy act on
  readings that are at least that many days old.
- With many signals and a few years of data, some will look good by luck. Confirm
  survivors on a period you did not use to pick them.

The strategy contract (what testing.py relies on)
-------------------------------------------------
Same as PairsStrategy:
    symbols : list[str]                    the tickers it trades
    warmup  : int                          rows of price history needed before trading
    reset() -> None                        clear internal state before a backtest
    target_weights(history) -> pd.Series   desired portfolio weights (symbol -> weight)
plus what this strategy needs beyond prices:
    features : list[Feature]               the natural data it wants loaded
    set_data(weather) -> None              hand it a DataFrame (calendar days x feature)
    weather_lookback_days : int            how far back before the test the data must go

`history` only ever contains prices up to and including "today". The weather table
is the strategy's own, so it enforces the no-peeking rule itself: it only reads
weather dated `data_lag_days` before today or earlier.

Requires: numpy, pandas.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# What to measure and what to trade                                            #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Feature:
    """One daily natural measurement, averaged over several (lat, lon) points."""

    name: str
    source: str  # "land" (weather archive) or "marine" (wave model)
    variable: str  # Open-Meteo daily variable name
    locations: tuple  # ((lat, lon), ...)


@dataclass(frozen=True)
class Signal:
    """If `feature` is unusual in `direction`, hold `longs` and short `shorts`."""

    name: str
    feature: str  # name of a Feature
    window: int  # days averaged to get "today's reading"
    direction: int  # +1: unusually high triggers, -1: unusually low triggers
    longs: tuple = ()
    shorts: tuple = ()
    story: str = ""


# Feel free to add your own: any Open-Meteo daily variable works, e.g.
# "precipitation_sum", "snowfall_sum", "wind_speed_10m_max", "temperature_2m_min",
# "shortwave_radiation_sum" (land) or "wave_height_max", "swell_wave_height_max" (marine).
DEFAULT_FEATURES = [
    Feature("north_temp", "land", "temperature_2m_mean",
            ((41.88, -87.63), (40.71, -74.01), (44.98, -93.27))),  # Chicago, New York, Minneapolis
    Feature("south_tmax", "land", "temperature_2m_max",
            ((32.78, -96.80), (29.76, -95.37), (33.75, -84.39))),  # Dallas, Houston, Atlanta
    Feature("cruise_seas", "marine", "wave_height_max",
            ((25.0, -86.0), (26.5, -79.0), (15.0, -75.0))),  # E. Gulf, Florida Straits, Caribbean
    Feature("plains_wind", "land", "wind_speed_10m_max",
            ((35.22, -101.83), (41.59, -93.60), (35.47, -97.52))),  # Amarillo, Des Moines, Oklahoma City
    Feature("corn_belt_rain", "land", "precipitation_sum",
            ((41.59, -93.60), (40.12, -88.24), (41.26, -95.93))),  # Des Moines, Champaign, Omaha
    Feature("rockies_snow", "land", "snowfall_sum",
            ((39.64, -106.37), (39.19, -106.82), (40.48, -106.83))),  # Vail, Aspen, Steamboat
    Feature("southwest_sun", "land", "shortwave_radiation_sum",
            ((33.45, -112.07), (36.17, -115.14), (35.37, -119.02))),  # Phoenix, Las Vegas, Bakersfield
]

DEFAULT_SIGNALS = [
    Signal("cold_snap", "north_temp", 7, -1, longs=("EQT", "RRC", "UNG"),
           story="Unusually cold week in the north: heating demand lifts natural gas."),
    Signal("heat_wave", "south_tmax", 5, +1, longs=("NRG", "VST"),
           story="Hot spell in the south: power demand spikes, merchant generators earn more."),
    Signal("rough_seas", "cruise_seas", 3, +1, shorts=("CCL", "RCL", "NCLH"),
           story="High waves where cruise ships sail: cancelled stops and reroutes."),
    Signal("windy_plains", "plains_wind", 7, +1, longs=("NEE",),
           story="Strong winds across the plains: wind farms generate more."),
    Signal("corn_belt_drought", "corn_belt_rain", 30, -1, longs=("CF", "MOS"), shorts=("DE",),
           story="Dry month in the corn belt: crop prices and fertiliser demand up, farm kit sales down."),
    Signal("snowy_rockies", "rockies_snow", 30, +1, longs=("MTN",),
           story="Heavy snowfall in Colorado: more ski days for Vail Resorts."),
    Signal("sunny_southwest", "southwest_sun", 14, +1, longs=("FSLR", "ENPH"),
           story="Very sunny fortnight in the south-west: solar output and sentiment up."),
]


# --------------------------------------------------------------------------- #
# The strategy                                                                 #
# --------------------------------------------------------------------------- #
class NatureStrategy:
    """Seasonally adjusted weather / sea-state z-scores driving stock baskets."""

    def __init__(
        self,
        signals: Optional[Sequence[Signal]] = None,
        features: Optional[Sequence[Feature]] = None,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        max_hold_days: int = 20,
        clim_years: int = 10,
        min_clim_years: int = 3,
        clim_halfwidth: int = 15,
        data_lag_days: int = 1,
        signal_gross: float = 0.25,
        gross_exposure: float = 1.0,
        hedge_symbol: Optional[str] = "SPY",
    ):
        if not (0 <= exit_z < entry_z):
            raise ValueError("Need 0 <= exit_z < entry_z")
        if max_hold_days < 1:
            raise ValueError("max_hold_days must be at least 1")
        if not (1 <= min_clim_years <= clim_years):
            raise ValueError("Need 1 <= min_clim_years <= clim_years")
        if clim_halfwidth < 5:
            raise ValueError("clim_halfwidth below 5 days gives too few comparison readings")
        if data_lag_days < 0:
            raise ValueError("data_lag_days cannot be negative")
        if signal_gross <= 0 or gross_exposure <= 0:
            raise ValueError("signal_gross and gross_exposure must be positive")

        self.signals = list(DEFAULT_SIGNALS if signals is None else signals)
        if not self.signals:
            raise ValueError("Need at least one signal")
        if len({s.name for s in self.signals}) != len(self.signals):
            raise ValueError("Signal names must be unique")

        # Only keep (and ask for data on) the features some signal actually uses.
        known = {f.name: f for f in (DEFAULT_FEATURES if features is None else features)}
        used = {s.feature for s in self.signals}
        missing = used - known.keys()
        if missing:
            raise ValueError(f"Signals refer to unknown features: {', '.join(sorted(missing))}")
        self.features = [f for f in known.values() if f.name in used]

        for s in self.signals:
            if s.direction not in (-1, 1):
                raise ValueError(f"{s.name}: direction must be +1 or -1")
            if s.window < 1:
                raise ValueError(f"{s.name}: window must be at least 1 day")
            if not (s.longs or s.shorts):
                raise ValueError(f"{s.name}: needs at least one long or short stock")
            if set(s.longs) & set(s.shorts):
                raise ValueError(f"{s.name}: a stock cannot be both long and short")

        self.entry_z = entry_z
        self.exit_z = exit_z
        self.max_hold_days = max_hold_days
        self.clim_years = clim_years
        self.min_clim_years = min_clim_years
        self.clim_halfwidth = clim_halfwidth
        self.data_lag_days = data_lag_days
        self.signal_gross = signal_gross  # gross exposure of one active signal, before the hedge
        self.gross_exposure = gross_exposure  # cap on total |long| + |short| as a share of capital
        self.stale_days = 7  # ignore weather data that stops this many days short of "today"

        self.hedge_symbol = hedge_symbol.upper() if hedge_symbol else None
        traded: list = []
        for s in self.signals:
            for sym in (*s.longs, *s.shorts):
                if sym not in traded:
                    traded.append(sym)
        if self.hedge_symbol in traded:
            raise ValueError("The hedge symbol cannot also be traded by a signal")
        self.traded_symbols = traded
        self.symbols = traded + ([self.hedge_symbol] if self.hedge_symbol else [])

        # Prices alone need no warm-up; the weather history is loaded separately.
        self.warmup = 1
        self.weather_lookback_days = (
            int(clim_years * 365.25) + clim_halfwidth + max(s.window for s in self.signals) + 10
        )

        self._start: Optional[pd.Timestamp] = None
        self._rolled: dict = {}
        self.reset()

    # ----- data ----------------------------------------------------------- #
    def set_data(self, weather: pd.DataFrame) -> None:
        """
        Give the strategy its natural data: a DataFrame indexed by calendar date with
        one column per feature name (extra columns are ignored).
        """
        missing = [f.name for f in self.features if f.name not in weather.columns]
        if missing:
            raise ValueError(f"Weather data is missing: {', '.join(missing)}")
        daily = weather[[f.name for f in self.features]].copy()
        if daily.empty:
            raise ValueError("Weather data is empty")
        daily.index = pd.DatetimeIndex(daily.index).normalize()
        daily = daily[~daily.index.duplicated()].sort_index().asfreq("D")  # one row per day

        # A trailing mean at day t uses days t-window+1..t only, so nothing here peeks.
        self._start = daily.index[0]
        self._rolled = {
            s.name: daily[s.feature]
            .rolling(s.window, min_periods=max(1, int(np.ceil(0.7 * s.window))))
            .mean()
            .to_numpy(dtype=float)
            for s in self.signals
        }

    def signal_zscore(self, signal: Signal, today: pd.Timestamp) -> float:
        """
        Seasonally adjusted z-score of a signal as known on `today` (positive means
        "unusual in the triggering direction"). NaN when the data cannot support it.
        """
        values = self._rolled.get(signal.name)
        if values is None or self._start is None:
            return np.nan

        cutoff = pd.Timestamp(today).normalize() - pd.Timedelta(days=self.data_lag_days)
        pos = (cutoff - self._start).days  # rows are consecutive days, so date -> position
        last = len(values) - 1
        if pos < 0:
            return np.nan
        if pos > last:
            if pos - last > self.stale_days:
                return np.nan
            pos = last
        current = values[pos]
        if np.isnan(current):
            return np.nan

        # Same time of year in earlier years. Every block ends at least ~350 days
        # before `pos`, so none of it overlaps today's reading or the future.
        blocks = []
        for k in range(1, self.clim_years + 1):
            centre = pos - int(round(365.25 * k))
            lo, hi = max(centre - self.clim_halfwidth, 0), centre + self.clim_halfwidth + 1
            if hi <= 0:
                break
            block = values[lo:hi]
            block = block[~np.isnan(block)]
            if len(block) >= self.clim_halfwidth:
                blocks.append(block)
        if len(blocks) < self.min_clim_years:
            return np.nan

        normal = np.concatenate(blocks)
        spread = normal.std(ddof=1)
        if not spread > 0:
            return np.nan
        return float(signal.direction * (current - normal.mean()) / spread)

    # ----- strategy contract ---------------------------------------------- #
    def reset(self) -> None:
        """Forget all open signals so a fresh backtest starts flat."""
        self._state = {s.name: {"on": False, "days": 0, "armed": True} for s in self.signals}
        self.stats = {s.name: {"seen": 0, "valid": 0, "on": 0} for s in self.signals}

    def target_weights(self, history: pd.DataFrame) -> pd.Series:
        """Return desired weights for self.symbols given prices up to today."""
        if self._start is None:
            raise RuntimeError("Call set_data(weather) before target_weights().")

        today = pd.Timestamp(history.index[-1])
        if today.tzinfo is not None:
            today = today.tz_localize(None)

        # Never ask for a stock that has no price today.
        latest = history[self.symbols].iloc[-1]
        tradable = {sym: bool(pd.notna(latest[sym])) for sym in self.symbols}

        raw = pd.Series(0.0, index=self.symbols)
        for sig in self.signals:
            self._step(sig, self.signal_zscore(sig, today))
            if not self._state[sig.name]["on"]:
                continue
            longs = [x for x in sig.longs if tradable[x]]
            shorts = [x for x in sig.shorts if tradable[x]]
            if not (longs or shorts):
                continue

            # One signal's budget: split half/half when it has both sides, else all one side.
            long_budget = self.signal_gross / 2 if shorts else self.signal_gross
            short_budget = self.signal_gross / 2 if longs else self.signal_gross
            for sym in longs:
                raw[sym] += long_budget / len(longs)
            for sym in shorts:
                raw[sym] -= short_budget / len(shorts)

        # Offset whatever net market exposure is left with the hedge.
        net = raw.sum()
        if self.hedge_symbol and abs(net) > 1e-12 and tradable[self.hedge_symbol]:
            raw[self.hedge_symbol] -= net

        # Many signals at once: shrink everything so gross exposure stays within the cap.
        gross = raw.abs().sum()
        if gross > self.gross_exposure:
            raw *= self.gross_exposure / gross
        return raw

    def _step(self, sig: Signal, z: float) -> None:
        """Entry / exit / time-out state machine for one signal, driven by its z-score."""
        state, stats = self._state[sig.name], self.stats[sig.name]
        stats["seen"] += 1

        if np.isnan(z):  # no usable data today: stand aside
            state["on"], state["days"] = False, 0
            return
        stats["valid"] += 1

        if state["on"]:
            state["days"] += 1
            if z <= self.exit_z:
                state["on"] = False  # conditions back to (near) normal
            elif state["days"] >= self.max_hold_days:
                state["on"] = False  # time-out: the effect has had its chance
                state["armed"] = False

        if not state["on"]:
            if z < self.entry_z:
                state["armed"] = True  # calmed down, so a new event can fire
            elif state["armed"]:
                state["on"], state["days"] = True, 0

        if state["on"]:
            stats["on"] += 1