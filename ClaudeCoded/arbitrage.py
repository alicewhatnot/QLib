"""
arbitrage.py - a barebones pairs trading (statistical arbitrage) strategy.

The idea
--------
Two stocks in the same business (e.g. KO and PEP) tend to move together. If the
gap ("spread") between them stretches unusually far from its recent norm, we bet
it snaps back: short the one that got expensive, buy the one that got cheap.

How it works, step by step
--------------------------
1. Over a rolling window, regress log(price A) on log(price B). The slope is the
   "hedge ratio" (beta): how many dollars of B offset one dollar of A.
2. The regression residual is the spread. Divide the latest residual by its
   standard deviation to get a z-score (how many "normal wiggles" from fair).
3. Enter when |z| crosses `entry_z`, exit when it falls back inside `exit_z`,
   and bail out if it blows past `stop_z` (the relationship may have broken).
4. Cointegration filter: before opening a trade, run an Engle-Granger test on the
   last `coint_window` days. Two stocks can be correlated without their gap ever
   reverting, and that is the case where this strategy loses money. The filter
   only allows entries while the test says the spread has been mean-reverting
   (p-value at or below `max_coint_pvalue`; 0.05 is the textbook
   cut-off but is strict, so 0.10 is the default - set 1.0 to switch the filter off). Trades already open are still
   managed by the normal exit and stop rules.

The strategy contract (what testing.py relies on)
-------------------------------------------------
Any strategy only needs to provide:
    symbols : list[str]                    the tickers it trades
    warmup  : int                          rows of history needed before trading
    reset() -> None                        clear internal state before a backtest
    target_weights(history) -> pd.Series   desired portfolio weights (symbol -> weight)

`history` is a DataFrame of prices up to and including "today" and nothing later.
The strategy returns what it WANTS to hold (weights as a fraction of capital,
negative = short), never orders. Sizing, costs and execution live elsewhere,
which is what lets you drop new strategies into the same test harness.

Requires: numpy, pandas, statsmodels.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint


def cointegration_pvalue(prices: pd.DataFrame) -> float:
    """
    Engle-Granger cointegration test on the log prices of a two-column DataFrame.
    Returns a p-value: small (e.g. below 0.05) is evidence the pair's spread
    mean-reverts; large means it may simply wander. Returns 1.0 if the test fails.
    """
    logs = np.log(prices.to_numpy(dtype=float))
    try:
        _, p_value, _ = coint(logs[:, 0], logs[:, 1])
    except Exception:  # degenerate data (flat prices, too few rows, ...)
        return 1.0
    return float(p_value)


class PairsStrategy:
    """Rolling-regression z-score pairs trading on two symbols."""

    def __init__(
        self,
        symbol_a: str = "KO",
        symbol_b: str = "PEP",
        lookback: int = 60,
        entry_z: float = 2.0,
        exit_z: float = 0.5,
        stop_z: float = 4.0,
        gross_exposure: float = 1.0,
        max_coint_pvalue: float = 0.10,
        coint_window: int = 250,
    ):
        # The thresholds must be ordered sensibly or the state machine misbehaves.
        if not (0 <= exit_z < entry_z < stop_z):
            raise ValueError("Need 0 <= exit_z < entry_z < stop_z")
        if lookback < 20:
            raise ValueError("lookback below 20 rows gives unreliable statistics")

        self.symbols = [symbol_a, symbol_b]
        self.lookback = lookback
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z
        self.gross_exposure = gross_exposure  # total |long| + |short| as a share of capital

        # A max p-value of 1.0 or more switches the cointegration filter off.
        self.use_coint_filter = max_coint_pvalue < 1.0
        self.max_coint_pvalue = max_coint_pvalue
        self.coint_window = coint_window
        if self.use_coint_filter and coint_window < 100:
            raise ValueError("coint_window below 100 rows makes the test unreliable")

        # Rows of history needed before the strategy can do anything useful.
        self.warmup = max(lookback, coint_window) if self.use_coint_filter else lookback

        # +1 = long the spread (long A, short B), -1 = short the spread, 0 = flat.
        self.position = 0

    def reset(self) -> None:
        """Forget any open position so a fresh backtest starts flat."""
        self.position = 0

    def target_weights(self, history: pd.DataFrame) -> pd.Series:
        """Return desired weights for [symbol_a, symbol_b] given prices up to today."""
        a, b = self.symbols
        flat = pd.Series(0.0, index=self.symbols)

        # Only ever look at the most recent `lookback` rows (no future data exists here).
        window = history[self.symbols].tail(self.lookback)
        if len(window) < self.lookback or window.isna().to_numpy().any():
            self.position = 0
            return flat

        # Regress log(A) = alpha + beta * log(B). Logs make the hedge ratio
        # scale-free: beta is "% move in A per 1% move in B".
        # Columns come out in self.symbols order, i.e. [A, B].
        logs = np.log(window.to_numpy(dtype=float))
        log_a, log_b = logs[:, 0], logs[:, 1]
        beta, alpha = np.polyfit(log_b, log_a, 1)

        # A non-positive beta means the pair is not moving together; stand aside.
        if beta <= 0:
            self.position = 0
            return flat

        # Spread = how far A sits from where B says it should be; z-score it.
        residual = log_a - (alpha + beta * log_b)
        spread_std = residual.std(ddof=1)
        if spread_std == 0:
            self.position = 0
            return flat
        z = residual[-1] / spread_std

        self._update_position(z, history)
        if self.position == 0:
            return flat

        # Weights: long/short one unit of A against `beta` units of B, then scale so
        # that total gross exposure equals gross_exposure. A positive position
        # (long spread) buys A and sells B; a negative one does the reverse.
        scale = self.gross_exposure / (1.0 + beta)
        return pd.Series(
            {a: self.position * scale, b: -self.position * beta * scale}
        )

    def _pair_is_cointegrated(self, history: pd.DataFrame) -> bool:
        """True if the cointegration filter is off or the recent test passes."""
        if not self.use_coint_filter:
            return True
        window = history[self.symbols].tail(self.coint_window)
        if len(window) < self.coint_window or window.isna().to_numpy().any():
            return False  # not enough clean data to vouch for the pair
        return cointegration_pvalue(pd.DataFrame(window)) <= self.max_coint_pvalue

    def _update_position(self, z: float, history: pd.DataFrame) -> None:
        """Entry / exit / stop-loss state machine driven by the z-score."""
        if self.position == 0:
            # Only enter inside the band [entry_z, stop_z). Beyond stop_z we stay out,
            # otherwise a stop-out would immediately re-enter the same trade.
            if -self.stop_z < z <= -self.entry_z:
                wanted = +1  # A is cheap versus B: buy the spread
            elif self.entry_z <= z < self.stop_z:
                wanted = -1  # A is rich versus B: sell the spread
            else:
                return

            # The cointegration test is comparatively slow, so only run it on the
            # days a trade is actually on the table.
            if self._pair_is_cointegrated(history):
                self.position = wanted
            return

        # `signed_z` is -entry_z-ish at entry and rises towards 0 as the spread
        # reverts in our favour (long spread profits when z rises, short when it falls).
        signed_z = self.position * z
        if signed_z <= -self.stop_z:
            self.position = 0  # stop-loss: moved too far against us
        elif signed_z >= -self.exit_z:
            # Reverted to (or past) fair value. Using >= rather than abs() also
            # catches a day where z jumps straight across the exit band.
            self.position = 0