"""
testing.py - simulated "paper trading" of a strategy over recent history.

What this does
--------------
Replays the last N years of daily prices one day at a time, asks the strategy what
it wants to hold at each close, and simulates holding that portfolio through the
next day (including trading costs and short financing). The result is compared
with simply leaving the money alone.

Why not use Trading 212's practice account for this?
----------------------------------------------------
A practice account only moves forward in real time, so it cannot replay five years.
This script gives you the historical answer now; a Trading 212 practice account is
the right tool later for forward-testing a strategy that survives this.

Run it with `python testing.py`; every question has a default, so pressing Enter
through all of them works. Requires: pandas, numpy, yfinance (and matplotlib if
you want the chart).
"""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable, TypeVar, cast

import numpy as np
import pandas as pd

from arbitrage import PairsStrategy

TRADING_DAYS = 252  # trading days per year, used for annualising
T = TypeVar("T")  # return type of ask(), matches whatever `cast` produces


# --------------------------------------------------------------------------- #
# User input helpers (defaults are used when the user just presses Enter)      #
# --------------------------------------------------------------------------- #
def ask(prompt: str, default: T, cast: Callable[[str], T]) -> T:
    """
    Prompt the user; return `default` on empty or unparseable input.
    `cast` converts the typed text (str, int, float...) and fixes the return type.
    """
    raw = input(f"{prompt} [{default}]: ").strip()
    if not raw:
        return default
    try:
        return cast(raw)
    except ValueError:
        print(f"  Could not read '{raw}', using default {default}.")
        return default


# --------------------------------------------------------------------------- #
# Data                                                                         #
# --------------------------------------------------------------------------- #
def load_prices_yahoo(symbols: list[str], start: date, end: date) -> pd.DataFrame:
    """Download dividend/split-adjusted daily closes from Yahoo Finance."""
    import yfinance as yf  # imported here so synthetic mode works without it

    raw = yf.download(symbols, start=start, end=end, auto_adjust=True, progress=False)

    # yfinance is typed as possibly returning None, and returns an empty frame on
    # network failures or unknown tickers, so check before indexing into it.
    if raw is None or raw.empty:
        raise SystemExit(f"No price data returned for {symbols}. Check the tickers and your connection.")

    # Wrap in DataFrame so the type is stable (pandas types this as DataFrame | Series).
    closes = pd.DataFrame(raw["Close"])
    missing = [s for s in symbols if s not in closes.columns]
    if missing:
        raise SystemExit(f"No data found for: {', '.join(missing)}")
    return pd.DataFrame(closes[symbols]).dropna()


def make_synthetic_prices(symbols: list[str], n_days: int, seed: int = 42) -> pd.DataFrame:
    """
    Build a fake but realistic cointegrated pair for sanity-checking the strategy.
    B is a random walk; A follows B (elasticity 0.9) plus a mean-reverting spread.
    A sound pairs strategy should make money here; if it doesn't, suspect a bug.
    """
    rng = np.random.default_rng(seed)
    log_b = np.log(100) + np.cumsum(rng.normal(0.0003, 0.012, n_days))

    spread = np.zeros(n_days)  # Ornstein-Uhlenbeck style mean-reverting gap
    for t in range(1, n_days):
        spread[t] = 0.95 * spread[t - 1] + rng.normal(0, 0.01)

    log_a = np.log(80) + 0.9 * (log_b - log_b[0]) + spread
    index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    return pd.DataFrame(
        {symbols[0]: np.exp(log_a), symbols[1]: np.exp(log_b)}, index=index
    )


# --------------------------------------------------------------------------- #
# Backtest engine                                                              #
# --------------------------------------------------------------------------- #
def generate_weights(strategy, prices: pd.DataFrame, eval_start: pd.Timestamp) -> pd.DataFrame:
    """
    Ask the strategy for target weights at each close from eval_start onwards.
    The strategy is only ever shown prices up to and including that day.
    """
    strategy.reset()
    rows = {}
    for day in prices.index[prices.index >= eval_start]:
        rows[day] = strategy.target_weights(prices.loc[:day])
    return pd.DataFrame(rows).T.reindex(columns=strategy.symbols).fillna(0.0)


def simulate(
    weights: pd.DataFrame,
    prices: pd.DataFrame,
    capital: float,
    cost_bps: float,
    short_financing_pct: float,
) -> pd.Series:
    """
    Turn target weights into an equity curve.

    - Weights chosen at the close of day t earn the return of day t+1 (one-day lag,
      because you cannot trade on a price you only learn at the close).
    - Costs: `cost_bps` basis points on every unit of weight traded.
    - Financing: annual % charged on short notional, accrued daily.
    - Simplification: the portfolio is rebalanced to target weights daily.
    """
    returns = prices[weights.columns].pct_change().loc[weights.index].fillna(0.0)
    held = weights.shift(1).fillna(0.0)  # what we actually held during each day

    gross = (held * returns).sum(axis=1)
    trading_cost = held.diff().abs().sum(axis=1).fillna(0.0) * cost_bps / 1e4
    short_cost = held.clip(upper=0).abs().sum(axis=1) * (short_financing_pct / 100) / TRADING_DAYS

    net = gross - trading_cost - short_cost
    return capital * (1 + net).cumprod()


def check_no_lookahead(strategy, prices: pd.DataFrame, eval_start: pd.Timestamp) -> bool:
    """
    Guard against peeking at the future: weights computed on data truncated at an
    earlier date must exactly match the weights from the full run on those dates.
    """
    full = generate_weights(strategy, prices, eval_start)
    cutoff = prices.index[int(len(prices) * 0.7)]
    truncated = generate_weights(strategy, prices.loc[:cutoff], eval_start)
    return bool(np.allclose(full.loc[truncated.index].to_numpy(), truncated.to_numpy()))


# --------------------------------------------------------------------------- #
# Reporting                                                                    #
# --------------------------------------------------------------------------- #
@dataclass
class Stats:
    final_value: float
    total_return: float
    cagr: float
    volatility: float
    sharpe: float
    max_drawdown: float


def compute_stats(equity: pd.Series) -> Stats:
    """Headline performance numbers from an equity curve (risk-free rate taken as 0)."""
    daily = equity.pct_change().dropna()
    years = max(len(daily) / TRADING_DAYS, 1e-9)
    vol = daily.std() * np.sqrt(TRADING_DAYS)
    sharpe = daily.mean() / daily.std() * np.sqrt(TRADING_DAYS) if daily.std() > 0 else np.nan
    return Stats(
        final_value=equity.iloc[-1],
        total_return=equity.iloc[-1] / equity.iloc[0] - 1,
        cagr=(equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1,
        volatility=vol,
        sharpe=sharpe,
        max_drawdown=(equity / equity.cummax() - 1).min(),
    )


def print_report(curves: dict[str, pd.Series], weights: pd.DataFrame) -> None:
    """Print a side-by-side comparison table plus strategy activity."""
    print(f"\n{'':<24}{'Final':>12}{'Total':>10}{'CAGR':>9}{'Vol':>8}{'Sharpe':>8}{'MaxDD':>9}")
    for name, equity in curves.items():
        s = compute_stats(equity)
        sharpe = "n/a" if np.isnan(s.sharpe) else f"{s.sharpe:.2f}"
        print(
            f"{name:<24}{s.final_value:>12,.0f}{s.total_return:>10.1%}{s.cagr:>9.1%}"
            f"{s.volatility:>8.1%}{sharpe:>8}{s.max_drawdown:>9.1%}"
        )

    in_market = weights.abs().sum(axis=1) > 0
    entries = int((in_market & ~in_market.shift(fill_value=False)).sum())
    print(f"\nTrades opened: {entries} | Time in market: {in_market.mean():.0%}")


def trade_summary(equity: pd.Series, weights: pd.DataFrame) -> str:
    """
    Win rate and average win/loss per trade, where a trade is one continuous stretch
    in the market. Many small wins plus a few big losses is the classic pairs
    trading failure pattern when a spread stops mean-reverting.
    """
    daily = equity.pct_change().fillna(0.0)
    # Weights set at one close are held during the NEXT day, hence the shift.
    holding = (weights.abs().sum(axis=1) > 0).shift(1, fill_value=False)
    trade_id = (holding != holding.shift(fill_value=False)).cumsum()
    results = [
        (1 + daily[holding & (trade_id == t)]).prod() - 1
        for t in trade_id[holding].unique()
    ]
    if not results:
        return "No completed trades."
    pnl = pd.Series(results)
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = losses.mean() if len(losses) else 0.0
    return (
        f"Win rate: {len(wins) / len(pnl):.0%} | "
        f"avg win: {avg_win:+.2%} | avg loss: {avg_loss:+.2%}"
    )


def plot_curves(curves: dict[str, pd.Series]) -> None:
    """Optional equity chart (needs matplotlib)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nChart skipped: matplotlib is not installed (pip install matplotlib).")
        return

    for name, equity in curves.items():
        plt.plot(equity.index.to_numpy(), equity.to_numpy(), label=name)
    plt.title("Portfolio value")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.show()


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #
def main() -> None:
    print("Pairs trading paper test - press Enter to accept the [default].\n")

    symbols = [s.strip().upper() for s in ask("Two tickers (comma separated)", "KO,PEP", str).split(",")]
    if len(symbols) != 2:
        raise SystemExit("Please give exactly two tickers.")
    source = ask("Data source (yahoo / synthetic)", "yahoo", str).lower()
    years = ask("Years to test", 5, int)
    capital = ask("Starting capital", 10_000.0, float)
    lookback = ask("Lookback window (days)", 60, int)
    entry_z = ask("Entry z-score", 2.0, float)
    exit_z = ask("Exit z-score", 0.5, float)
    stop_z = ask("Stop-loss z-score", 4.0, float)
    cost_bps = ask("Trading cost (bps per unit traded)", 5.0, float)
    financing = ask("Short financing (% per year)", 3.0, float)
    show_chart = ask("Show chart? (y/n)", "n", str).lower().startswith("y")

    strategy = PairsStrategy(symbols[0], symbols[1], lookback, entry_z, exit_z, stop_z)

    # Fetch extra history before the test window so the strategy can trade on day one.
    test_start = date.today() - timedelta(days=int(365.25 * years))
    eval_start = cast(pd.Timestamp, pd.Timestamp(test_start))  # cast: pandas stubs allow NaT
    if source == "synthetic":
        prices = make_synthetic_prices(symbols, int(years * TRADING_DAYS) + lookback)
        eval_start = cast(pd.Timestamp, prices.index[lookback])
    else:
        warmup_start = test_start - timedelta(days=lookback * 2)
        prices = load_prices_yahoo(symbols, warmup_start, date.today())
    print(f"\nLoaded {len(prices)} daily prices, testing from {eval_start.date()}.")

    weights = generate_weights(strategy, prices, eval_start)
    strategy_equity = simulate(weights, prices, capital, cost_bps, financing)

    # Baselines: do nothing (cash), or buy both stocks equally and hold.
    window = prices.loc[weights.index]
    curves = {
        "Pairs strategy": strategy_equity,
        "Buy & hold 50/50": capital * (window / window.iloc[0]).mean(axis=1),
    }
    print_report(curves, weights)

    # Diagnostics: is the strategy's idea flawed, or are costs eating a thin edge?
    gross_equity = simulate(weights, prices, capital, 0.0, 0.0)
    print(
        f"Return before costs: {gross_equity.iloc[-1] / capital - 1:+.1%} | "
        f"after costs & financing: {strategy_equity.iloc[-1] / capital - 1:+.1%}"
    )
    print(trade_summary(strategy_equity, weights))

    ok = check_no_lookahead(strategy, prices, eval_start)
    print(f"Lookahead check: {'PASS' if ok else 'FAIL - strategy is using future data'}")

    if show_chart:
        plot_curves(curves)


if __name__ == "__main__":
    main()