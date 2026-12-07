"""
testing.py - simulated "paper trading" of a strategy over recent history.

What this does
--------------
Replays the last N years of daily prices one day at a time, asks the strategy what
it wants to hold at each close, and simulates holding that portfolio through the
next day (including trading costs and short financing).

Two strategies
--------------
pairs  : statistical arbitrage on two related stocks (arbitrage.py).
nature : trades stocks exposed to weather and sea conditions (nature.py), using
         data from nature_data.py. Needs an internet connection in "yahoo" mode.

Two modes (for either strategy)
-------------------------------
single : test in detail and compare with buy-and-hold.
scan   : pairs  -> test a list of pairs with the same settings and rank them.
         nature -> test each weather signal on its own and rank them, to see which
                   (if any) carries an edge.

Why not use Trading 212's practice account for this?
----------------------------------------------------
A practice account only moves forward in real time, so it cannot replay five years.
This script gives you the historical answer now; a Trading 212 practice account is
the right tool later for forward-testing a strategy that survives this.

Run it with `python testing.py`; every question has a default, so pressing Enter
through all of them works. Requires: pandas, numpy, statsmodels (pairs only),
yfinance (and matplotlib if you want the chart).
"""

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable, Optional, TypeVar, cast

import numpy as np
import pandas as pd

import ClaudeCoded.nature_data as nature_data
from ClaudeCoded.arbitrage import PairsStrategy, cointegration_pvalue
from ClaudeCoded.nature import NatureStrategy, Signal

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


@dataclass
class Settings:
    """Everything the user can tune, gathered in one place."""

    source: str
    years: int
    capital: float
    strategy: str = "pairs"
    entry_z: float = 2.0
    exit_z: float = 0.5
    cost_bps: float = 5.0
    financing_pct: float = 3.0
    # pairs only
    lookback: int = 60
    stop_z: float = 4.0
    max_coint_p: float = 0.10
    coint_window: int = 250
    # nature only
    max_hold: int = 20
    clim_years: int = 10
    data_lag: int = 1
    hedge: str = "SPY"


def ask_settings(kind: str = "pairs") -> Settings:
    """Ask for all numeric settings, in order. Questions depend on the strategy."""
    s = Settings(
        source=ask("Data source (yahoo / synthetic)", "yahoo", str).lower(),
        years=ask("Years to test", 5, int),
        capital=ask("Starting capital", 10_000.0, float),
        strategy=kind,
    )
    if kind == "pairs":
        s.lookback = ask("Lookback window (days)", 60, int)
    s.entry_z = ask("Entry z-score", 2.0, float)
    s.exit_z = ask("Exit z-score", 0.5, float)
    if kind == "pairs":
        s.stop_z = ask("Stop-loss z-score", 4.0, float)
        s.max_coint_p = ask("Cointegration filter: max p-value (1 = filter off)", 0.10, float)
        s.coint_window = ask("Cointegration test window (days)", 250, int)
    else:
        s.max_hold = ask("Max days to hold a weather trade", 20, int)
        s.clim_years = ask("Years of weather history that define 'normal'", 10, int)
        s.data_lag = ask("Weather data delay (days before it counts as known)", 1, int)
        s.hedge = ask("Market hedge ticker (none = no hedge)", "SPY", str).upper()
    s.cost_bps = ask("Trading cost (bps per unit traded)", 5.0, float)
    s.financing_pct = ask("Short financing (% per year)", 3.0, float)
    return s


def build_strategy(symbols: tuple[str, str], s: Settings) -> PairsStrategy:
    """Create the pairs strategy for one pair from the user's settings."""
    return PairsStrategy(
        symbols[0],
        symbols[1],
        lookback=s.lookback,
        entry_z=s.entry_z,
        exit_z=s.exit_z,
        stop_z=s.stop_z,
        max_coint_pvalue=s.max_coint_p,
        coint_window=s.coint_window,
    )


def build_nature_strategy(s: Settings, signals: Optional[list[Signal]] = None) -> NatureStrategy:
    """Create the nature strategy (all default signals unless a subset is given)."""
    hedge = None if s.hedge.upper() in ("", "NONE") else s.hedge
    try:
        return NatureStrategy(
            signals=signals,
            entry_z=s.entry_z,
            exit_z=s.exit_z,
            max_hold_days=s.max_hold,
            clim_years=s.clim_years,
            data_lag_days=s.data_lag,
            hedge_symbol=hedge,
        )
    except ValueError as err:
        raise SystemExit(str(err))


def parse_pairs(text: str) -> list[tuple[str, str]]:
    """Turn 'KO/PEP, XOM/CVX' into [('KO', 'PEP'), ('XOM', 'CVX')]."""
    pairs = []
    for item in text.split(","):
        legs = [leg.strip().upper() for leg in item.split("/")]
        if len(legs) == 2 and all(legs):
            pairs.append((legs[0], legs[1]))
        else:
            print(f"  Skipping '{item.strip()}' (expected the format AAA/BBB).")
    return pairs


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
        raise ValueError(f"No price data returned for {symbols}. Check the tickers and your connection.")

    # Wrap in DataFrame so the type is stable (pandas types this as DataFrame | Series).
    closes = pd.DataFrame(raw["Close"])
    missing = [s for s in symbols if s not in closes.columns]
    if missing:
        raise ValueError(f"No data found for: {', '.join(missing)}")
    return pd.DataFrame(closes[symbols]).dropna()


def make_synthetic_prices(
    symbols: tuple[str, str], n_days: int, seed: int = 42, mean_reverting: bool = True
) -> pd.DataFrame:
    """
    Build a fake pair for sanity-checking the strategy. B is a random walk; A follows
    B (elasticity 0.9) plus a gap. If `mean_reverting`, the gap is pulled back towards
    zero (a genuinely cointegrated pair, which the strategy should profit from);
    otherwise the gap is itself a random walk (correlated but not cointegrated).
    """
    rng = np.random.default_rng(seed)
    log_b = np.log(100) + np.cumsum(rng.normal(0.0003, 0.012, n_days))

    persistence = 0.95 if mean_reverting else 1.0
    spread = np.zeros(n_days)
    for t in range(1, n_days):
        spread[t] = persistence * spread[t - 1] + rng.normal(0, 0.01)

    log_a = np.log(80) + 0.9 * (log_b - log_b[0]) + spread
    index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    return pd.DataFrame(
        {symbols[0]: np.exp(log_a), symbols[1]: np.exp(log_b)}, index=index
    )


def load_pair_prices(
    symbols: tuple[str, str], s: Settings, warmup: int, seed: int = 42, mean_reverting: bool = True
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """
    Fetch prices for one pair, with enough history before the test window for the
    strategy to warm up. Returns (prices, first day of the test window).
    Raises ValueError if the data cannot be loaded.
    """
    test_start = date.today() - timedelta(days=int(365.25 * s.years))
    if s.source == "synthetic":
        prices = make_synthetic_prices(
            symbols, int(s.years * TRADING_DAYS) + warmup, seed, mean_reverting
        )
        eval_start = cast(pd.Timestamp, prices.index[warmup])
    else:
        # Trading days -> calendar days (~1.4x), plus a margin for holidays.
        warmup_start = test_start - timedelta(days=int(warmup * 1.6) + 10)
        prices = load_prices_yahoo(list(symbols), warmup_start, date.today())
        eval_start = cast(pd.Timestamp, pd.Timestamp(test_start))  # cast: pandas stubs allow NaT
    return prices, eval_start


def make_synthetic_nature_inputs(
    strategy: NatureStrategy,
    n_days: int,
    seed: int = 42,
    linked_signals: Optional[set[str]] = None,
    edge_bps: float = 15.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build fake weather plus fake prices for sanity-checking the nature strategy.
    Every stock follows a shared market plus its own noise. For each "linked" signal
    (None = all, empty set = none) the day AFTER the signal's z-score is at least 1,
    its longs get +edge_bps and its shorts -edge_bps. Linked signals are real edges
    the strategy should find; unlinked ones are pure noise it should not profit from.
    Returns (prices, weather).
    """
    rng = np.random.default_rng(seed)
    index = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    weather = nature_data.make_synthetic_weather(
        strategy.features, index[0] - pd.Timedelta(days=strategy.weather_lookback_days), index[-1], seed
    )
    strategy.set_data(weather)

    market = rng.normal(0.0004, 0.01, n_days)
    rets = {sym: market + rng.normal(0, 0.012, n_days) for sym in strategy.symbols}
    if strategy.hedge_symbol:
        rets[strategy.hedge_symbol] = market + rng.normal(0, 0.002, n_days)

    for sig in strategy.signals:
        if linked_signals is not None and sig.name not in linked_signals:
            continue
        z = np.array([strategy.signal_zscore(sig, day) for day in index])
        active = np.nan_to_num(z, nan=0.0) >= 1.0
        effect = np.zeros(n_days)
        effect[1:] = active[:-1] * edge_bps / 1e4  # weather today, price move tomorrow
        for sym in sig.longs:
            rets[sym] = rets[sym] + effect
        for sym in sig.shorts:
            rets[sym] = rets[sym] - effect

    prices = pd.DataFrame({sym: 100 * np.cumprod(1 + r) for sym, r in rets.items()}, index=index)
    return prices[strategy.symbols], weather


def load_nature_inputs(
    strategy: NatureStrategy,
    s: Settings,
    seed: int = 42,
    linked_signals: Optional[set[str]] = None,
) -> tuple[NatureStrategy, pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """
    Fetch prices AND natural data for the nature strategy. The weather reaches back
    far enough before the test window to define what "normal" looks like.
    If some natural data cannot be loaded (rate limits, outages), the signals that
    depend on it are dropped and the rest carry on, so the returned strategy may be
    a smaller copy of the one passed in.
    Returns (strategy, prices, weather, first day of the test window).
    Raises ValueError if nothing can be loaded.
    """
    test_start = date.today() - timedelta(days=int(365.25 * s.years))
    if s.source == "synthetic":
        prices, weather = make_synthetic_nature_inputs(
            strategy, int(s.years * TRADING_DAYS) + strategy.warmup, seed, linked_signals
        )
        eval_start = cast(pd.Timestamp, prices.index[strategy.warmup])
        return strategy, prices, weather, eval_start

    print("Loading weather and ocean data (cached after the first run)...")
    weather, problems = nature_data.load_weather(
        strategy.features, test_start - timedelta(days=strategy.weather_lookback_days), date.today()
    )
    for name, note in problems.items():
        print(f"  Note - {name}: {note}")

    usable = [sig for sig in strategy.signals if sig.feature in weather.columns]
    if not usable:
        raise ValueError(
            "None of the natural data could be loaded, so there is nothing to trade. "
            "Whatever did download is cached; run again in a few minutes (or after the "
            "limit resets) and it will pick up where it stopped."
        )
    if len(usable) < len(strategy.signals):
        dropped = [sig.name for sig in strategy.signals if sig not in usable]
        print(f"  Continuing without: {', '.join(dropped)} (no data). Run again later to include them.")
        strategy = build_nature_strategy(s, signals=usable)

    # Prices only for the stocks that are still in play.
    warmup_start = test_start - timedelta(days=int(strategy.warmup * 1.6) + 10)
    prices = load_prices_yahoo(strategy.symbols, warmup_start, date.today())
    eval_start = cast(pd.Timestamp, pd.Timestamp(test_start))
    return strategy, prices, weather, eval_start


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


@dataclass
class PairResult:
    """Outcome of backtesting one strategy instance."""

    weights: pd.DataFrame
    equity: pd.Series  # after costs and financing
    gross_equity: pd.Series  # before costs and financing


def evaluate_pair(strategy, prices: pd.DataFrame, eval_start: pd.Timestamp, s: Settings) -> PairResult:
    """Backtest one strategy instance, returning both net and pre-cost equity curves."""
    weights = generate_weights(strategy, prices, eval_start)
    return PairResult(
        weights=weights,
        equity=simulate(weights, prices, s.capital, s.cost_bps, s.financing_pct),
        gross_equity=simulate(weights, prices, s.capital, 0.0, 0.0),
    )


def check_no_lookahead(strategy, prices: pd.DataFrame, eval_start: pd.Timestamp) -> bool:
    """
    Guard against peeking at the future: weights computed on data truncated at an
    earlier date must exactly match the weights from the full run on those dates.
    """
    full = generate_weights(strategy, prices, eval_start)
    cutoff = prices.index[int(len(prices) * 0.7)]
    truncated = generate_weights(strategy, prices.loc[:cutoff], eval_start)
    return bool(np.allclose(full.loc[truncated.index].to_numpy(), truncated.to_numpy()))


def check_no_lookahead_nature(
    strategy: NatureStrategy, prices: pd.DataFrame, weather: pd.DataFrame, eval_start: pd.Timestamp
) -> bool:
    """
    The nature strategy owns its weather table, so truncating prices alone would not
    catch a peek at future weather. Here BOTH prices and weather are cut at an earlier
    date, and the weights must still match the full run on those dates.
    """
    full = generate_weights(strategy, prices, eval_start)
    cutoff = prices.index[int(len(prices) * 0.7)]
    strategy.set_data(weather.loc[:cutoff])
    truncated = generate_weights(strategy, prices.loc[:cutoff], eval_start)
    strategy.set_data(weather)  # put the full data back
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


def count_trades(weights: pd.DataFrame) -> int:
    """Number of times the strategy went from flat to holding a position."""
    in_market = weights.abs().sum(axis=1) > 0
    return int((in_market & ~in_market.shift(fill_value=False)).sum())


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
    print(f"\nTrades opened: {count_trades(weights)} | Time in market: {in_market.mean():.0%}")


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


def print_signal_activity(strategy: NatureStrategy) -> None:
    """How often each weather signal had data and how often it was switched on."""
    print(f"\n{'Signal':<20}{'Data available':>16}{'Days active':>13}  Story")
    for sig in strategy.signals:
        st = strategy.stats[sig.name]
        print(f"{sig.name:<20}{st['valid'] / max(st['seen'], 1):>16.0%}{st['on']:>13}  {sig.story}")
    print(
        "If 'Data available' is low, the weather history does not reach back far enough "
        "for that feature\n(marine data in particular may be shorter): that signal "
        "simply never fires."
    )


# --------------------------------------------------------------------------- #
# Modes                                                                        #
# --------------------------------------------------------------------------- #
def run_single(symbols: tuple[str, str], s: Settings, show_chart: bool) -> None:
    """Detailed test of one pair against buy-and-hold."""
    strategy = build_strategy(symbols, s)
    try:
        prices, eval_start = load_pair_prices(symbols, s, strategy.warmup)
    except ValueError as err:
        raise SystemExit(str(err))
    print(f"\nLoaded {len(prices)} daily prices, testing from {eval_start.date()}.")

    result = evaluate_pair(strategy, prices, eval_start, s)

    # Baseline: buy both stocks equally on day one and hold.
    window = prices.loc[result.weights.index]
    curves = {
        "Pairs strategy": result.equity,
        "Buy & hold 50/50": s.capital * (window / window.iloc[0]).mean(axis=1),
    }
    print_report(curves, result.weights)

    # Diagnostics: is the strategy's idea flawed, or are costs eating a thin edge?
    print(
        f"Return before costs: {result.gross_equity.iloc[-1] / s.capital - 1:+.1%} | "
        f"after costs & financing: {result.equity.iloc[-1] / s.capital - 1:+.1%}"
    )
    print(trade_summary(result.equity, result.weights))
    p_value = cointegration_pvalue(pd.DataFrame(prices[prices.index >= eval_start]))
    print(f"Cointegration p-value over the whole test window: {p_value:.3f} (descriptive only)")

    ok = check_no_lookahead(strategy, prices, eval_start)
    print(f"Lookahead check: {'PASS' if ok else 'FAIL - strategy is using future data'}")

    if show_chart:
        plot_curves(curves)


def run_scan(pairs: list[tuple[str, str]], s: Settings) -> None:
    """Backtest every pair with the same settings and rank them."""
    rows = []
    for i, symbols in enumerate(pairs):
        label = f"{symbols[0]}/{symbols[1]}"
        strategy = build_strategy(symbols, s)
        try:
            # Synthetic mode alternates mean-reverting and non-reverting fake pairs
            # so the ranking has something to tell apart.
            prices, eval_start = load_pair_prices(
                symbols, s, strategy.warmup, seed=i, mean_reverting=(i % 2 == 0)
            )
        except ValueError as err:
            print(f"  Skipping {label}: {err}")
            continue

        result = evaluate_pair(strategy, prices, eval_start, s)
        rows.append(
            {
                "pair": label,
                "p": cointegration_pvalue(pd.DataFrame(prices[prices.index >= eval_start])),
                "gross": result.gross_equity.iloc[-1] / s.capital - 1,
                "net": result.equity.iloc[-1] / s.capital - 1,
                "sharpe": compute_stats(result.equity).sharpe,
                "trades": count_trades(result.weights),
            }
        )
        print(f"  Tested {label}")

    if not rows:
        raise SystemExit("No pairs could be tested.")

    rows.sort(key=lambda r: r["gross"], reverse=True)
    print(f"\n{'Pair':<12}{'Coint p':>9}{'Before costs':>14}{'After costs':>13}{'Sharpe':>8}{'Trades':>8}")
    for r in rows:
        sharpe = "n/a" if np.isnan(r["sharpe"]) else f"{r['sharpe']:.2f}"
        print(
            f"{r['pair']:<12}{r['p']:>9.3f}{r['gross']:>14.1%}{r['net']:>13.1%}"
            f"{sharpe:>8}{r['trades']:>8}"
        )
    print(
        "\nCoint p is measured over the whole test window (small = the gap has been "
        "mean-reverting).\nCaution: ranking pairs on the same period you judge them on flatters "
        "the winners. Treat the top\nof this table as candidates to confirm on a different "
        "period, not as proven."
    )


def run_single_nature(s: Settings, show_chart: bool) -> None:
    """Detailed test of the full nature strategy against buy-and-hold."""
    strategy = build_nature_strategy(s)
    try:
        strategy, prices, weather, eval_start = load_nature_inputs(strategy, s)
    except ValueError as err:
        raise SystemExit(str(err))
    strategy.set_data(weather)
    print(
        f"\nLoaded {len(prices)} daily prices and {len(weather)} days of natural data "
        f"({weather.index[0].date()} to {weather.index[-1].date()}), testing from {eval_start.date()}."
    )

    result = evaluate_pair(strategy, prices, eval_start, s)

    # Baselines: the signal stocks held equally, and (if used) the market hedge ticker.
    window = prices.loc[result.weights.index]
    basket = window[strategy.traded_symbols]
    curves = {
        "Nature strategy": result.equity,
        "Buy & hold stocks": s.capital * (basket / basket.iloc[0]).mean(axis=1),
    }
    if strategy.hedge_symbol:
        hedge = window[strategy.hedge_symbol]
        curves[f"Buy & hold {strategy.hedge_symbol}"] = s.capital * hedge / hedge.iloc[0]
    print_report(curves, result.weights)

    print(
        f"Return before costs: {result.gross_equity.iloc[-1] / s.capital - 1:+.1%} | "
        f"after costs & financing: {result.equity.iloc[-1] / s.capital - 1:+.1%}"
    )
    print(trade_summary(result.equity, result.weights))
    print_signal_activity(strategy)  # read before the lookahead check resets the counters

    ok = check_no_lookahead_nature(strategy, prices, weather, eval_start)
    print(f"\nLookahead check (prices and weather): {'PASS' if ok else 'FAIL - strategy is using future data'}")

    if show_chart:
        plot_curves(curves)


def run_scan_nature(s: Settings) -> None:
    """Backtest each weather signal on its own and rank them."""
    full = build_nature_strategy(s)
    # In synthetic mode every other signal gets a planted edge, so the ranking has
    # something to tell apart (marked with * in the table).
    planted = {sig.name for i, sig in enumerate(full.signals) if i % 2 == 0}
    try:
        full, prices, weather, eval_start = load_nature_inputs(full, s, linked_signals=planted)
    except ValueError as err:
        raise SystemExit(str(err))
    print(f"\nLoaded {len(prices)} daily prices, testing from {eval_start.date()}.")

    rows = []
    for sig in full.signals:
        strategy = build_nature_strategy(s, signals=[sig])
        strategy.set_data(weather)
        result = evaluate_pair(strategy, prices, eval_start, s)
        st = strategy.stats[sig.name]
        rows.append(
            {
                "name": sig.name + ("*" if s.source == "synthetic" and sig.name in planted else ""),
                "gross": result.gross_equity.iloc[-1] / s.capital - 1,
                "net": result.equity.iloc[-1] / s.capital - 1,
                "sharpe": compute_stats(result.equity).sharpe,
                "trades": count_trades(result.weights),
                "data": st["valid"] / max(st["seen"], 1),
            }
        )
        print(f"  Tested {sig.name}")

    rows.sort(key=lambda r: r["gross"], reverse=True)
    print(f"\n{'Signal':<22}{'Before costs':>14}{'After costs':>13}{'Sharpe':>8}{'Trades':>8}{'Data':>7}")
    for r in rows:
        sharpe = "n/a" if np.isnan(r["sharpe"]) else f"{r['sharpe']:.2f}"
        print(
            f"{r['name']:<22}{r['gross']:>14.1%}{r['net']:>13.1%}{sharpe:>8}{r['trades']:>8}{r['data']:>7.0%}"
        )
    print(
        "\nEach signal is run alone (market-hedged unless you turned the hedge off). 'Data' is the share "
        "of days\nthe weather feed could score the signal. Caution: with several signals tried on the same "
        "period, one\nwill look good by luck. Confirm the top of this table on a different period before "
        "believing it."
    )


# --------------------------------------------------------------------------- #
# Entry point                                                                  #
# --------------------------------------------------------------------------- #
def main() -> None:
    print("Paper test - press Enter to accept the [default].\n")

    kind = ask("Strategy (pairs / nature)", "pairs", str).lower()
    if kind not in ("pairs", "nature"):
        raise SystemExit("Strategy must be 'pairs' or 'nature'.")

    if kind == "nature":
        mode = ask("Mode (single / scan = each signal on its own)", "single", str).lower()
        settings = ask_settings("nature")
        if mode == "scan":
            run_scan_nature(settings)
        else:
            show_chart = ask("Show chart? (y/n)", "n", str).lower().startswith("y")
            run_single_nature(settings, show_chart)
        return

    mode = ask("Mode (single / scan)", "single", str).lower()
    if mode == "scan":
        pairs = parse_pairs(
            ask("Pairs to scan (AAA/BBB, comma separated)", "KO/PEP,XOM/CVX,V/MA,HD/LOW,GS/MS", str)
        )
        if not pairs:
            raise SystemExit("No valid pairs given.")
    else:
        pairs = parse_pairs(ask("Pair to test (AAA/BBB)", "KO/PEP", str))
        if not pairs:
            raise SystemExit("Please give a pair in the format AAA/BBB.")

    settings = ask_settings("pairs")

    if mode == "scan":
        run_scan(pairs, settings)
    else:
        show_chart = ask("Show chart? (y/n)", "n", str).lower().startswith("y")
        run_single(pairs[0], settings, show_chart)


if __name__ == "__main__":
    main()