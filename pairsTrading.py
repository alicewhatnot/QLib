import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import coint

# Parameters
symbol_a = "KO"
symbol_b = "PEP"
lookback = 60               # days used for the rolling regression and z-score
entry_z = 1.0               # enter when the spread is this many std devs from fair
exit_z = 0.5                # exit when it comes back inside this
stop_z = 4.0                # bail out if it goes this far against us
gross_exposure = 1.0        # total |long| + |short| as a share of the portfolio

max_coint_pvalue = 0.10     # only enter if the pair passed the cointegration test (1.0 = filter off)
coint_window = 250          # days of history the cointegration test looks at

initial_cash = 10000
cost_bps = 5    # cost per trade as a fraction of the trade value, in basis points
cost = cost_bps / 10000

assert 0 <= exit_z < entry_z < stop_z, "Need 0 <= exit_z < entry_z < stop_z"
use_coint_filter = max_coint_pvalue < 1.0

# Days of history needed before we can trade
warmup = max(lookback, coint_window) if use_coint_filter else lookback

# Get historical data
stock = pd.DataFrame({
    symbol_a: yf.Ticker(symbol_a).history(period="10y", auto_adjust=True)['Close'],
    symbol_b: yf.Ticker(symbol_b).history(period="10y", auto_adjust=True)['Close'],
}).dropna()

# Logs make the hedge ratio scale-free: beta is the % move in A per 1% move in B.
log_a = stock[symbol_a].apply(np.log)
log_b = stock[symbol_b].apply(np.log)

# Rolling regression of log(A) on log(B) over the last 60 days:
#   log(A) = alpha + beta * log(B) + residual
# Today's price is inside the window, which is fine: we only act on it at the close.
covariance = log_a.rolling(lookback).cov(log_b)
variance_a = log_a.rolling(lookback).var()
variance_b = log_b.rolling(lookback).var()

# Hedge ratio: how many dollars of B offset one dollar of A
stock['Beta'] = covariance / variance_b
alpha = log_a.rolling(lookback).mean() - stock['Beta'] * log_b.rolling(lookback).mean()

# Spread: how far A sits from where B says it should be
stock['Residual'] = log_a - (alpha + stock['Beta'] * log_b)

# Standard deviation of the residuals inside the window
spread_std = ((variance_a - stock['Beta'] * covariance).clip(lower=0)) ** 0.5
spread_std = spread_std.where(spread_std > 0)

# Z-score: how many "normal wiggles" the spread is from fair value.
# Negative = A is cheap versus B, positive = A is expensive versus B.
stock['Z'] = stock['Residual'] / spread_std

# The cointegration test needs a long history, so keep all prices for it...
all_prices = stock[[symbol_a, symbol_b]]

# ...then drop the warm-up days so the strategy and buy & hold start on the same day.
stock = stock.iloc[warmup:]


def max_drawdown(values):
    # Biggest fall from a previous peak, e.g. -0.25 = -25%
    return (values / values.cummax() - 1).min()


def print_results(name, values, exposure):
    print(f"{name}")
    print(f"  Total return: {(values.iloc[-1] / initial_cash - 1) * 100:.2f}%")
    print(f"  Max drawdown: {max_drawdown(values) * 100:.2f}%")
    print(f"  Average exposure: {exposure.mean() * 100:.1f}%")


def cointegration_pvalue(prices):
    # Engle-Granger test on the log prices of the two stocks.
    # Small p-value (below ~0.05) = evidence the spread keeps coming back to fair value.
    # Large p-value = the pair is correlated but the gap may just wander forever.
    logs = np.log(prices.to_numpy(dtype=float))
    try:
        _, p_value, _ = coint(logs[:, 0], logs[:, 1])
    except Exception:  # flat prices, too few rows, ...
        return 1.0
    return float(p_value)


# Portfolio variables
cash = initial_cash
shares_a = 0
shares_b = 0    # negative when short

position = 0    # +1 = long the spread (long A, short B), -1 = short the spread, 0 = flat

# Orders are decided at the close and filled at the next day's close.
# The target is (weight of A, weight of B) as a share of the portfolio.
pending_target = None

coint_blocked = 0   # entry signals rejected by the cointegration filter

portfolio_values = []
exposures = []
entry_dates = []
entry_z_values = []
exit_dates = []
exit_z_values = []

# Go through each trading day
for date, row in stock.iterrows():

    price_a = row[symbol_a]
    price_b = row[symbol_b]
    beta = row['Beta']
    z = row['Z']

    # Fill yesterday's order at today's close.
    # Sizes use the portfolio's current value, and the hedge ratio from the day we decided.
    if pending_target is not None:
        total_value = cash + shares_a * price_a + shares_b * price_b

        new_shares_a = pending_target[0] * total_value / price_a
        new_shares_b = pending_target[1] * total_value / price_b

        trade_a = (new_shares_a - shares_a) * price_a
        trade_b = (new_shares_b - shares_b) * price_b

        # Buying spends cash, selling or shorting adds it. Costs are paid on both legs.
        cash -= trade_a + trade_b + (abs(trade_a) + abs(trade_b)) * cost
        shares_a = new_shares_a
        shares_b = new_shares_b

        if pending_target == (0, 0):
            exit_dates.append(date)
            exit_z_values.append(z)
        else:
            entry_dates.append(date)
            entry_z_values.append(z)

        pending_target = None

    # Decide the position from today's z-score
    new_position = position

    if beta <= 0:
        # The pair isn't moving together, stand aside
        new_position = 0

    elif position == 0:
        # Only enter inside the band [entry_z, stop_z). Beyond stop_z we stay out,
        # otherwise a stop-out would immediately re-enter the same trade.
        wanted = 0
        if -stop_z < z <= -entry_z:
            wanted = 1      # A is cheap versus B: buy the spread
        elif entry_z <= z < stop_z:
            wanted = -1     # A is expensive versus B: sell the spread

        # The test is slow, so only run it on the days a trade is actually on the table.
        if wanted != 0:
            recent = all_prices.loc[:date].tail(coint_window)
            if not use_coint_filter or cointegration_pvalue(recent) <= max_coint_pvalue:
                new_position = wanted
            else:
                coint_blocked += 1

    else:
        # signed_z starts around -entry_z and rises towards 0 as the spread
        # reverts in our favour (for both long and short spreads).
        signed_z = position * z

        if signed_z <= -stop_z:
            new_position = 0    # stop-loss: moved too far against us
        elif signed_z >= -exit_z:
            new_position = 0    # back at (or past) fair value

    # Turn a change of position into an order for tomorrow
    if new_position != position:
        if new_position == 0:
            pending_target = (0, 0)
        else:
            # Long/short one unit of A against beta units of B, scaled so that
            # total gross exposure equals gross_exposure.
            scale = gross_exposure / (1 + beta)
            pending_target = (new_position * scale, -new_position * beta * scale)

        position = new_position

    # Record portfolio value and how much of it is exposed (long + short)
    total_value = cash + shares_a * price_a + shares_b * price_b
    portfolio_values.append(total_value)
    exposures.append((abs(shares_a * price_a) + abs(shares_b * price_b)) / total_value)

# Store portfolio values
stock['Portfolio'] = portfolio_values
stock['Exposure'] = exposures

# Buy and hold comparison: half the money in each stock, from the same start day
stock['Buy & Hold'] = initial_cash * (
    0.5 * stock[symbol_a] / stock[symbol_a].iloc[0]
    + 0.5 * stock[symbol_b] / stock[symbol_b].iloc[0]
)

# Holding a constant amount of that basket equal to the strategy's average exposure.
# If the pairs strategy can't beat this, the trading adds nothing, it just holds less.
matched_returns = stock['Buy & Hold'].pct_change().fillna(0) * stock['Exposure'].mean()
stock['Matched Exposure'] = initial_cash * (1 + matched_returns).cumprod()

# Plot results
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 10))

ax[0].plot(stock.index, stock['Portfolio'], label="Pairs Trading")
ax[0].plot(stock.index, stock['Buy & Hold'], label=f"Buy & Hold ({symbol_a}/{symbol_b})")
ax[0].plot(stock.index, stock['Matched Exposure'], label="Matched Exposure",
           linestyle="--")

ax[0].scatter(entry_dates, [
    stock.loc[d, 'Portfolio'] for d in entry_dates
], marker='^', color='green', label="Enter")

ax[0].scatter(exit_dates, [
    stock.loc[d, 'Portfolio'] for d in exit_dates
], marker='v', color='red', label="Exit")

ax[0].set_title("Pairs Trading Strategy")
ax[0].set_ylabel("Portfolio Value ($)")
ax[0].legend()
ax[0].grid()

ax[1].plot(stock.index, stock['Z'], label="Spread Z-score")
ax[1].axhline(entry_z, color='green', linestyle="--", label="Entry")
ax[1].axhline(-entry_z, color='green', linestyle="--")
ax[1].axhline(exit_z, color='gray', linestyle=":", label="Exit")
ax[1].axhline(-exit_z, color='gray', linestyle=":")
ax[1].axhline(stop_z, color='red', linestyle=":", label="Stop")
ax[1].axhline(-stop_z, color='red', linestyle=":")

ax[1].scatter(entry_dates, entry_z_values, marker='^',
              color='green', label="Enter")

ax[1].scatter(exit_dates, exit_z_values, marker='v',
              color='red', label="Exit")

ax[1].set_title(f"{symbol_a} vs {symbol_b} Spread and Trading Signals")
ax[1].set_ylabel("Z-score")
ax[1].legend()
ax[1].grid()

ax[2].plot(stock.index, stock['Exposure'], label="Pairs Trading")

ax[2].set_title("Gross exposure (long + short, share of portfolio)")
ax[2].set_ylabel("Exposure")
ax[2].set_xlabel("Date")
ax[2].legend()
ax[2].grid()

plt.tight_layout()
plt.show()

# Final results
print(f"Starting portfolio: ${initial_cash:,.2f}")
print(f"Final portfolio: ${stock['Portfolio'].iloc[-1]:,.2f}")
print(f"Number of entries: {len(entry_dates)}")
print(f"Number of exits: {len(exit_dates)}")
print(f"Entries blocked by the cointegration filter: {coint_blocked}")
print()

print_results("Pairs Trading", stock['Portfolio'], stock['Exposure'])
print_results("Buy & Hold", stock['Buy & Hold'], pd.Series(1.0, index=stock.index))
print_results("Matched Exposure", stock['Matched Exposure'],
              pd.Series(stock['Exposure'].mean(), index=stock.index))