import yfinance as yf
import matplotlib.pyplot as plt

# Parameters
lookback = 20
dip_threshold = -0.05
buy_pct = 0.10
max_allocation = 1.00
crash_lookback = 5
crash_threshold = -0.08

# Graded strategy: weight is 0 at graded_start drawdown, max_allocation at graded_full
graded_start = -0.03
graded_full = -0.12

# Core + dip strategy: always hold base_weight in SPY, add up to max_allocation on dips
base_weight = 0.50

initial_cash = 10000
cost_bps = 5    # cost per trade as a fraction of the trade value, in basis points
cost = cost_bps / 10000

# Get historical data
data = yf.Ticker("SPY")
stock = data.history(period="max", auto_adjust=True)

# Calculate the highest price over the previous 20 days
# Shifted to avoid using todays.
stock['Reference'] = stock['Close'].rolling(lookback).max().shift(1)

# Calculate the price at which we want to buy
stock['Buy Price'] = stock['Reference'] * (1 + dip_threshold)

# Calculates the percentage change over the last 5 days to track a stock crash.
stock['Crash Change'] = stock['Close'].pct_change(crash_lookback)

# Drop the days without enough history so the strategy, the graded strategy
# and buy & hold all start on the same day.
stock = stock.dropna(subset=['Reference', 'Crash Change'])


def max_drawdown(values):
    # Biggest fall from a previous peak, e.g. -0.25 = -25%
    return (values / values.cummax() - 1).min()


def print_results(name, values, exposure):
    print(f"{name}")
    print(f"  Total return: {(values.iloc[-1] / initial_cash - 1) * 100:.2f}%")
    print(f"  Max drawdown: {max_drawdown(values) * 100:.2f}%")
    print(f"  Average exposure: {exposure.mean() * 100:.1f}%")


def graded_weights(stock):
    # Target weight from how far price is below the recent high.
    # Linear ramp: 0 at graded_start, max_allocation at graded_full, clipped outside.
    drawdown = stock['Close'] / stock['Reference'] - 1
    weight = max_allocation * (
        (drawdown - graded_start) / (graded_full - graded_start)
    ).clip(0, 1)

    # Same crash filter as the original strategy
    return weight.where(stock['Crash Change'] > crash_threshold, 0)


def weight_backtest(stock, weight):
    returns = stock['Close'].pct_change().fillna(0)

    # Weight is decided at the close of day t, traded at the close of day t+1,
    # so the first return it earns is day t+2. Hence shift(2).
    position = weight.shift(2).fillna(0)

    # Cost is paid on every change in position
    turnover = position.diff().abs().fillna(position.abs())
    strategy_returns = position * returns - turnover * cost

    values = initial_cash * (1 + strategy_returns).cumprod()
    return values, position, turnover


# Portfolio variables
cash = initial_cash
shares = 0

dip_active = False
target_price = 0

# Orders are decided at the close and filled at the next day's close
pending_buy = False
pending_sell = False

portfolio_values = []
exposures = []
buy_dates = []
buy_prices = []
sell_dates = []
sell_prices = []

# Go through each trading day
for date, row in stock.iterrows():

    price = row['Close']
    reference = row['Reference']
    buy_price = row['Buy Price']

    # Fill yesterday's sell order at today's close
    if pending_sell:
        cash += shares * price * (1 - cost)
        shares = 0
        pending_sell = False

        sell_dates.append(date)
        sell_prices.append(price)

    # Fill yesterday's buy order at today's close.
    # Sizes use the portfolio's current value and real allocation, not the cost basis.
    if pending_buy:
        total_value = cash + shares * price

        amount = min(
            total_value * buy_pct,
            total_value * max_allocation - shares * price,
            cash
        )

        if amount > 0:
            shares += amount * (1 - cost) / price
            cash -= amount

            buy_dates.append(date)
            buy_prices.append(price)

        pending_buy = False

    # Exit: decide to sell everything when price recovers
    if shares > 0 and price >= target_price:
        pending_sell = True
        dip_active = False

    # Buy: only buy once per dip, don't buy if there's a stock crash.
    if (not dip_active
    and price <= buy_price
    and row['Crash Change'] > crash_threshold):

        pending_buy = True
        target_price = reference
        dip_active = True

    # Reset dip detection when price rises above the threshold
    if dip_active and price > buy_price:
        dip_active = False

    # Record portfolio value and how much of it is in the stock
    total_value = cash + shares * price
    portfolio_values.append(total_value)
    exposures.append(shares * price / total_value)

# Store portfolio values
stock['Portfolio'] = portfolio_values
stock['Exposure'] = exposures

# Buy and hold comparison (starts on the same day as the strategy)
stock['Buy & Hold'] = initial_cash * stock['Close'] / stock['Close'].iloc[0]

# Holding a constant amount of stock equal to the strategy's average exposure.
# If the dip strategy can't beat this, the timing adds nothing, it just holds less stock.
matched_returns = stock['Close'].pct_change().fillna(0) * stock['Exposure'].mean()
stock['Matched Exposure'] = initial_cash * (1 + matched_returns).cumprod()

# Graded strategy: target weight series, then returns from the shifted weight
stock['Graded Weight'] = graded_weights(stock)
stock['Graded'], graded_position, graded_turnover = weight_backtest(
    stock, stock['Graded Weight']
)

# Core + dip: sits at base_weight, and the graded dip signal tops it up towards max_allocation
core_weight = base_weight + (max_allocation - base_weight) * stock['Graded Weight'] / max_allocation
stock['Core + Dip'], core_position, core_turnover = weight_backtest(stock, core_weight)

# Buy & hold scaled down to the same average exposure as Core + Dip.
# Same amount of stock on average, so any gap between the two lines is down to timing.
core_returns = stock['Close'].pct_change().fillna(0) * core_position.mean()
stock['Core Matched'] = initial_cash * (1 + core_returns).cumprod()

# Plot results
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 10))

ax[0].plot(stock.index, stock['Portfolio'], label="Dip Buying")
ax[0].plot(stock.index, stock['Graded'], label="Graded Dip Buying")
ax[0].plot(stock.index, stock['Buy & Hold'], label="Buy & Hold")
ax[0].plot(stock.index, stock['Matched Exposure'], label="Matched Exposure",
           linestyle="--")

ax[0].scatter(buy_dates, [
    stock.loc[d, 'Portfolio'] for d in buy_dates
], marker='^', color='green', label="Buy")

ax[0].set_title("Dip Buying Strategy")
ax[0].set_ylabel("Portfolio Value ($)")
ax[0].legend()
ax[0].grid()

ax[1].plot(stock.index, stock['Close'], label="SPY Price")
ax[1].plot(stock.index, stock['Buy Price'], label="Buy Threshold",
           linestyle="--")

ax[1].scatter(buy_dates, buy_prices, marker='^',
              color='green', label="Buy")

ax[1].scatter(sell_dates, sell_prices, marker='v',
              color='red', label="Sell")

ax[1].set_title("SPY Price and Trading Signals")
ax[1].set_ylabel("Price ($)")
ax[1].legend()
ax[1].grid()

ax[2].plot(stock.index, stock['Exposure'], label="Dip Buying")
ax[2].plot(stock.index, graded_position, label="Graded Dip Buying")

ax[2].set_title("Exposure (share of portfolio in SPY)")
ax[2].set_ylabel("Exposure")
ax[2].set_xlabel("Date")
ax[2].legend()
ax[2].grid()

fig.tight_layout()

# Second figure: does timing beat holding the same average amount of stock?
fig2, ax2 = plt.subplots(2, 1, sharex=True, figsize=(10, 7))

ax2[0].plot(stock.index, stock['Core + Dip'], label="Core + Dip")
ax2[0].plot(stock.index, stock['Core Matched'],
            label=f"Buy & Hold at {core_position.mean() * 100:.0f}% (same average exposure)")
ax2[0].plot(stock.index, stock['Buy & Hold'], label="Buy & Hold (100%)",
            linestyle="--")

ax2[0].set_title("Core + Dip vs Buy & Hold")
ax2[0].set_ylabel("Portfolio Value ($)")
ax2[0].legend()
ax2[0].grid()

ax2[1].plot(stock.index, stock['Core + Dip'] - stock['Core Matched'])
ax2[1].axhline(0, color='black', linewidth=1)

ax2[1].set_title("Core + Dip minus same-exposure Buy & Hold (above 0 = timing helped)")
ax2[1].set_ylabel("Difference ($)")
ax2[1].set_xlabel("Date")
ax2[1].grid()

fig2.tight_layout()
plt.show()

# Final results
print(f"Starting portfolio: ${initial_cash:,.2f}")
print(f"Final portfolio: ${stock['Portfolio'].iloc[-1]:,.2f}")
print(f"Number of buys: {len(buy_dates)}")
print(f"Number of sells: {len(sell_dates)}")
print(f"Days where graded weight changed: {int((graded_turnover > 0).sum())}")
print()

print_results("Dip Buying", stock['Portfolio'], stock['Exposure'])
print_results("Graded Dip Buying", stock['Graded'], graded_position)
print_results("Buy & Hold", stock['Buy & Hold'], stock['Close'] * 0 + 1)
print_results("Matched Exposure", stock['Matched Exposure'],
              stock['Close'] * 0 + stock['Exposure'].mean())
print_results("Core + Dip", stock['Core + Dip'], core_position)
print_results("Core Matched", stock['Core Matched'],
              stock['Close'] * 0 + core_position.mean())

