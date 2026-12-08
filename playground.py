import yfinance as yf
import matplotlib.pyplot as plt

def drawdown(series):
    return series / series.cummax() - 1

data = yf.Ticker("NVDA")

stock = data.history(period="10y", auto_adjust=True)

stock_returns = (stock['Close'].pct_change().fillna(0) + 1).cumprod()

stock_drawdown = drawdown(stock['Close'])

fig, ax = plt.subplots(2, 1, sharex=True)

# First subplot: Returns
ax[0].plot(stock.index, stock_returns, label="Returns")
ax[0].set_ylabel("Return on $1")
ax[0].set_title("Stock Returns")
ax[0].set_yscale('log')
ax[0].legend()
ax[0].grid()

# Second subplot: Drawdown
ax[1].plot(stock.index, stock_drawdown, label="Drawdown", color="red")
ax[1].set_xlabel("Date")
ax[1].set_ylabel("Drawdown")
ax[1].set_title("Stock Drawdown")
ax[1].legend()
ax[1].grid()

max_drawdown = stock_drawdown.min()
print(f"Max drawdown was {max_drawdown}")

required_gain = (1 / (1 + max_drawdown) - 1) * 100

print(f"Gain required is {required_gain}")

# Date of maximum drawdown
trough_date = stock_drawdown.idxmin()

# Price at the previous peak
previous_peak = stock.loc[:trough_date, 'Close'].cummax().iloc[-1]

# Find first date after trough when price recovers
recovery = stock.loc[trough_date:]
recovery_dates = recovery.index[recovery['Close'] >= previous_peak]

if len(recovery_dates) > 0:
    recovery_date = recovery_dates[0]
    print(f"Drawdown trough: {trough_date.date()}")
    print(f"Recovery date: {recovery_date.date()}")
else:
    print("Stock has not yet recovered.")

plt.show()

