import yfinance as yf
data = yf.Ticker("MSFT")
df = data.history(period='10y', auto_adjust=True)
print(df.isna().sum())