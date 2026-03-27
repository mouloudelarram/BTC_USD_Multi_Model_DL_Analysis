import yfinance as yf

def fetch():
    btc_data = yf.download('BTC-USD', start="2010-07-17", end="2026-03-25")
    close = btc_data['Close'].squeeze()
    status = [
        'up' if close.iloc[n-1] < close.iloc[n] else 'down'
        for n in range(1, len(close))
    ]+['up']

    btc_data['tomorrow_status'] = status

    # save csv
    btc_data.to_csv('data.csv')

fetch()