import yfinance as yf
import pandas as pd
import numpy as np
import requests
import tqdm
import re
from io import BytesIO
from PIL import Image

def get_quarter_bounds(year: int, quarter: int) -> tuple[str,str]:
    """Return ISO start/end dates for a given year & quarter."""
    quarters = {
        1: ("01-01","03-31"),
        2: ("04-01","06-30"),
        3: ("07-01","09-30"),
        4: ("10-01","12-31"),
    }
    if quarter not in quarters:
        raise ValueError("Quarter must be 1–4")
    start_day, end_day = quarters[quarter]
    return f"{year}-{start_day}", f"{year}-{end_day}"

def compute_quarterly_beta(
    stock_ticker: str,
    year: int,
    quarter: int,
    index_ticker: str = "^GSPC",
    freq: str = "1d"
) -> float:
    start, end = get_quarter_bounds(year, quarter)

    # Fetch each series individually, auto‐adjusted
    s = yf.Ticker(stock_ticker).history(
        start=start, end=end, interval=freq, auto_adjust=True)["Close"].rename(stock_ticker)

    i = yf.Ticker(index_ticker).history(
        start=start, end=end, interval=freq, auto_adjust=True)["Close"].rename(index_ticker)

    df = pd.concat([s, i], axis=1).dropna()
    returns = df.pct_change().dropna()

    cov = returns[stock_ticker].cov(returns[index_ticker])
    var = returns[index_ticker].var()
    return cov / var

def fetch_company_icon(ticker: str, size: int = 64) -> Image.Image:
    """
    Fetches the company logo for `ticker` via Clearbit,
    resizes it to (size x size), and returns a PIL Image.
    """
    # 1. Lookup the website domain via yfinance
    info = yf.Ticker(ticker).info
    website = info.get("website", "")
    domain = (
        website.replace("https://", "")
               .replace("http://", "")
               .split("/")[0]
    ) or f"{ticker.lower()}.com"

    # 2. Build the Clearbit logo URL
    logo_url = f"https://logo.clearbit.com/{domain}"

    # 3. Fetch & resize
    resp = requests.get(logo_url, timeout=5)
    resp.raise_for_status()
    img = Image.open(BytesIO(resp.content)).convert("RGBA")
    return img.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    dataset = pd.read_csv("10k_motley_fool.csv")
    betas = []

    for i in range(len(dataset)):
        if np.isnan(dataset['beta'].iloc[i]):
            ticker = re.sub(r'[^a-zA-Z]', '', dataset.iloc[i]['ticker'])
            qtr_info = dataset.iloc[i]['q'].split('-Q')

            year = int(re.sub(r"\D", "", qtr_info[0]))
            quarter = int(re.sub(r"\D", "", qtr_info[1]))

            # find following quarter
            quarter += 1
            if quarter == 5:
                year += 1
                quarter = 1
            
            try:
                beta = compute_quarterly_beta(ticker, year, quarter)
                print(ticker, year, quarter, beta)
            except Exception as e:
                print(ticker, year, quarter, e)
                beta = np.nan
        else:
            beta = dataset['beta'].iloc[i]
        
        betas.append(beta)
    
    dataset['beta2'] = betas
    dataset.to_csv("10k_motley_fool.csv")