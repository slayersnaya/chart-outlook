"""일봉(주식)과 1시간·4시간·일봉(코인)을 받아 data/analog/*.pkl 로 저장. 다시 부르면 새로 받는다."""
import cert, sys, time, json, requests, numpy as np, pandas as pd, yfinance as yf
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from names import rows
OUT = Path(__file__).resolve().parents[2] / "data" / "analog"; OUT.mkdir(parents=True, exist_ok=True)
def stock(tk):
    for k in range(3):
        try:
            d = yf.Ticker(tk).history(start="1990-01-01", interval="1d", auto_adjust=False, actions=True, timeout=30)
            if len(d) > 100: break
        except Exception as e: err = e
        time.sleep(2 + 3 * k)
    else: return tk, None
    if len(d) and pd.isna(d["Close"].iloc[-1]) and pd.notna(d["High"].iloc[-1]):      # 야후가 마지막 날 종가만 비워 줄 때가 있다: 그날 30분봉의 마지막 값으로 채운다
        try:
            m = yf.Ticker(tk).history(period="5d", interval="30m", auto_adjust=False, timeout=30); m = m[m.index.date == d.index[-1].date()]["Close"].dropna()
            if len(m) and d["Low"].iloc[-1] * 0.999 <= m.iloc[-1] <= d["High"].iloc[-1] * 1.001: d.loc[d.index[-1], "Close"] = float(m.iloc[-1])
        except Exception: pass
    d = d[["Open","High","Low","Close","Volume","Dividends"]].dropna(subset=["Open","High","Low","Close"])
    kr = tk.endswith((".KS", ".KQ")) or tk in ("^KS11", "^KQ11"); now = pd.Timestamp.now("Asia/Seoul" if kr else "America/New_York")
    d.index = d.index.tz_localize(None).normalize(); d = d[~d.index.duplicated(keep="last")]
    if now.hour * 60 + now.minute < (15 * 60 + 45 if kr else 16 * 60 + 15): d = d[d.index < now.tz_localize(None).normalize()]      # 장이 끝나기 전의 오늘 봉(미완성)은 뺀다
    if tk.endswith((".KS",".KQ")): d = d[d.Volume.fillna(0) > 0]
    d = d[(d[["Open","High","Low","Close"]] > 0).all(axis=1)]
    d.columns = ["o","h","l","c","v","div"]
    d.to_pickle(OUT / f"{tk.replace('^','_')}_1d.pkl"); return tk, (len(d), str(d.index[0].date()), str(d.index[-1].date()))
S = requests.Session()
import os; BINANCE = os.environ.get("BINANCE_BASE", "https://api.binance.com")      # 깃허브 등 미국 서버에서는 https://data-api.binance.vision 을 쓴다
def coin(a):
    tk, iv, start = a; ms = {"15m":900000,"1h":3600000,"4h":14400000,"1d":86400000}[iv]; t = int(pd.Timestamp(start).value // 10**6); buf = []
    while True:
        for k in range(5):
            r = S.get(BINANCE + "/api/v3/klines", params=dict(symbol=tk, interval=iv, startTime=t, limit=1000), timeout=20)
            if r.status_code == 200: break
            time.sleep(int(r.headers.get("Retry-After", 3)) + 1)
        x = r.json()
        if not isinstance(x, list) or not x: break
        buf += x; t = x[-1][0] + ms
        if len(x) < 1000: break
        time.sleep(0.15)
    if not buf: return f"{tk}_{iv}", None
    d = pd.DataFrame([[float(z) for z in x[1:6]] for x in buf], columns=list("ohlcv"), index=pd.to_datetime([x[0] for x in buf], unit="ms") + pd.Timedelta(hours=9))
    if buf[-1][6] > time.time() * 1000: d = d.iloc[:-1]      # 아직 안 끝난 봉은 뺀다
    d["div"] = 0.0; d.to_pickle(OUT / f"{tk}_{iv}.pkl"); return f"{tk}_{iv}", (len(d), str(d.index[0]), str(d.index[-1]))
if __name__ == "__main__" and len(sys.argv) > 1:      # 하나만: python get.py RIVN 1d  /  python get.py PEPEUSDT 1h
    tk, iv = sys.argv[1], (sys.argv + ["1d"])[2]
    start = {"1d":"2017-01-01","4h":"2019-01-01","1h":"2022-01-01","15m":"2025-01-01"}[iv]
    print(coin((tk, iv, start)) if tk.endswith("USDT") else stock(tk)); sys.exit()
if __name__ == "__main__":
    R = rows(); t0 = time.time(); bad = []
    with ThreadPoolExecutor(4) as a, ThreadPoolExecutor(3) as b:
        fs = [a.submit(stock, r[1]) for r in R if r[0] != "코인"] + [b.submit(coin, (r[1], iv, st)) for r in R if r[0] == "코인" for iv, st in (("1d","2017-01-01"),("4h","2019-01-01"),("1h","2022-01-01"))]
        for f in fs:
            n, x = f.result(); print(n, x, flush=True)
            if x is None: bad.append(n)
    print("끝", round(time.time() - t0), "초 · 못 받음", bad)
