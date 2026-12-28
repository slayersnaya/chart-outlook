"""분석 대상 만들기 -> universe.json, 자료 받기 -> data/analog. 주식 약 200 + 지수·ETF, 코인 300."""
import cert, sys, json, time, requests, numpy as np, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D = Path(__file__).resolve().parent; sys.path.insert(0, str(D.parents[1]))
from names import rows; import get
try: from trader import universe as U, universe_wide as W      # 종목 목록을 새로 만들 때만 쓴다(자료 받기에는 필요 없음)
except ImportError: U = W = None
OUT = get.OUT; MINBAR = {"1d": 260, "4h": 500, "1h": 1500}      # 200선과 매물대를 계산할 수 있는 최소 길이. 닮은 과거는 다른 코인에서도 찾는다
US_ADD = """ADBE 어도비|NOW 서비스나우|INTU 인튜이트|IBM IBM|CSCO 시스코|TXN 텍사스인스트루먼트|ADI 아날로그디바이스|KLAC KLA|SNPS 시놉시스|CDNS 케이던스|ANET 아리스타|DELL 델|SNOW 스노우플레이크|DDOG 데이터독|NET 클라우드플레어|ZS 지스케일러|FTNT 포티넷|SHOP 쇼피파이|UBER 우버|ABNB 에어비앤비|BKNG 부킹홀딩스|SPOT 스포티파이|PYPL 페이팔|SOFI 소파이|HOOD 로빈후드|XYZ 블록|MA 마스터카드|BAC 뱅크오브아메리카|GS 골드만삭스|MS 모건스탠리|WFC 웰스파고|C 씨티그룹|AXP 아메리칸익스프레스|BLK 블랙록|PG P&G|PEP 펩시코|MCD 맥도날드|SBUX 스타벅스|NKE 나이키|HD 홈디포|LOW 로우스|TGT 타깃|PFE 화이자|MRK 머크|ABBV 애브비|AMGN 암젠|GILD 길리어드|VRTX 버텍스|REGN 리제네론|TMO 써모피셔|ISRG 인튜이티브서지컬|NVO 노보노디스크|CVX 셰브론|COP 코노코필립스|OXY 옥시덴털|LMT 록히드마틴|RTX RTX|NOC 노스롭그루먼|DE 디어|HON 허니웰|UPS UPS|FDX 페덱스|F 포드|GM GM|RIVN 리비안|T AT&T|VZ 버라이즌|TMUS T모바일|CMCSA 컴캐스트|VST 비스트라|CEG 컨스텔레이션에너지|GEV GE버노바|NEE 넥스트에라|VRT 버티브|APP 앱러빈|BABA 알리바바|PDD 핀둬둬|NIO 니오|RGTI 리게티컴퓨팅|OKLO 오클로"""
def coins():
    S = requests.Session(); j = lambda u, **p: S.get(u, params=p, timeout=30).json()
    info = {s["baseAsset"]: s["symbol"] for s in j("https://api.binance.com/api/v3/exchangeInfo", permissions="SPOT")["symbols"] if s["quoteAsset"] == "USDT" and s["status"] == "TRADING"}
    tk = {x["symbol"]: x for x in j("https://api.binance.com/api/v3/ticker/24hr")}
    mk = [m for m in j("https://api.upbit.com/v1/market/all", isDetails="true") if m["market"].startswith("KRW-")]
    up = {}
    for i in range(0, len(mk), 100): up.update({x["market"]: x for x in j("https://api.upbit.com/v1/ticker", markets=",".join(m["market"] for m in mk[i:i+100]))}); time.sleep(.2)
    fx = up["KRW-USDT"]["trade_price"]; STB = set("USDT USDC FDUSD TUSD USDP DAI USDG PYUSD EURC JPYC EUR EURI AEUR USD1 USDE XUSD BFUSD RLUSD USDS PAXG XAUT WBTC WBETH BNSOL U RWUSD BNCB".split())
    STK = set(W.WIDE_US) | {r[1] for r in rows()} | set("SPCX CRCL SNDK KORU SKHY SNXX BMNR ANT MSTR SOXL SOXS TQQQ SQQQ HOOD COIN".split())      # 바이낸스의 주식 토큰(NVDAB 등)은 코인이 아니라 뺀다
    out, no = [], {"유의": [], "가격 다름": []}
    for m in mk:
        b, k = m["market"][4:], m["market"]
        if b in STB: continue
        if m["market_event"]["warning"]: no["유의"].append(b); continue
        v = up[k]["acc_trade_price_24h"]; same = False
        if b in info:
            r = up[k]["trade_price"] / fx / float(tk[info[b]]["lastPrice"] or 1); same = .93 < r < 1.07      # 이름만 같은 다른 코인 거르기
            if not same: no["가격 다름"].append((b, round(r, 3)))
        if same: out.append([info[b], m["korean_name"], "BINANCE:" + info[b], v + float(tk[info[b]]["quoteVolume"]) * fx])
        else: out.append([k, m["korean_name"], "UPBIT:" + b + "KRW", v])
    have = {x[0] for x in out}; ub = {m["market"][4:] for m in mk}
    rest = sorted((s for b, s in info.items() if s not in have and b not in ub and b not in STB and b.isascii() and not (b.endswith("B") and b[:-1] in STK) and not b.endswith(("UP", "DOWN", "BULL", "BEAR"))), key=lambda s: -float(tk[s]["quoteVolume"]))
    out += [[s, s[:-4], "BINANCE:" + s, float(tk[s]["quoteVolume"]) * fx] for s in rest[:140]]
    return sorted(out, key=lambda x: -x[3]), no
SU = requests.Session()
def upbit(tk, iv, pages=10**6):
    url = "https://api.upbit.com/v1/candles/" + {"1d": "days", "4h": "minutes/240", "1h": "minutes/60"}[iv]; to = None; buf = []
    while True:
        for k in range(8):
            r = SU.get(url, params={"market": tk, "count": 200, **({"to": to} if to else {})}, timeout=20)
            if r.status_code == 200: break
            time.sleep(.6 + k * .5)
        x = r.json()
        if not isinstance(x, list) or not x: break
        buf += x; to = x[-1]["candle_date_time_utc"] + "Z"; time.sleep(.13)
        pages -= 1
        if len(x) < 200 or pages <= 0 or x[-1]["candle_date_time_kst"] < "2019": break
    if not buf: return None
    d = pd.DataFrame([[x["opening_price"], x["high_price"], x["low_price"], x["trade_price"], x["candle_acc_trade_volume"]] for x in buf], columns=list("ohlcv"), index=pd.to_datetime([x["candle_date_time_kst"] for x in buf])).astype(float).sort_index()
    d = d[~d.index.duplicated()]; d = d[d.index + pd.Timedelta({"1d": "1D", "4h": "4h", "1h": "1h"}[iv]) <= pd.Timestamp.now("Asia/Seoul").tz_localize(None)]
    d["div"] = 0.0; d.to_pickle(OUT / f"{tk}_{iv}.pkl"); return len(d)
def n(tk, iv):
    p = OUT / f"{tk.replace('^', '_')}_{iv}.pkl"; return len(pd.read_pickle(p)) if p.exists() else 0
if __name__ == "__main__":
    t0 = time.time(); base = rows(); st = [r for r in base if r[0] != "코인"]; seen = {r[1] for r in st}
    kr = [(c + ".KS", nm) for c, nm in list(W.WIDE_KS.items())] + [(c + ".KQ", nm) for c, nm in list(W.WIDE_KQ.items())]
    xf = D / 'kr_extra.json'; kr += [tuple(x) for x in json.loads(xf.read_text('utf-8'))] if xf.exists() else []      # 코스피 전 종목(보통주) + 코스닥 시총 상위 150
    for tk, nm in kr:
        if tk not in seen: st.append(("한국", tk, nm, "KRX:" + tk[:6])); seen.add(tk)
    for x in US_ADD.split("|"):
        tk, nm = x.split(" ", 1)
        if tk not in seen: st.append(("미국", tk, nm, tk)); seen.add(tk)
    st += [("미국", t, "", t.replace("-", ".")) for t in W.WIDE_US if t not in seen]      # S&P500 + 나스닥100 전체
    cn, no = coins(); print("코인 후보", len(cn), "뺀 것", no, flush=True)
    todo = [r[1] for r in st if not n(r[1], "1d")]
    err = []
    def safe(f, *a):
        try: return f(*a)
        except Exception as e: err.append((a, type(e).__name__)); return None
    with ThreadPoolExecutor(4) as a, ThreadPoolExecutor(4) as b, ThreadPoolExecutor(1) as c:
        F = [a.submit(safe, get.stock, t) for t in todo]
        for i, (tk, *_ ) in enumerate(cn):
            if tk.startswith("KRW-"): F += [c.submit(safe, upbit, tk, iv) for iv in ("1d", "4h") if not n(tk, iv)]
            else: F += [b.submit(safe, get.coin, (tk, iv, s)) for iv, s in (("1d", "2017-01-01"), ("4h", "2019-01-01")) + ((("1h", "2022-01-01"),) if i < 110 else ()) if not n(tk, iv)]
        for f in F: f.result()
    nf = D / "us_names.json"; nm = json.loads(nf.read_text("utf-8")) if nf.exists() else {}
    def name(t):
        import yfinance as yf
        k = yf.Ticker(t); k.history(period="5d"); m = k.history_metadata or {}; nm[t] = m.get("shortName") or m.get("longName") or t
    with ThreadPoolExecutor(4) as a: list(a.map(lambda t: safe(name, t), [r[1] for r in st if not r[2] and r[1] not in nm]))
    nf.write_text(json.dumps(nm, ensure_ascii=False), "utf-8"); st = [(r[0], r[1], r[2] or nm.get(r[1], r[1]), r[3]) for r in st]
    uni = [[r[0], r[1], r[2], r[3], ["1d"]] for r in st if n(r[1], "1d") >= MINBAR["1d"]]; short = [r[2] for r in st if n(r[1], "1d") < MINBAR["1d"]]
    k = h1 = 0; cs = []; bn = lambda x: x[1] == x[0][:-4] and not x[0].startswith("KRW-")      # 업비트에 없는 코인
    for tk, nm, tv, v in sorted(cn, key=lambda x: (bn(x), -x[3])):      # 업비트 원화 코인 먼저, 남는 자리는 바이낸스 거래대금 순
        iv = [i for i in ("1d", "4h", "1h") if n(tk, i) >= MINBAR[i]]
        if "1h" in iv and h1 >= 100: iv.remove("1h")
        if not iv: cs.append(nm); continue
        if k >= 300: continue
        k += 1; h1 += "1h" in iv; uni.append(["코인", tk, nm, tv, iv])
    (D / "universe.json").write_text(json.dumps(uni, ensure_ascii=False), "utf-8")
    from collections import Counter
    print("대상", Counter(u[0] for u in uni), "차트", sum(len(u[4]) for u in uni), "봉별", Counter(i for u in uni for i in u[4]))
    print("역사 짧아 뺌: 주식", short, "코인", len(cs), cs[:60]); print("오류", err[:10], "·", round(time.time() - t0), "초")
