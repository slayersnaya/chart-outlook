"""닮은 과거 찾기 엔진의 공통 부분: 자료 읽기·정리, 지표(특징) 계산, 가까운 과거 찾기.
모든 지표는 그 봉까지의 자료만 쓴다(미래 참조 없음). test_engine.py 가 확인한다."""
import sys, math, json
import numpy as np, pandas as pd
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view as swv

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "analog"
sys.path.insert(0, str(HERE))
from names import rows  # noqa

HZ = {"1d": (5, 20, 60), "4h": (6, 18, 42), "1h": (4, 24, 72), "15m": (4, 16, 48)}
STRIDE = {"1d": 2, "4h": 3, "1h": 6, "15m": 6}       # 후보(과거 봉)를 적어도 몇 봉마다 하나씩 쓰는지
MAXCAND = 250000    # 한 그룹의 후보가 이보다 많으면 더 성기게 뽑는다
MINBARS = {"1d": 260, "4h": 500, "1h": 1500, "15m": 500}       # 이보다 짧은 차트는 분석하지 않는다
IVSEC = {"1d": 86400, "4h": 14400, "1h": 3600, "15m": 900}
BUCKET = {"1d": 90 * 86400, "4h": 7 * 86400, "1h": 3 * 86400, "15m": 86400}   # 이 길이 안에 몰린 사례는 하나로 센다
WARM = 250          # 지표가 자리 잡는 데 필요한 봉 수
KNN = 300           # 가장 닮은 봉 몇 개를 뽑는지(겹침 제거 전)
PATH_K = (1, 2, 3, 5, 8, 13, 21, 34, 55)
STATE = ["d10", "d20", "d60", "d200", "s20", "s60", "rsi", "macdh", "macd", "bbp", "bbw", "vol1", "volr",
         "pocd", "pos120", "retr", "legdir", "chs", "chp", "chr2", "vreg", "dd252", "lchp", "lchs"]
LONGF = ("lchp", "lchs")      # 장기(250봉) 채널 특징. 앞 기간에서 도움이 되는지 따로 견준다
SHAPE = [f"p{k}" for k in PATH_K]
FEATS = STATE + SHAPE
SCALE = {k: 1.0 for k in FEATS}; CENTER = {}
try:      # 표준화 상수(2015년 이전 주식 자료에서 잰 값. 고정 상수라 미래 참조가 없다)
    from scale_const import SCALE as _S, CENTER as _C
    SCALE.update(_S); CENTER = dict(_C)
except Exception:
    pass
# 이유 설명에 쓰는 지표(사용자가 평소 보는 도구). (열쇠, 구간 수)
IND = [("d20", 5), ("d60", 5), ("d200", 5), ("s20", 5), ("rsi", 6), ("macdh", 5), ("bbp", 6), ("bbw", 5),
       ("vol1", 5), ("pocd", 5), ("fib", 8), ("chp", 5), ("chs", 5), ("p5", 5), ("lchp", 5)]
ZEDGE = np.array([-1.5, -0.5, 0.5, 1.5])


def universe():
    """[(그룹, 기호, 이름, 트레이딩뷰기호, [봉])]. universe.json 이 있으면 그것을, 없으면 names.py 를 쓴다."""
    p = HERE / "universe.json"
    if p.exists(): return [(g, tk, nm, tv, list(ivs)) for g, tk, nm, tv, ivs in json.loads(p.read_text(encoding="utf8"))]
    return [(g, tk, nm, tv, ["1d", "4h", "1h"] if g == "코인" else ["1d"]) for g, tk, nm, tv in rows()]


def fpath(tk, iv): return DATA / f"{tk.replace('^', '_')}_{iv}.pkl"


LEV = {"SOXL", "TQQQ", "UPRO", "SPXL", "TECL", "FNGU", "TNA", "UDOW", "LABU", "NVDL", "TSLL", "QLD", "SSO", "USD"}      # 2~3배 상품
INV = {"SOXS", "SQQQ", "SPXS", "SPXU", "SH", "PSQ", "SDS", "QID", "TECS", "TZA", "SDOW", "LABD", "NVDS", "TSLQ"}        # 거꾸로 움직이는 상품


def pool_group(grp, tk):
    """닮은 과거를 찾을 때 섞어 쓰는 묶음. 3배·인버스 상품은 일반 지수와 섞지 않는다."""
    if tk in INV: return grp + "/인버스"
    if tk in LEV: return grp + "/레버리지"
    return grp


def groups():
    """(묶음, 봉) -> [(기호, 이름, 트레이딩뷰기호)] (자료 파일이 있는 것만)"""
    g = {}
    for grp, tk, nm, tv, ivs in universe():
        for iv in ivs:
            if iv in HZ and fpath(tk, iv).exists(): g.setdefault((pool_group(grp, tk), iv), []).append((tk, nm, tv))
    return g


def is_coin(tk): return tk.endswith("USDT") or tk.startswith("KRW-")


def load(tk, iv, cut=None):
    """자료를 읽고 정리한다. 돌려주는 값: dict(ts[초], o,h,l,c,v, brk[이 봉에서 이어 붙일 수 없는 끊김])"""
    d = pd.read_pickle(fpath(tk, iv))
    d = d[(d[["o", "h", "l", "c"]] > 0).all(axis=1) & d[["o", "h", "l", "c"]].notna().all(axis=1)]
    d = d[~d.index.duplicated(keep="last")].sort_index()
    drop = 0.0
    if iv == "1d" and not is_coin(tk) and len(d) > 1:
        # 거래 없이 채워진 날(거래량 0, 고가=저가, 종가가 전날과 같음)은 뺀다. 거래량 자료가 아예 없는 지수는 고가≠저가라 걸리지 않는다
        v_ = d["v"].to_numpy(dtype=float); c_ = d["c"].to_numpy(dtype=float)
        dead = np.r_[False, (~(v_[1:] > 0)) & (d["h"].to_numpy(dtype=float)[1:] == d["l"].to_numpy(dtype=float)[1:]) & (c_[1:] == c_[:-1])]
        drop = float(dead.mean())
        if dead.any(): d = d[~dead]
    if cut is not None: d = d.iloc[:cut]
    o, h, l, c, v = (d[k].to_numpy(dtype=float).copy() for k in "ohlcv")
    h = np.maximum(h, np.maximum(o, c)); l = np.minimum(l, np.minimum(o, c))     # 고가<시가·종가 같은 어긋남 고침
    ts = d.index.values.astype("datetime64[s]").astype(np.int64)
    n = len(c); brk = np.zeros(n, bool)
    if n > 1 and is_coin(tk):
        brk = np.r_[False, np.diff(ts) > 3.5 * IVSEC.get(iv, 86400)]     # 봉이 4개 이상 빠진 자리(거래 없음·점검)는 이어 붙이지 않는다
        with np.errstate(all="ignore"):
            brk |= np.r_[False, np.abs(np.log(c[1:] / c[:-1])) > math.log(8)]   # 한 봉에 8배 넘게 변한 것은 자료 오류나 액면 변경으로 본다
    elif iv == "1d" and n > 1:
        r = np.zeros(n); r[1:] = c[1:] / c[:-1] - 1
        gap = np.zeros(n); gap[1:] = np.diff(ts) / 86400
        if tk.endswith((".KS", ".KQ")):
            lim = np.where(ts < pd.Timestamp("2015-06-15").value // 10**9, 0.155, 0.305)   # 가격제한폭 15% -> 30%
            brk = (np.abs(r) > lim) | (gap > 20)          # 제한폭을 넘는 변동(분할·합병 미반영, 빠진 날) 또는 긴 거래정지
        else:
            brk = (gap > 12) | (r > 1.5) | (r < -0.65)    # 하루 +150% 초과·-65% 미만은 자료 오류나 분할·분사 미반영으로 보고 이어 붙이지 않는다
    return dict(tk=tk, iv=iv, ts=ts, o=o, h=h, l=l, c=c, v=v, brk=brk, drop=drop)


def is_kr(tk): return tk.endswith((".KS", ".KQ")) or tk.startswith(("^KS", "^KQ"))


def own_counts(d, H):
    """그 종목의 모든 봉에서 센 누적 (결과가 있는 봉 수, 그 가운데 오른 봉 수). [i] = 0..i 번 봉까지."""
    r = labels(d, H); fin = np.isfinite(r); return np.cumsum(fin), np.cumsum(fin & (r > 0))


def zigzag(h, l, atr, k=4.0):
    """ATR의 k배만큼 되돌린 뒤에야 고점/저점으로 확정한다. 각 봉에서 그때까지 확정된 마지막 두 꼭짓점을 돌려준다."""
    n = len(h)
    lp = np.full(n, np.nan); pp = np.full(n, np.nan); li = np.full(n, -1, np.int64); pi = np.full(n, -1, np.int64)
    ep = np.full(n, np.nan); ei = np.full(n, -1, np.int64)      # 마지막 확정 꼭짓점 뒤 지금까지의 반대쪽 극값(아직 확정 아님)
    piv = []                                  # (확정된 봉, 꼭짓점 봉, 가격, +1 고점/-1 저점)
    d = 0; hi = h[0]; hii = 0; lo = l[0]; loi = 0
    lo2 = math.inf; lo2i = -1; hi2 = -math.inf; hi2i = -1
    lastp = math.nan; lasti = -1; prevp = math.nan; previ = -1
    hl = h.tolist(); ll = l.tolist(); al = atr.tolist()
    for t in range(1, n):
        ht = hl[t]; lt = ll[t]; a = al[t]
        if d >= 0:
            if ht > hi: hi = ht; hii = t; lo2 = math.inf
            elif lt < lo2: lo2 = lt; lo2i = t
        if d <= 0:
            if lt < lo: lo = lt; loi = t; hi2 = -math.inf
            elif ht > hi2: hi2 = ht; hi2i = t
        if a == a:
            if d >= 0 and hii < t and lt < hi - k * a:
                prevp, previ = lastp, lasti; lastp, lasti = hi, hii; piv.append((t, hii, hi, 1))
                d = -1; lo = math.inf; loi = t; hi2 = -math.inf
                for u in range(hii + 1, t + 1):
                    if ll[u] < lo: lo = ll[u]; loi = u
                for u in range(loi + 1, t + 1):
                    if hl[u] > hi2: hi2 = hl[u]; hi2i = u
            elif d <= 0 and loi < t and ht > lo + k * a:
                prevp, previ = lastp, lasti; lastp, lasti = lo, loi; piv.append((t, loi, lo, -1))
                d = 1; hi = -math.inf; hii = t; lo2 = math.inf
                for u in range(loi + 1, t + 1):
                    if hl[u] > hi: hi = hl[u]; hii = u
                for u in range(hii + 1, t + 1):
                    if ll[u] < lo2: lo2 = ll[u]; lo2i = u
        lp[t] = lastp; pp[t] = prevp; li[t] = lasti; pi[t] = previ
        if d < 0: ep[t] = lo; ei[t] = loi
        elif d > 0: ep[t] = hi; ei[t] = hii
    return lp, pp, li, pi, piv, ep, ei


def profile(ltp, v, lo, hi, B=40):
    """한 구간의 거래량 분포(로그 가격 B칸, 대표가격 칸에 거래량을 넣고 양옆으로 살짝 번지게). -> (칸별 거래량, POC 로그가격)"""
    w = max(hi - lo, 1e-12)
    b = np.clip(((ltp - lo) / w * B).astype(np.int64), 0, B - 1)
    hst = np.bincount(b, weights=v, minlength=B).astype(float)
    sm = hst.copy(); sm[1:] += 0.5 * hst[:-1]; sm[:-1] += 0.5 * hst[1:]
    k = int(np.argmax(sm))
    return sm, lo + (k + 0.5) / B * w


def roll_poc(ltp, v, llo, lhi, W=120, B=40):
    """모든 봉에서 '직전 W봉(그 봉 포함)'의 POC 로그가격. profile() 과 같은 계산을 한꺼번에 한다."""
    n = len(ltp); out = np.full(n, np.nan)
    if n < W: return out
    lo = swv(llo, W).min(1); hi = swv(lhi, W).max(1); w = np.maximum(hi - lo, 1e-12)
    T = swv(ltp, W); V = swv(v, W); m = len(lo); CH = 4000
    for a in range(0, m, CH):
        e = min(m, a + CH)
        b = np.clip(((T[a:e] - lo[a:e, None]) / w[a:e, None] * B).astype(np.int64), 0, B - 1)
        b += (np.arange(e - a) * B)[:, None]
        hst = np.bincount(b.ravel(), weights=V[a:e].ravel(), minlength=(e - a) * B).reshape(e - a, B)
        sm = hst.copy(); sm[:, 1:] += 0.5 * hst[:, :-1]; sm[:, :-1] += 0.5 * hst[:, 1:]
        k = sm.argmax(1)
        out[W - 1 + a:W - 1 + e] = lo[a:e] + (k + 0.5) / B * w[a:e]
    return out


def rollreg(y, W):
    """모든 봉에서 직전 W봉(그 봉 포함)의 직선 회귀. -> (기울기, 절편[구간 첫 봉 기준], 잔차 표준편차, y 분산)"""
    n = len(y); x = np.arange(n, dtype=float)
    c1 = np.r_[0, np.cumsum(y)]; c2 = np.r_[0, np.cumsum(y * y)]; c3 = np.r_[0, np.cumsum(x * y)]
    sy = np.full(n, np.nan); syy = sy.copy(); sxy = sy.copy()
    if n >= W:
        i = np.arange(W - 1, n); t0 = i - W + 1
        sy[i] = c1[i + 1] - c1[t0]; syy[i] = c2[i + 1] - c2[t0]; sxy[i] = (c3[i + 1] - c3[t0]) - t0 * sy[i]
    sx = W * (W - 1) / 2; sxx = (W - 1) * W * (2 * W - 1) / 6; den = W * sxx - sx * sx
    slope = (W * sxy - sx * sy) / den; icpt = (sy - slope * sx) / W
    vy = np.maximum(syy / W - (sy / W) ** 2, 0); vx = sxx / W - (sx / W) ** 2
    rv = np.maximum(vy - slope ** 2 * vx, 1e-14)
    return slope, icpt, np.sqrt(rv), vy


def feats(d):
    """지표 계산. 돌려주는 값: dict(F[n×특징], B[n×지표 구간 번호], ok[쓸 수 있는 봉], 화면용 값들)"""
    o, h, l, c, v = d["o"], d["h"], d["l"], d["c"], d["v"]; n = len(c); S = pd.Series
    lc = np.log(c); r = np.zeros(n); r[1:] = np.diff(lc)
    s20 = S(r).rolling(20).std().to_numpy().copy(); s100 = S(r).rolling(100).std().to_numpy().copy()
    sig = np.maximum(np.sqrt((s20 ** 2 + s100 ** 2) / 2), 1e-4)
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = S(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy().copy(); atr[:14] = np.nan
    ma = {k: S(c).rolling(k).mean().to_numpy().copy() for k in (10, 20, 60, 200)}
    sd20 = np.full(len(c), np.nan)      # 창마다 직접 계산(누적 방식은 옛 가격이 아주 큰 종목에서 오차가 남)
    if len(c) >= 20: sd20[19:] = np.lib.stride_tricks.sliding_window_view(c, 20).std(1)
    f = {}
    with np.errstate(all="ignore"):
        for k in (10, 20, 60, 200): f[f"d{k}"] = np.log(c / ma[k]) / (sig * math.sqrt(k / 2))
        m20 = ma[20]; m60 = ma[60]
        f["s20"] = np.r_[np.full(5, np.nan), np.log(m20[5:] / m20[:-5])] / (sig * math.sqrt(5))
        f["s60"] = np.r_[np.full(10, np.nan), np.log(m60[10:] / m60[:-10])] / (sig * math.sqrt(10))
        dl = np.diff(c, prepend=c[0]); up = np.maximum(dl, 0); dn = np.maximum(-dl, 0)
        au = S(up).ewm(alpha=1 / 14, adjust=False).mean().to_numpy().copy(); ad = S(dn).ewm(alpha=1 / 14, adjust=False).mean().to_numpy().copy()
        rsi = 100 - 100 / (1 + au / np.maximum(ad, 1e-12)); rsi[:14] = np.nan
        f["rsi"] = (rsi - 50) / 15
        e12 = S(c).ewm(span=12, adjust=False).mean().to_numpy().copy(); e26 = S(c).ewm(span=26, adjust=False).mean().to_numpy().copy()
        macd = e12 - e26; sg = S(macd).ewm(span=9, adjust=False).mean().to_numpy().copy(); hist = macd - sg
        f["macdh"] = hist / atr; f["macd"] = macd / atr
        bbz = (c - m20) / np.maximum(sd20, 1e-12 * c); f["bbp"] = bbz
        lbw = np.log(np.maximum(sd20, 1e-12 * c) / m20)
        f["bbw"] = (lbw - S(lbw).rolling(250, min_periods=120).mean().to_numpy().copy()) / np.maximum(S(lbw).rolling(250, min_periods=120).std().to_numpy().copy(), 1e-6)
        vv = np.maximum(v, 0.0); v20p = S(vv).rolling(20).mean().shift(1).to_numpy().copy()
        v5 = S(vv).rolling(5).mean().to_numpy().copy(); v60 = S(vv).rolling(60).mean().to_numpy().copy()
        f["vol1"] = np.where((vv > 0) & (v20p > 0), np.log(np.maximum(vv, 1e-12) / np.maximum(v20p, 1e-12)), 0.0)
        f["volr"] = np.where((v5 > 0) & (v60 > 0), np.log(np.maximum(v5, 1e-12) / np.maximum(v60, 1e-12)), 0.0)
        lh = np.log(h); ll_ = np.log(l); ltp = np.log((h + l + c) / 3)
        poc = roll_poc(ltp, np.where(vv > 0, vv, 1e-9), ll_, lh)
        f["pocd"] = (lc - poc) / (sig * math.sqrt(30))
        hh = S(h).rolling(120).max().to_numpy().copy(); lw = S(l).rolling(120).min().to_numpy().copy()
        f["pos120"] = (c - lw) / np.maximum(hh - lw, 1e-12 * c) - 0.5
        lp, pp, li, pi, piv, ep, ei = zigzag(h, l, atr)
        leg = lp - ep                 # 시작점(마지막 확정 꼭짓점) - 끝점(그 뒤 지금까지의 극값). 양수면 내려온 구간, 음수면 올라온 구간
        retr = np.clip((c - ep) / np.where(leg == 0, np.nan, leg), 0.0, 1.5)      # 0 = 끝점, 1 = 시작점까지 되돌림
        f["retr"] = retr - 0.5; f["legdir"] = np.sign(leg)
        # 회귀 채널(로그 종가): 60봉(단기)과 250봉(장기)
        slope, icpt, rsd, vy = rollreg(lc, 60); W = 60
        f["chs"] = slope * W / (sig * math.sqrt(W))
        f["chp"] = np.clip((lc - (icpt + slope * (W - 1))) / rsd, -4, 4)
        f["chr2"] = np.clip(1 - rsd ** 2 / np.maximum(vy, 1e-14), 0, 1) - 0.5
        lslope, licpt, lrsd, _ = rollreg(lc, 250); W = 250
        f["lchs"] = lslope * W / (sig * math.sqrt(W))
        f["lchp"] = np.clip((lc - (licpt + lslope * (W - 1))) / lrsd, -4, 4)
        f["vreg"] = np.log(np.maximum(s20, 1e-6) / np.maximum(s100, 1e-6))
        f["dd252"] = np.log(c / S(h).rolling(252, min_periods=120).max().to_numpy().copy()) / (sig * math.sqrt(60))
        for k in PATH_K:
            f[f"p{k}"] = np.r_[np.full(k, np.nan), lc[k:] - lc[:-k]] / (sig * math.sqrt(k))
    F = np.empty((n, len(FEATS)), np.float32)
    with np.errstate(all="ignore"):
        for j, k in enumerate(FEATS):
            F[:, j] = np.clip((f[k] - CENTER.get(k, 0.0)) / SCALE[k], -4, 4)
    ok = np.isfinite(F).all(1); ok[:WARM] = False
    if d["brk"].any():                         # 끊긴 봉 뒤 60봉은 지표가 왜곡되므로 쓰지 않는다
        cb = np.cumsum(d["brk"]); ok &= (cb - np.r_[np.zeros(60, cb.dtype), cb[:-60]]) == 0
    # 지표별 구간 번호
    B = np.zeros((n, len(IND)), np.int8)
    for j, (k, nb) in enumerate(IND):
        if k == "rsi": B[:, j] = np.searchsorted([30, 40, 50, 60, 70], np.nan_to_num(rsi, nan=50))
        elif k == "bbp": B[:, j] = np.searchsorted([-2, -1, 0, 1, 2], np.nan_to_num(bbz))
        elif k == "fib": B[:, j] = np.searchsorted([0.236, 0.5, 0.786], np.nan_to_num(retr, nan=0.5)) + np.where(np.nan_to_num(leg) < 0, 4, 0)
        else: B[:, j] = np.searchsorted(ZEDGE, np.nan_to_num(F[:, FEATS.index(k)].astype(float)))
    return dict(F=F, B=B, ok=ok, sig=sig, atr=atr, ma=ma, sd20=sd20, rsi=rsi, macd=macd, sg=sg, hist=hist, poc=np.exp(poc),
                zz=(lp, pp, li, pi, piv, ep, ei), ch=(slope, icpt, rsd), lch=(lslope, licpt, lrsd), raw=f, retr=retr, leg=leg, hh=hh, lw=lw)


def simple_code(ft):
    """단순 비교용: 20선 위/아래(2) × RSI 40 미만/40~60/60 초과(3) = 6칸."""
    with np.errstate(all="ignore"):
        r = np.nan_to_num(ft["rsi"], nan=50.0)
        return ((np.nan_to_num(ft["raw"]["d20"]) > 0) * 3 + (r >= 40) + (r > 60)).astype(np.int8)


def labels(d, H):
    """H봉 뒤 수익률(끊김을 지나가면 NaN)."""
    c = d["c"]; n = len(c); ret = np.full(n, np.nan)
    if n > H:
        ret[:n - H] = c[H:] / c[:-H] - 1
        if d["brk"].any():
            cb = np.cumsum(d["brk"]); ret[:n - H][(cb[H:] - cb[:-H]) > 0] = np.nan
    return ret


def weight_vec(ws=1.0, wp=1.0, long=True):
    """거리 = ws×(지표 상태 차이 제곱 평균) + wp×(가격 경로 차이 제곱 평균). long=False 면 장기 채널 특징은 거리에 넣지 않는다."""
    act = np.array([long or k not in LONGF for k in STATE], float)
    return np.r_[act * math.sqrt(ws / act.sum()), np.full(len(SHAPE), math.sqrt(wp / len(SHAPE)))].astype(np.float32)


class Pool:
    """한 (그룹, 봉)의 모든 종목. 후보 봉은 '결과가 다 나온 시각(ready)' 순으로 정렬해 둔다.
    keep=False 면 메모리를 아끼려고 종목별 지표 표를 버린다(engine 용. 화면용 값은 그 종목만 다시 계산)."""
    def __init__(self, grp, iv, cut_ts=None, tks=None, keep=True):
        self.grp, self.iv = grp, iv; self.H = HZ[iv]; hm = self.H[-1]
        self.items = []; X = []; RDY = []; TS = []; CI = []; RI = []; RET = []; BB = []; S1 = []; SG = []; nvalid = 0; per = []
        for k, (tk, nm, tv) in enumerate(tks if tks is not None else groups()[(grp, iv)]):
            d = load(tk, iv)
            if cut_ts is not None:
                m = int(np.searchsorted(d["ts"], cut_ts, "right"))
                d = {a: (b[:m] if isinstance(b, np.ndarray) else b) for a, b in d.items()}
            d["name"] = nm; d["tv"] = tv; n = len(d["c"]); d["n"] = n
            ft = feats(d) if n >= MINBARS[iv] else None
            d["ret"] = [labels(d, H).astype(np.float32) for H in self.H]
            d["ft"] = None if ft is None else dict(ok=ft["ok"], rsi=ft["rsi"].astype(np.float32), ma20=ft["ma"][20].astype(np.float32), s1=simple_code(ft), F=ft["F"], B=ft["B"], sig=ft["sig"].astype(np.float32))
            if not keep:
                for a in ("o", "h", "l"): d[a] = d[a].astype(np.float32)
                d.pop("v", None)
            self.items.append(d)
            if ft is None or n <= hm:
                continue
            idx = np.arange(n - hm)
            idx = idx[ft["ok"][idx] & np.isfinite(d["ret"][2][idx]) & np.isfinite(d["ret"][0][idx]) & np.isfinite(d["ret"][1][idx])]
            nvalid += len(idx); per.append((k, idx, ft["sig"]))
        self.stride = max(STRIDE[iv], int(math.ceil(nvalid * 1.0 / MAXCAND)))
        for k, idx, sg in per:
            d = self.items[k]; ft = d["ft"]
            idx = idx[idx % self.stride == 0]
            # 지수·ETF 묶음에는 한국 지수와 미국 종목이 섞여 있다. 같은 날짜의 미국 종가는 한국 장이 끝난 뒤에 나오므로 미국 쪽 후보의 준비 시각을 하루 늦춘다
            lag = 86400 if (iv == "1d" and grp == "지수·ETF" and not is_kr(d["tk"])) else 0
            X.append(ft["F"][idx]); RDY.append(d["ts"][idx + hm] + lag); TS.append(d["ts"][idx]); CI.append(np.full(len(idx), k, np.int32)); RI.append(idx.astype(np.int32))
            RET.append(np.stack([d["ret"][j][idx] for j in range(3)], 1)); BB.append(ft["B"][idx]); S1.append(ft["s1"][idx]); SG.append(sg[idx].astype(np.float32))
            if not keep: ft.pop("F"); ft.pop("B"); ft.pop("ok"); ft.pop("s1")
        if not X:
            X = [np.zeros((0, len(FEATS)), np.float32)]; RDY = [np.zeros(0, np.int64)]; TS = [np.zeros(0, np.int64)]; SG = [np.zeros(0, np.float32)]
            CI = [np.zeros(0, np.int32)]; RI = [np.zeros(0, np.int32)]; RET = [np.zeros((0, 3), np.float32)]; BB = [np.zeros((0, len(IND)), np.int8)]; S1 = [np.zeros(0, np.int8)]
        o = np.argsort(np.concatenate(RDY), kind="stable")
        self.X = np.concatenate(X)[o]; self.rdy = np.concatenate(RDY)[o]; self.ts = np.concatenate(TS)[o]; self.sg = np.concatenate(SG)[o]
        self.ci = np.concatenate(CI)[o]; self.ri = np.concatenate(RI)[o]; self.ret = np.concatenate(RET)[o].astype(np.float32); self.B = np.concatenate(BB)[o]; self.s1 = np.concatenate(S1)[o]
        self.up = (self.ret > 0)
        self.bucket = (self.ts // BUCKET[iv]).astype(np.int64)

    def knn(self, Q, npref, wv, K=KNN, chunk=96):
        """Q의 각 줄마다 후보 앞쪽 npref개 안에서 가장 가까운 K개. -> (번호[-1은 없음], 거리제곱)"""
        Xw = self.X * wv; x2 = (Xw * Xw).sum(1); Qw = (Q * wv).astype(np.float32); q2 = (Qw * Qw).sum(1)
        m = len(Q); I = np.full((m, K), -1, np.int64); D = np.full((m, K), np.inf, np.float32)
        for a in range(0, m, chunk):
            e = min(m, a + chunk); pmax = int(npref[a:e].max())
            if pmax < 1: continue
            G = Qw[a:e] @ Xw[:pmax].T; G *= -2; G += x2[:pmax]
            for i in range(e - a):
                if npref[a + i] < pmax: G[i, npref[a + i]:] = np.inf
            k = min(K, pmax)
            part = np.argpartition(G, k - 1, axis=1)[:, :k] if k < pmax else np.tile(np.arange(pmax), (e - a, 1))
            dd = np.take_along_axis(G, part, 1); od = np.argsort(dd, 1)
            I[a:e, :k] = np.take_along_axis(part, od, 1); D[a:e, :k] = np.take_along_axis(dd, od, 1) + q2[a:e, None]
        bad = ~np.isfinite(D); I[bad] = -1
        return I, np.where(bad, np.inf, np.maximum(D, 0))


def cluster_weights(bucket_rows, valid):
    """한 줄(질의)마다 같은 시기(bucket)에 몰린 이웃을 하나로 세도록 가중치를 준다. -> (가중치[합=1], 실질 표본 수)"""
    m, K = bucket_rows.shape
    b = np.where(valid, bucket_rows, -10**12 - np.arange(K)[None, :])      # 빈 칸은 서로 다른 값으로
    o = np.argsort(b, 1, kind="stable"); sb = np.take_along_axis(b, o, 1)
    st = np.ones((m, K), bool); st[:, 1:] = sb[:, 1:] != sb[:, :-1]
    rid = np.cumsum(st, 1) - 1
    cnt = np.bincount((np.arange(m)[:, None] * K + rid).ravel(), minlength=m * K).reshape(m, K)
    ws = 1.0 / np.take_along_axis(cnt, rid, 1)
    w = np.empty((m, K)); np.put_along_axis(w, o, ws, 1)
    w = np.where(valid, w, 0.0); neff = w.sum(1)
    return w / np.maximum(neff, 1e-9)[:, None], neff


def sig5(x, n=5):
    if x is None: return None
    x = float(x)
    if x != x or x in (math.inf, -math.inf): return None
    return float(f"{x:.{n}g}")


def wq_rows(x, w, qs):
    """줄마다 가중 분위수. x, w: (줄, K). -> (줄, len(qs))"""
    o = np.argsort(x, 1); xs = np.take_along_axis(x, o, 1); ws = np.take_along_axis(w, o, 1)
    cw = np.cumsum(ws, 1) - 0.5 * ws; cw /= np.maximum(ws.sum(1, keepdims=True), 1e-12)
    out = np.zeros((len(x), len(qs))); K = x.shape[1]; r = np.arange(len(x))
    for a, q in enumerate(qs):
        k = np.clip((cw < q).sum(1), 1, K - 1)
        x0 = xs[r, k - 1]; x1 = xs[r, k]; c0 = cw[r, k - 1]; c1 = cw[r, k]
        f = np.clip((q - c0) / np.maximum(c1 - c0, 1e-12), 0, 1); out[:, a] = x0 + f * (x1 - x0)
    return out


def tilt(w, up, p):
    """가중치 w 를 '오른 사례'의 무게 합이 p, '내린 사례'의 무게 합이 1-p 가 되게 고친다. w: (..., K), up: 같은 모양 bool, p: 스칼라나 (줄,)"""
    w = np.asarray(w, float); pu = (w * up).sum(-1, keepdims=True); tot = w.sum(-1, keepdims=True)
    pu = pu / np.maximum(tot, 1e-12); p = np.clip(np.asarray(p, float), 0.0, 1.0)[..., None] if np.ndim(p) else float(p)
    with np.errstate(all="ignore"):
        fu = np.where(pu > 1e-9, p / np.maximum(pu, 1e-9), 0.0); fd = np.where(pu < 1 - 1e-9, (1 - p) / np.maximum(1 - pu, 1e-9), 0.0)
    out = w * np.where(up, fu, fd)
    bad = out.sum(-1, keepdims=True) <= 0
    return np.where(bad, w, out)
