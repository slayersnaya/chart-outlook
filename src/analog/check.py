"""완성 전 검사: 엔진 코드를 쓰지 않고 원본 시세만으로 화면 숫자를 다시 계산해 비교한다.
사용: python check.py [result.json]   하나라도 틀리면 종료 코드 1 -> build.py 를 돌리지 않는다."""
import sys, json, collections, functools
import numpy as np, pandas as pd
from pathlib import Path
D = Path(__file__).resolve().parent; R = D.parents[1] / "data" / "analog"
d = json.loads((D / (sys.argv[1] if len(sys.argv) > 1 else "result.json")).read_text("utf-8"))
E = collections.defaultdict(list); cnt = collections.Counter()
@functools.lru_cache(None)
def raw(tk, iv):
    x = pd.read_pickle(R / f"{tk.replace(chr(94), chr(95))}_{iv}.pkl"); m = 10 if iv == "1d" else 16
    if iv == "1d" and not (tk.endswith("USDT") or tk.startswith("KRW-")):      # 거래 없이 채워진 날(거래량 0, 고가 = 저가, 종가 = 전날 종가)은 실제 거래일이 아니라 뺀다
        x = x[~((x["v"].fillna(0) <= 0) & (x["h"] == x["l"]) & (x["c"] == x["c"].shift(1)))]
    return x, {str(t)[:m]: i for i, t in enumerate(x.index)}
def near(a, b, tol): return a is not None and abs(a - b) <= max(abs(b) * tol, 1e-9)
for c in d["charts"]:
    I = c["id"]; q = c["cur"]; x, K = raw(c["tk"], c["iv"]); t = q["t"][-1]
    if t not in K: E["마지막 봉이 원본에 없음"].append(I); continue
    s = x.iloc[:K[t] + 1]; C = s["c"]; e = lambda v, k: v.ewm(span=k, adjust=False).mean(); g = C.diff()
    rs = g.clip(lower=0).ewm(alpha=1/14, adjust=False).mean().iloc[-1] / max((-g.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean().iloc[-1], 1e-300)
    m = e(C, 12) - e(C, 26); b = C.tail(20); my = dict(c=C.iloc[-1], ma10=C.tail(10).mean(), ma20=b.mean(), ma60=C.tail(60).mean(), bbu=b.mean() + 2 * b.std(ddof=0), bbl=b.mean() - 2 * b.std(ddof=0), rsi=100 - 100 / (1 + rs))
    if len(C) >= 200: my["ma200"] = C.tail(200).mean()
    for k, v in my.items():
        cnt["지표"] += 1
        if not near(q[k][-1], v, 3e-3): E[f"지표 {k}"].append(I)
    if abs(q["macd"][-1] - m.iloc[-1]) > max(abs(m.iloc[-1]) * .01, C.iloc[-1] * 1e-5): E["지표 macd"].append(I)
    for p in c["pred"]:
        h = p["h"]; cnt["예측"] += 1; W = f"{I} {h}"
        if abs(p["up"] + p["dn"] - 1) > 2e-3: E["상승+하락이 100%가 아님"].append(W)
        if (p["up"] - .5) * p["q50"] < 0 and abs(p["up"] - .5) > .005 and abs(p["q50"]) > .001: E["상승 확률과 가운데 예상이 반대"].append(W)
        if not p["q10"] <= p["q25"] <= p["q50"] <= p["q75"] <= p["q90"]: E["예상 범위 순서"].append(W)
        r = (C.shift(-h) / C - 1).dropna(); n = max(len(r) / h, 1)
        if abs((r > 0).mean() - p["base"]) > 3 * (.25 / n) ** .5 + .03: E["평소 비율이 원본과 다름"].append(W)
    for a in c["analogs"]:
        y, Q = raw(a["tk"], c["iv"]); i = Q.get(a["date"])
        if i is None: E["닮은 과거 날짜가 원본에 없음"].append(f"{I} {a['tk']} {a['date']}"); continue
        for h, v in a["ret"].items():
            if v is None: continue
            cnt["닮은 과거 수익률"] += 1; j = i + int(h)
            if j >= len(y) or abs(y["c"].iloc[j] / y["c"].iloc[i] - 1 - v) > 2e-3: E["닮은 과거 수익률"].append(f"{I} {a['tk']} {a['date']} {h}")
    L = c["levels"]
    def wild(S):
        pc = S["c"].shift(1).fillna(S["c"]); return pd.concat([S["h"] - S["l"], (S["h"] - pc).abs(), (S["l"] - pc).abs()], axis=1).max(axis=1).ewm(alpha=1/14, adjust=False).mean().to_numpy()
    def chk_lines(lines, H, lo, cl, at, tag, atlog=None):
        """닿은 점이 정말 꺾인 고점·저점이고 선에 닿았는지, 깨진 봉이 정말 처음 깨진 봉인지, 안 깨졌다는 선이 정말 안 깨졌는지."""
        pass
        n = len(cl)
        for l in lines:
            cnt["추세선"] += 1; top = l["kind"] == "고점선"; A = H if top else lo; sg = 1 if top else -1; T = l.get("touch") or []
            lg = bool(l.get("log")); F = np.log if lg else (lambda v: v)      # 장기 선은 로그 직선. 그때는 가격·ATR 도 로그로 견준다
            g = (F(l["p1"]) - F(l["p0"])) / (l["i1"] - l["i0"]); z = lambda i: F(l["p0"]) + g * (i - l["i0"])
            A = F(A); cl_ = F(cl); at_ = atlog if lg else at
            if l.get("tent"):      # 잠정 선: 두 점만 이은 선. 닿은 점 2개, 안 깨졌는지만 본다
                if len(T) != 2 or l.get("brk"): E[f"{tag} 잠정 선 형식"].append(I); continue
            elif len(T) < 3 or l.get("n") != len(T): E[f"{tag} 닿은 횟수가 3 미만이거나 기록과 다름"].append(I); continue
            for i in T:
                if i < 0 or i > n - 4: E[f"{tag} 닿은 점이 확정된 자리가 아님"].append(I); break
                if abs(A[i] - z(i)) > .5 * at_[i]: E[f"{tag} 닿은 점이 선에서 멂"].append(I); break
                if (A[i] - A[max(i-3,0):i+4].max() if top else A[max(i-3,0):i+4].min() - A[i]) < -1e-9 * abs(A[i]): E[f"{tag} 닿은 점이 꺾인 점이 아님"].append(I); break
            if any(b - a < 5 for a, b in zip(T, T[1:])): E[f"{tag} 붙은 봉을 따로 셈"].append(I)
            xs = np.arange(max(T[0], 20) + 1, l["brk"]["i"] if l.get("brk") else n)
            if len(xs) and ((A[xs] - z(xs)) * sg > 1.7 * at_[xs]).any(): E[f"{tag} 꼬리가 선을 크게 뚫음"].append(I)
            x = np.arange(max(T[0], 20) + 1, n); out = (cl_[x] - z(x)) * sg > .45 * at_[x]      # 표시 기준(0.25)보다 넉넉하게: 여기 걸리면 분명히 깨진 것
            first = int(x[out.argmax()]) if out.any() else None
            if l.get("brk"):
                b = l["brk"]["i"]
                if b >= 20 and not (cl_[b] - z(b)) * sg > .1 * at_[b]: E[f"{tag} 깨졌다는 봉에서 종가가 선을 넘지 않음"].append(I)
                if first is not None and first < b - 0: E[f"{tag} 기록보다 먼저 깨진 봉이 있음"].append(I)
            elif first is not None: E[f"{tag} 안 깨졌다는 선을 종가가 넘음"].append(I)
            if not l.get("brk") and not near(l["now"], float(np.exp(z(n - 1)) if lg else z(n - 1)), 2e-3): E[f"{tag} 선의 오늘 값"].append(I)
    H = np.array(q["h"], float); lo = np.array(q["l"], float); cl = np.array(q["c"], float)
    chk_lines([l for l in L.get("lines", []) if l["kind"] in ("고점선", "저점선")], H, lo, cl, wild(s)[-len(cl):], "선")
    G = L.get("long")
    if G:
        # 묶은 봉을 원본에서 직접 다시 만들어 비교
        big = G["iv"]; coin = c["group"] == "코인"; rule = ("W-SUN" if coin else "W-FRI") if big == "1w" else "1D" if big == "1d" else "4h"
        r = s[["o", "h", "l", "c"]].resample(rule, label="right", closed="right" if big == "1w" else "left").agg(dict(o="first", h="max", l="min", c="last")).dropna(); atL = wild(r)[-len(G["t"]):]; atG = wild(np.log(r))[-len(G["t"]):]; r = r.tail(len(G["t"]))
        cnt["장기 봉"] += 1
        if len(r) != len(G["t"]) or not all(near(a, b, 2e-3) for k in "ohlc" for a, b in zip(G[k][-20:], r[k].values[-20:])): E["장기 봉이 원본과 다름"].append(I)
        else:
            chk_lines(G["lines"], np.array(G["h"], float), np.array(G["l"], float), np.array(G["c"], float), atL, "장기 선", atG)
            for l in G["lines"]:
                if not l.get("brk") and abs(np.log(l["now"] / G["c"][-1])) > 4.3 * atG[-1]: E["장기 선이 현재가에서 너무 멂"].append(I)
    if L.get("fibFrom"):
        cnt["피보나치"] += 1; a, b = L["fibFrom"], L["fibTo"]; w0 = len(H) - L["fibWin"]; hi = H[w0:].max(); lw = lo[w0:].min()
        if not (a["i"] < b["i"]): E["피보나치 시작·끝 순서"].append(I)
        elif not ({round(a["p"] / hi, 3), round(b["p"] / lw, 3)} == {1.0} or {round(a["p"] / lw, 3), round(b["p"] / hi, 3)} == {1.0}): E["피보나치가 최근 구간의 최고·최저가 아님"].append(I)
        elif not (near((H if a["p"] > b["p"] else lo)[a["i"]], a["p"], 2e-3) and near((lo if a["p"] > b["p"] else H)[b["i"]], b["p"], 2e-3)): E["피보나치 점의 위치가 값과 다름"].append(I)
    PL = c.get("plan")
    if PL:
        for k in ("pull", "brk"):
            p = PL.get(k)
            if not p: continue
            if p.get("entry") is None:      # 해당 없음(예: 돌파할 저항이 너무 멂): 까닭 문장이 있어야 한다
                cnt["계획 해당 없음"] += 1
                if not p.get("basis"): E["계획: 해당 없음인데 까닭이 없음"].append(f"{I} {k}")
                continue
            cnt["매매 계획"] += 1; st = p.get("stat") or {}
            if not (p["stop"] < p["entry"] < p["t1"]) or (p.get("t2") is not None and p["t2"] <= p["t1"]): E["계획: 손절 < 진입 < 목표 순서"].append(f"{I} {k}")
            elif abs((p["t1"] - p["entry"]) / (p["entry"] - p["stop"]) - p["rr"]) > .02 * max(p["rr"], 1): E["계획: 손익비가 가격과 안 맞음"].append(f"{I} {k}")
            if k == "pull" and p["entry"] > c["last"] * 1.0005: E["계획: 눌림 진입가가 현재가보다 위"].append(I)
            if k == "brk" and p["entry"] < c["last"] * .9995: E["계획: 돌파 진입가가 현재가보다 아래"].append(I)
            if k == "brk" and PL.get("atr") and p["entry"] > c["last"] + 3.01 * PL["atr"]: E["계획: 돌파 진입가가 현재가에서 3 ATR 넘게 멂"].append(I)
            if st.get("fill") and abs(st["win"] + st["lose"] + st["open"] - 1) > .01: E["계획: 비율 합이 100%가 아님"].append(f"{I} {k}")
            if st.get("fill") and not (0 <= st["win"] <= 1 and -1 < st["ev"] < 3): E["계획: 비율 범위"].append(f"{I} {k}")
            fl = " ".join((p.get("flags") or []) + (p.get("perf") or []))
            if p["rr"] < 1.5 and "손익비" not in fl: E["계획: 손익비 낮은데 경고 없음"].append(f"{I} {k}")
            if p["rr"] > 4 and "너무 멂" not in fl: E["계획: 목표가 너무 먼데 경고 없음"].append(f"{I} {k}")
            if p["risk_pct"] > .10 and "손절 폭" not in fl: E["계획: 손절 폭 큰데 경고 없음"].append(f"{I} {k}")
            if st.get("ev") is not None and st["ev"] < 0 and "마이너스" not in fl: E["계획: 과거 성적 마이너스인데 경고 없음"].append(f"{I} {k}")
            if PL.get("cap") is not None and p["t1"] > c["last"] * (1 + PL["cap"]) * 1.001 and "예상 범위" not in fl: E["계획: 목표가가 예상 범위 밖인데 경고 없음"].append(f"{I} {k}")
print("검사한 차트", len(d["charts"]), dict(cnt))
for k, v in E.items(): print("틀림 ·", k, len(v), "건:", v[:8])
print("통과" if not E else "불합격"); sys.exit(bool(E))
