"""지금 차트와 닮은 과거를 찾아 기간별 상승/하락 확률과 이유를 계산한다.
  python engine.py                 -> result.json (universe.json 의 모든 차트)
  python engine.py --sample        -> result_sample.json (4개만)
  python engine.py --one RIVN --iv 1d --group 미국 --name 리비안 --tv NASDAQ:RIVN --out one.json
확률을 평소 값 쪽으로 당기는 상수는 validate.py 가 만든 valid.json 에서 읽는다. 주문·봇과는 아무 관계가 없다."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_k, "1")
import sys, json, math, time, argparse
import numpy as np, pandas as pd
from pathlib import Path
import core, chan, plan
import zlib
from core import HZ, BUCKET, IND, FEATS, STATE, SHAPE, sig5

HERE = Path(__file__).resolve().parent
NBASE = 600; NOWN = 300      # 계획 빈도의 비교 기준: 같은 그룹 무작위 과거 수, 이 종목 자체 과거 수(고르게 뽑음)
NSHOW = 160; PRE = 30; NANA = 5; NREP = 100      # PRE: 닮은 사례 그림에서 그날 앞에 보여 주는 봉 수(파일 크기 때문에 60 -> 30)
FALLBACK = dict(a=0.0, k=0.0, ok=False)        # 검증 안 된 칸: 평소 확률 그대로
NOVOL_SKIP = ("vol1", "pocd")                  # 거래량이 없는 지수에서는 빼는 근거


def load_valid():
    p = HERE / "valid.json"
    if p.exists(): return json.loads(p.read_text(encoding="utf8"))
    return dict(rows=[], calib=[], note=["아직 검증(validate.py)을 돌리지 않은 임시 결과입니다. 확률은 평소 값(기저율)만 보여 줍니다."], const={}, m=1000, wv=[1.0, 1.0], K=core.KNN)


def wq(x, w, qs):
    """가중 분위수."""
    o = np.argsort(x); x = x[o]; cw = np.cumsum(w[o]); cw = (cw - 0.5 * w[o]) / cw[-1]
    return np.interp(qs, cw, x)


def U(iv): return "일" if iv == "1d" else "봉"


def hlabel(iv, H, coin=False):
    if iv == "1d": return f"{H}일 뒤" if coin else f"{H}거래일 뒤"
    mins = {"4h": 240, "1h": 60, "15m": 15}.get(iv, 60) * H
    return f"{H}봉({mins // 60}시간) 뒤" if mins % 60 == 0 else f"{H}봉({mins}분) 뒤"


def fmt_p(x):
    a = abs(x)
    return f"{x:,.0f}" if a >= 1000 else f"{x:.2f}" if a >= 10 else f"{x:.3f}" if a >= 1 else f"{x:.4g}"


def describe(key, d, ft, t, iv):
    """지표 하나의 지금 상태를 (이름, 값, 짧은 문장)으로."""
    c = d["c"][t]; u = U(iv); sg = lambda x: "위" if x >= 0 else "아래"
    if key in ("d20", "d60", "d200"):
        k = int(key[1:]); p = (c / ft["ma"][k][t] - 1) * 100
        return f"{k}{u}선과의 거리" + ("(장기선)" if k == 200 else ""), f"{p:+.1f}%", f"{k}{u}선보다 {abs(p):.1f}% {sg(p)}에 있습니다."
    if key == "s20":
        m = ft["ma"][20]; p = (m[t] / m[t - 5] - 1) * 100
        return f"20{u}선 기울기", f"{p:+.1f}%", f"20{u}선이 최근 5{u} 동안 {abs(p):.1f}% {'올랐' if p >= 0 else '내렸'}습니다."
    if key == "rsi":
        r = ft["rsi"][t]; w = "과열권" if r >= 70 else "침체권" if r <= 30 else "중간 위쪽" if r >= 50 else "중간 아래쪽"
        return "RSI(14)", f"{r:.0f}", f"RSI 값이 {r:.0f}({w})입니다."
    if key == "macdh":
        h = ft["hist"][t]; h0 = ft["hist"][t - 1]
        return "MACD", ("신호선 위" if h >= 0 else "신호선 아래"), f"MACD가 신호선 {sg(h)}에 있고 간격이 {'벌어지는' if abs(h) > abs(h0) else '좁혀지는'} 중입니다."
    if key == "bbp":
        z = ft["raw"]["bbp"][t]; pb = (z + 2) / 4 * 100
        w = "상단 밖" if z > 2 else "하단 밖" if z < -2 else "위쪽 절반" if z >= 0 else "아래쪽 절반"
        return "볼린저 밴드 위치", f"{pb:.0f}%", f"볼린저 밴드의 {w}에 있습니다."
    if key == "bbw":
        z = ft["raw"]["bbw"][t]; w = "많이 좁음" if z < -1.5 else "좁은 편" if z < -0.5 else "많이 넓음" if z > 1.5 else "넓은 편" if z > 0.5 else "평소 수준"
        return "볼린저 밴드 폭", w, f"볼린저 밴드 폭이 평소와 견주어 '{w}'입니다."
    if key == "vol1":
        r = math.exp(ft["raw"]["vol1"][t])
        return "거래량", f"{r:.1f}배", f"거래량이 직전 20{u} 평균의 {r:.1f}배입니다."
    if key == "pocd":
        poc = ft["poc"][t]; p = (c / poc - 1) * 100
        return "거래가 가장 많았던 가격과의 거리", f"{p:+.1f}%", f"최근 120{u} 매물대 중심({fmt_p(poc)})보다 {abs(p):.1f}% {sg(p)}에 있습니다."
    if key == "fib":
        lp, ep = ft["zz"][0][t], ft["zz"][5][t]
        if not (lp == lp and ep == ep) or lp == ep: return "최근 작은 파동의 되돌림", "-", "확정된 꼭짓점이 아직 없습니다."
        r = (c - ep) / (lp - ep) * 100; dn = lp > ep
        w = f"고점 {fmt_p(lp)}에서 저점 {fmt_p(ep)}까지 내린 폭" if dn else f"저점 {fmt_p(lp)}에서 고점 {fmt_p(ep)}까지 오른 폭"
        return "최근 작은 파동의 되돌림", f"{r:.0f}%", f"가장 최근 작은 파동({w})의 {r:.0f}%를 되돌린 자리입니다. 차트에 그린 큰 파동 피보나치와는 다른 구간입니다."
    if key == "chp":
        z = ft["raw"]["chp"][t]; w = "위쪽 끝" if z > 1.5 else "위쪽" if z > 0.5 else "아래쪽 끝" if z < -1.5 else "아래쪽" if z < -0.5 else "가운데"
        return f"60{u} 평균 흐름 띠 안 위치", w, f"최근 60{u} 평균 흐름 띠(가운데 추세선 ± 흩어진 폭)의 {w}에 있습니다. 닿은 점으로 그은 선과는 다른 계산입니다."
    if key == "chs":
        p = (math.exp(ft["ch"][0][t] * 60) - 1) * 100
        return f"60{u} 평균 흐름의 방향", f"{p:+.1f}%", f"최근 60{u} 동안 평균 흐름(가운데 추세선)이 {abs(p):.1f}% {'올랐' if p >= 0 else '내렸'}습니다."
    if key == "lchp":
        z = ft["raw"]["lchp"][t]; w = "위쪽 끝" if z > 1.5 else "위쪽" if z > 0.5 else "아래쪽 끝" if z < -1.5 else "아래쪽" if z < -0.5 else "가운데"
        p = (math.exp(ft["lch"][0][t] * 250) - 1) * 100
        return f"250{u} 평균 흐름 띠 안 위치", w, f"최근 250{u} 평균 흐름 띠({'오르는' if p >= 0 else '내리는'} 방향, {p:+.0f}%)의 {w}에 있습니다."
    if key == "p5":
        p = (c / d["c"][t - 5] - 1) * 100
        return f"최근 5{u} 움직임", f"{p:+.1f}%", f"최근 5{u} 동안 {abs(p):.1f}% {'올랐' if p >= 0 else '내렸'}습니다."
    raise KeyError(key)


def book(key, d, ft, t):
    """교과서에서 흔히 말하는 해석(+1 상승 쪽, -1 하락 쪽, 0 중립). 미리 정한 규칙이고 자료로 고르지 않았다."""
    c = d["c"][t]; s = lambda x: 1 if x > 0 else -1 if x < 0 else 0
    if key in ("d20", "d60", "d200"): return s(c - ft["ma"][int(key[1:])][t])
    if key == "s20": return s(ft["ma"][20][t] - ft["ma"][20][t - 5])
    if key == "rsi": return -1 if ft["rsi"][t] >= 70 else 1 if ft["rsi"][t] <= 30 else 0
    if key == "macdh": return s(ft["hist"][t])
    if key == "bbp": z = ft["raw"]["bbp"][t]; return -1 if z > 2 else 1 if z < -2 else 0
    if key == "vol1": return s(c - d["c"][t - 1]) if ft["raw"]["vol1"][t] > math.log(1.5) else 0
    if key == "pocd": return s(c - ft["poc"][t])
    if key == "fib":          # 얕은 되돌림(38.2% 미만)은 원래 방향 지속, 깊은 되돌림(61.8% 초과)은 방향 전환으로 보는 흔한 해석
        lp, ep = ft["zz"][0][t], ft["zz"][5][t]
        if not (lp == lp and ep == ep) or lp == ep: return 0
        r = (c - ep) / (lp - ep); dn = lp > ep
        return (-1 if dn else 1) if r < 0.382 else (1 if dn else -1) if r > 0.618 else 0
    if key == "chp": z = ft["raw"]["chp"][t]; return -1 if z > 1.5 else 1 if z < -1.5 else 0
    if key == "chs": return s(ft["ch"][0][t])
    if key == "lchp": z = ft["raw"]["lchp"][t]; return -1 if z > 1.5 else 1 if z < -1.5 else 0
    return 0


def bin_stats(pool, N, mk):
    """같은 상태였던 봉들의 상승 비율과, 같은 시기 묶음을 하나로 본 오차. -> (비율[3], 사례 수, 묶음 수, 표준오차[3])"""
    if not hasattr(pool, "_bidx"):
        u, inv = np.unique(pool.bucket, return_inverse=True); pool._bidx = inv; pool._nb = len(u)
    bi = pool._bidx[:N][mk]; n = len(bi)
    if n < 50: return None
    nb = np.bincount(bi, minlength=pool._nb); up = pool.up[:N][mk]; p = up.mean(0); se = np.zeros(3)
    for j in range(3):
        ub = np.bincount(bi, weights=up[:, j], minlength=pool._nb); se[j] = math.sqrt(((ub - p[j] * nb) ** 2).sum()) / n
    return p, n, int((nb > 0).sum()), se


WHY = [("rsi", "RSI"), ("d20", "20선 거리"), ("d200", "장기선 거리"), ("bbp", "볼린저 위치"), ("macdh", "MACD"),
       ("vol1", "거래량"), ("pocd", "매물대 거리"), ("chs", "추세 기울기"), ("retr", "되돌림 위치"), ("bbw", "밴드 폭")]


FIBMIN = 5


def levels(d, ft, n0, novol):
    """화면에 그릴 수준(매물대·피보나치·선). 인덱스는 cur 배열 기준(n0 = cur 첫 봉의 원래 번호)."""
    n = len(d["c"]); t = n - 1; a = max(0, n - 120)
    out = dict(poc=None, vah=None, val=None, profile=[], fib=[], fibFrom=None, fibTo=None, lines=[])
    if not novol:
        h, l, c, v = d["h"][a:], d["l"][a:], d["c"][a:], d["v"][a:]
        lo, hi = math.log(l.min()), math.log(h.max())
        sm, poc = core.profile(np.log((h + l + c) / 3), np.where(v > 0, v, 1e-9), lo, hi)
        B = len(sm); k = int(np.argmax(sm)); tot = sm.sum(); a0 = a1 = k; acc = sm[k]
        while acc < 0.7 * tot and (a0 > 0 or a1 < B - 1):
            up = sm[a1 + 1] if a1 < B - 1 else -1; dn = sm[a0 - 1] if a0 > 0 else -1
            if up >= dn: a1 += 1; acc += up
            else: a0 -= 1; acc += dn
        px = lambda b: math.exp(lo + b / B * (hi - lo))
        out["vahEdge"] = bool(a1 == B - 1); out["valEdge"] = bool(a0 == 0)      # 70% 구간이 맨 끝까지 퍼져 구간 최고·최저와 같은 값이면 따로 의미가 없다
        out.update(poc=sig5(math.exp(poc), 5), vah=sig5(px(a1 + 1), 5), val=sig5(px(a0), 5), profile=[[sig5(px(b + 0.5), 5), sig5(sm[b] / sm.max(), 3)] for b in range(B)])
    # 피보나치: 최근 120봉의 가장 높은 고가와 가장 낮은 저가를 잇는 큰 파동. 먼저 나온 쪽이 시작, 나중 쪽이 끝(되돌림은 끝에서부터 잰다)
    fa = max(a, n0); hh = d["h"][fa:]; ll = d["l"][fa:]
    iH = fa + int(len(hh) - 1 - np.argmax(hh[::-1])); iL = fa + int(len(ll) - 1 - np.argmin(ll[::-1]))
    if iH != iL and d["h"][iH] > d["l"][iL]:
        (i0, p0), (i1, p1) = sorted([(iH, float(d["h"][iH])), (iL, float(d["l"][iL]))])
        out["fibFrom"] = dict(i=int(i0 - n0), p=sig5(p0, 6)); out["fibTo"] = dict(i=int(i1 - n0), p=sig5(p1, 6)); out["fibOpen"] = bool(t - i1 <= 3); out["fibWin"] = int(n - fa)
        if abs(iH - iL) < FIBMIN: out["fibShort"] = int(abs(iH - iL))      # 급등락 한 번으로 만들어진 짧은 구간
        at_ = ft["atr"]; wk = []      # 끝점 봉의 꼬리가 평균 변동폭의 2배를 넘으면 '꼬리 기준'이라고 알린다
        if at_[iH] == at_[iH] and d["h"][iH] - max(d["o"][iH], d["c"][iH]) > 2 * at_[iH]: wk.append("최고가")
        if at_[iL] == at_[iL] and min(d["o"][iL], d["c"][iL]) - d["l"][iL] > 2 * at_[iL]: wk.append("최저가")
        if wk: out["fibWick"] = wk
        out["fib"] = [dict(r=r, p=sig5(p1 + r * (p0 - p1), 6)) for r in (0, 0.236, 0.382, 0.5, 0.618, 0.786, 1)]
    slope, icpt, rsd = ft["ch"]; out["reg"] = []
    if slope[t] == slope[t]:          # 60봉 회귀 채널(계산에 쓰는 것. 화면에서는 기본으로 그리지 않음)
        i0 = max(t - 59 - n0, 0); y0 = icpt[t] + slope[t] * (i0 + n0 - (t - 59)); y1 = icpt[t] + slope[t] * 59
        for kind, s in (("채널상단", 2), ("채널하단", -2)):
            out["reg"].append(dict(kind=kind, i0=int(i0), p0=sig5(math.exp(y0 + s * rsd[t]), 6), i1=int(t - n0), p1=sig5(math.exp(y1 + s * rsd[t]), 6)))
    # 세 번 이상 닿은 고점선·저점선과 장기 보기(표시용, chan.py. 확률 계산에는 쓰지 않음)
    a = chan.analyze(d["h"], d["l"], d["c"], d["v"])
    for z in a["lines"]:
        z["i0"] -= n0; z["i1"] -= n0; z["touch"] = [i - n0 for i in z["touch"]]
        if z["brk"]:
            for ky in ("i", "ret", "fail"):
                if z["brk"].get(ky) is not None: z["brk"][ky] -= n0
    out["lines"] = r6(a["lines"]); out["shape"] = a["shape"]; out["chan"] = r6(a["now"])
    out["swing"] = {k_: [[int(i - n0), sig5(p_, 6)] for i, p_ in v_] for k_, v_ in (a.get("swing") or {}).items()}
    out["long"] = r6(chan.long_view(d["ts"], d["o"], d["h"], d["l"], d["c"], d["v"], d["iv"], core.is_coin(d["tk"]), n - n0)) if d["iv"] in chan.LONG else None
    if out["long"]:
        for ky in "ohlc": out["long"][ky] = [sig5(x, 5) for x in out["long"][ky]]
    return out


def r6(x):
    """안에 든 소수를 유효숫자 6자리로."""
    if isinstance(x, dict): return {k: r6(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [r6(v) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (float, np.floating)): return sig5(x, 6)
    if isinstance(x, np.integer): return int(x)
    return x


def hname(tk, nm):
    """화면에 보일 종목 이름: 한글 이름이 있으면 그것, 없으면 기호를 앞에."""
    return nm if any("가" <= ch <= "힣" for ch in nm) or tk in nm else f"{tk} {nm}"


def tfmt(ts, iv):
    s = pd.to_datetime(ts, unit="s")
    return s.strftime("%Y-%m-%d") if iv == "1d" else s.strftime("%Y-%m-%d %H:%M")


def chart_json(pool, k, V):
    """pool 의 k번째 종목의 지금 차트를 분석해 화면용 dict 로. 못 하면 (None, 까닭)."""
    it0 = pool.items[k]; iv = pool.iv; pgrp = pool.grp; grp = pgrp.split("/")[0]; Hs = pool.H; hm = Hs[-1]; tk = it0["tk"]
    if it0["n"] < core.MINBARS[iv]: return None, f"봉이 {it0['n']}개뿐(최소 {core.MINBARS[iv]}개 필요)"
    d = core.load(tk, iv); ft = core.feats(d)
    n = len(d["c"]); t = n - 1; n0 = max(0, n - NSHOW)
    if d.get("drop", 0.0) > 0.3: return None, "원본에 거래 없이 채워진 날(거래량 0, 값 그대로)이 30%를 넘어 뺌. 원본을 정리해 다시 받으면 넣을 수 있음"
    if time.time() - float(d["ts"][t]) > 15 * 86400: return None, "최근 2주 넘게 거래가 없음(거래정지 등)"
    if not ft["ok"][t]: return None, "최근 자료에 끊김(거래정지·빠진 봉)이 있어 지표가 맞지 않음"
    r = lambda a, m=5: [sig5(x, m) for x in a[n0:]]
    novol = bool((d["v"][-120:] > 0).mean() < 0.5)
    out = dict(id=f"{tk}_{iv}", tk=tk, name=it0["name"], group=grp, tv=it0["tv"], iv=iv, asof=tfmt(d["ts"][t], iv), last=sig5(d["c"][t], 7))
    bbu = ft["ma"][20] + 2 * ft["sd20"]; bbl = ft["ma"][20] - 2 * ft["sd20"]
    out["cur"] = dict(t=[tfmt(x, iv) for x in d["ts"][n0:]], o=r(d["o"]), h=r(d["h"]), l=r(d["l"]), c=r(d["c"]), v=r(d["v"], 3),
                      ma10=r(ft["ma"][10], 4), ma20=r(ft["ma"][20], 4), ma60=r(ft["ma"][60], 4), ma200=r(ft["ma"][200], 4), bbu=r(bbu, 4), bbl=r(bbl, 4),
                      rsi=r(ft["rsi"], 3), macd=r(ft["macd"], 3), sig=r(ft["sg"], 3), hist=r(ft["hist"], 3))
    out["levels"] = levels(d, ft, n0, novol)
    # ---- 닮은 과거 찾기
    wv = core.weight_vec(*V.get("wv", [1.0, 1.0])); K = int(V.get("K", core.KNN))
    npref = np.array([np.searchsorted(pool.rdy, d["ts"][t], "right")]); N = int(npref[0])
    I, D = pool.knn(ft["F"][t][None, :], npref, wv, K)
    val = I[0] >= 0; idx = I[0][val]; d2 = D[0][val]
    if len(idx) < 30: return None, "견줄 과거 사례가 30개도 안 됨"
    w, neff = core.cluster_weights(pool.bucket[idx][None, :], np.ones((1, len(idx)), bool)); w = w[0]; neff = float(neff[0])
    key = f"{pgrp}|{iv}"; CONST = V.get("const", {}); validated = key in CONST; cst = CONST.get(key)
    if cst is None:          # 검증하지 않은 묶음(3배·인버스, 15분봉 등): 같은 그룹의 검증된 상수를 기간 순서대로 빌려 쓴다(등급은 내지 않음)
        src = CONST.get(f"{grp}|{iv}") or CONST.get(f"{grp}|{'1h' if grp == '코인' else '1d'}") or next(iter(CONST.values()), None)
        cst = dict(h={str(H): v for H, v in zip(Hs, list(src["h"].values()))}) if src else {}
    special = "/" in pgrp
    m = 0.0 if special else float(V.get("m", 1000))      # 종목 자체 비율을 그룹 비율 쪽으로 당기는 세기(봉 수). 3배·인버스는 자기 과거만 본다
    oc = [core.own_counts(d, H) for H in Hs]      # 종목 자체 횟수는 풀에 뽑힌 봉이 아니라 그 종목의 모든 봉(결과가 나온 것)에서 센다
    n_own = np.array([float(a_[-1]) for a_, _ in oc]); u_own = np.array([float(b_[-1]) for _, b_ in oc])
    bg = pool.up[:N].mean(0); btk = np.where(n_own + m >= 50, (u_own + m * bg) / np.maximum(n_own + m, 1), bg)
    pk = (w[:, None] * pool.up[idx]).sum(0)
    ub_, inv_ = np.unique(pool.bucket[idx], return_inverse=True)          # 닮은 사례를 시기 묶음별 평균으로 -> 묶음 사이 흩어짐이 오차
    bm = np.stack([np.bincount(inv_, weights=pool.up[idx][:, j], minlength=len(ub_)) for j in range(3)], 1) / np.bincount(inv_)[:, None]
    sek = bm.std(0, ddof=1) / math.sqrt(len(ub_)) if len(ub_) > 1 else np.full(3, 0.5)
    code = ft["B"][t]; rate = np.zeros((len(IND), 3)); cnt = np.zeros(len(IND), int); use = np.ones(len(IND), bool)
    cne = np.zeros(len(IND), int); cse = np.full((len(IND), 3), np.inf)
    for j, (ky, _) in enumerate(IND):
        if novol and ky in NOVOL_SKIP: use[j] = False; rate[j] = bg; continue
        st = bin_stats(pool, N, pool.B[:N, j] == code[j])
        if st is None: rate[j] = bg; continue
        rate[j], cnt[j], cne[j], cse[j] = st
    desc = [describe(ky, d, ft, t, iv) for ky, _ in IND]; bk_ = [book(ky, d, ft, t) for ky, _ in IND]
    out["state"] = [dict(name=nm, value=vv, text=tx, lean=int(np.sign(rate[j, 1] - bg[1])) if abs(rate[j, 1] - bg[1]) >= 0.015 else 0)
                    for j, (nm, vv, tx) in enumerate(desc) if use[j]]
    # ---- 이웃들의 이후 경로. 움직임 크기는 '지금 변동성 / 그때 변동성' 배율로 맞춘다(방향은 그대로)
    sc = np.clip(float(ft["sig"][t]) / np.maximum(pool.sg[idx].astype(float), 1e-6), 1 / 3, 3)
    lpath = np.zeros((len(idx), hm)); mfe = np.zeros((len(idx), 3)); mae = np.zeros((len(idx), 3))
    for a, i in enumerate(idx):
        it = pool.items[pool.ci[i]]; ri = int(pool.ri[i]); c0 = it["c"][ri]
        lpath[a] = np.log(it["c"][ri + 1:ri + hm + 1] / c0) * sc[a]
        hh = np.log(np.maximum.accumulate(it["h"][ri + 1:ri + hm + 1]) / c0) * sc[a]; ll = np.log(np.minimum.accumulate(it["l"][ri + 1:ri + hm + 1]) / c0) * sc[a]
        for j, H in enumerate(Hs): mfe[a, j] = hh[H - 1]; mae[a, j] = ll[H - 1]
    qs = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    # 최종 확률(평소 값 + 지표 기여 + 닮은 사례 기여)을 먼저 정한다
    hc = [cst.get("h", {}).get(str(H), FALLBACK) for H in Hs]
    inmodel = [use[i] and (V.get("long_ind", True) or IND[i][0] not in core.LONGF) for i in range(len(IND))]      # 확률 계산에 들어가는 지표
    contribs = [[float(hc[j]["a"]) * (rate[i, j] - bg[j]) if inmodel[i] else 0.0 for i in range(len(IND))] for j in range(3)]
    cks = [float(hc[j]["k"]) * (pk[j] - bg[j]) for j in range(3)]
    pfin = [sig5(float(np.clip(btk[j] + sum(contribs[j]) + cks[j], 0.03, 0.97)), 4) for j in range(3)]
    # 예상 범위: 닮은 사례들의 실제 결과 분포. 다만 '오른 사례'와 '내린 사례'의 무게를 조정해 분포에서 오를 비율이 최종 확률과 같게 한다
    st = np.arange(1, hm + 1); pstep = np.interp(st, Hs, pfin)
    fanl = np.zeros((hm, 5))
    for s in range(hm):
        fanl[s] = wq(lpath[:, s], core.tilt(w, lpath[:, s] > 0, pstep[s]), qs)          # 로그 수익률
    # 범위 폭 보정: 앞 기간에서 80%·50%가 실제로 그만큼 들어오도록 정한 배율(valid.json)을 곱한다
    f80 = np.interp(st, Hs, [x.get("s80", 1.0) for x in hc]); f50 = np.interp(st, Hs, [x.get("s50", 1.0) for x in hc]); md = fanl[:, 2].copy()
    md = np.where(pstep > 0.5, np.maximum(md, 0.0), np.where(pstep < 0.5, np.minimum(md, 0.0), md)); fanl[:, 2] = md      # 보간 때문에 생기는 아주 작은 부호 어긋남만 0으로
    fanl[:, 1] = np.minimum(md + f50 * (fanl[:, 1] - md), md); fanl[:, 3] = np.maximum(md + f50 * (fanl[:, 3] - md), md)
    fanl[:, 0] = np.minimum(md + f80 * (fanl[:, 0] - md), fanl[:, 1]); fanl[:, 4] = np.maximum(md + f80 * (fanl[:, 4] - md), fanl[:, 3])
    out["fan"] = {f"q{int(q * 100)}": [sig5(math.expm1(x), 4) for x in fanl[:, a]] for a, q in enumerate(qs)}
    coin = grp == "코인"; out["pred"] = []
    for j, H in enumerate(Hs):
        cj = hc[j]; a_, k_ = float(cj["a"]), float(cj["k"]); contrib = contribs[j]; ck = cks[j]; p = pfin[j]
        nb = max((n_own[j] + m) / H, 5)
        se = math.sqrt(k_ ** 2 * sek[j] ** 2 + btk[j] * (1 - btk[j]) / nb)
        lo, hi = max(0.0, p - 1.645 * se), min(1.0, p + 1.645 * se)
        ok = bool(cj.get("ok")) and validated
        # 등급: 뒤 기간에서 기저율보다 나았던 칸이고, 닮은 사례·지표가 움직인 폭이 그 오차 범위보다 클 때만
        move = p - btk[j]; mse = 1.645 * abs(k_) * sek[j]
        verdict = "뚜렷하지 않음"
        if ok and move > max(mse, 0.02) and p > 0.5: verdict = "상승 우세"
        elif ok and move < -max(mse, 0.02) and p < 0.5: verdict = "하락 우세"
        reasons = []
        lean = lambda x: int(np.sign(x)) if abs(round(x, 4)) >= 0.005 else 0
        for i, (nm, vv, tx) in enumerate(desc):
            if not use[i]: continue
            reasons.append(dict(name=nm, pp=sig5(contrib[i] * 100, 3) or 0.0, lean=lean(sig5(rate[i, j], 4) - sig5(bg[j], 4)), text=tx, past=sig5(rate[i, j], 4), pbase=sig5(bg[j], 4),
                                n=int(cnt[i]), neff=int(cne[i]), sig=bool(abs(rate[i, j] - bg[j]) > 1.96 * cse[i, j]), book=int(bk_[i])))
        reasons.append(dict(name="닮은 과거 사례", pp=sig5(ck * 100, 3) or 0.0, lean=lean(sig5(pk[j], 4) - sig5(bg[j], 4)), text=f"지표와 최근 모양이 가장 닮은 과거 {len(idx)}개(시기별로 묶으면 {neff:.0f}묶음)입니다.",
                            past=sig5(pk[j], 4), pbase=sig5(bg[j], 4), n=int(len(idx)), neff=int(round(neff)), sig=bool(abs(pk[j] - bg[j]) > 1.96 * sek[j]), book=0))
        reasons.sort(key=lambda x: (-abs(x["pp"]), -abs(x["past"] - x["pbase"])))
        rq = np.expm1(fanl[H - 1])
        flat = float(min(1 - p, core.tilt(w, lpath[:, H - 1] > 0, p)[lpath[:, H - 1] == 0].sum()))      # 보합(정확히 0%)으로 끝난 닮은 사례의 몫. dn 은 '하락 또는 보합'이고 flat 은 그 안에 든다
        out["pred"].append(dict(h=H, up=p, dn=sig5(1 - p, 4), flat=sig5(flat, 4) or 0.0, base=sig5(btk[j], 4), lo=sig5(lo, 4), hi=sig5(hi, 4), n=int(len(idx)), neff=int(round(neff)),
                                q10=sig5(rq[0], 4), q25=sig5(rq[1], 4), q50=sig5(rq[2], 4), q75=sig5(rq[3], 4), q90=sig5(rq[4], 4),
                                mfe=sig5(math.expm1(wq(mfe[:, j], w, [0.5])[0]), 4), mae=sig5(math.expm1(wq(mae[:, j], w, [0.5])[0]), 4), verdict=verdict, ok=ok,
                                raw=sig5(pk[j], 4), raw_base=sig5(bg[j], 4), raw_lo=sig5(max(0.0, pk[j] - 1.645 * sek[j]), 4), raw_hi=sig5(min(1.0, pk[j] + 1.645 * sek[j]), 4), nself=int((pool.ci[idx] == k).sum()), reasons=reasons))
    # ---- 시기가 겹치지 않는 대표 사례(가까운 순)
    seen = set(); reps = []
    for a, i in enumerate(idx):
        b = int(pool.bucket[i])
        if b not in seen: seen.add(b); reps.append(a)
        if len(reps) >= NREP: break

    def ohlc(a, s0, e, nd=4):
        i = idx[a]; it = pool.items[pool.ci[i]]; ri = int(pool.ri[i]); c0 = float(it["c"][ri]); s = sc[a]
        f = lambda arr: [sig5(math.exp(math.log(float(x) / c0) * s), nd) for x in arr[ri + s0:ri + e]]
        o_, h_, l_, c_ = f(it["o"]), f(it["h"]), f(it["l"]), f(it["c"])
        h_ = [max(x, y, z) for x, y, z in zip(h_, o_, c_)]; l_ = [min(x, y, z) for x, y, z in zip(l_, o_, c_)]      # 반올림으로 어긋난 것만 바로잡음
        return it, ri, o_, h_, l_, c_
    # 예상 캔들: 구름의 가운데(q50)·위(q75)·아래(q25) 선과 경로 전체가 가장 가까웠던 실제 사례 하나씩(닮은 과거 전체에서 고름, 합성·평균 없음)
    out["paths"] = {}; allc = list(range(len(idx)))
    for j, H in enumerate(Hs):
        P = lpath[:, :H]; ent = {}; end = P[:, -1]; inband = (end >= fanl[H - 1, 0]) & (end <= fanl[H - 1, 4])      # 끝값이 구름(q10~q90) 밖인 사례는 뺀다
        wid = fanl[H - 1, 3] - fanl[H - 1, 1]
        for nm, qi in (("mid", 2), ("up", 3), ("dn", 1)):
            tgt = fanl[H - 1, qi]; dist = np.where(inband, ((P - fanl[:H, qi][None, :]) ** 2).sum(1), np.inf)
            if nm == "up": dist = np.where(end > 1e-3, dist, np.inf)
            if nm == "dn": dist = np.where(end < -1e-3, dist, np.inf)
            if nm == "mid":      # 가운데 예상이 0 이 아니면 끝 방향이 같은 사례만(화면에 나가는 반올림 값 기준). 정확히 0 이면 끝이 ±(구름 폭/10) 안인 사례
                q50d = sig5(math.expm1(tgt), 4); endd = np.array([sig5(math.exp(x), 4) for x in end]) - 1.0
                dist = np.where((endd > 0) if q50d > 0 else (endd < 0) if q50d < 0 else (np.abs(endd) <= 0.003), dist, np.inf)      # 가운데 예상이 정확히 0 이면 끝이 ±0.3% 안인 사례만
                if pfin[j] < 0.5: dist = np.where(endd <= 0, dist, np.inf)      # 상승 확률이 50% 미만이면 끝이 0 이하, 초과면 0 이상인 사례만(없으면 가운데 캔들을 내지 않는다)
                elif pfin[j] > 0.5: dist = np.where(endd >= 0, dist, np.inf)
            if not np.isfinite(dist).any(): continue
            a = int(np.argmin(dist)); it, ri, o_, h_, l_, c_ = ohlc(a, 1, H + 1)
            if (nm == "up" and c_[-1] <= 1) or (nm == "dn" and c_[-1] >= 1): continue
            ent[nm] = dict(tk=it["tk"], name=hname(it["tk"], it["name"]), date=tfmt(it["ts"][ri], iv), o=o_, h=h_, l=l_, c=c_)
        out["paths"][str(H)] = ent
    # ---- 화면에 보여 줄 닮은 사례(서로 다른 시기)
    d2ref = 2.0 * float(sum(V.get("wv", [1.0, 1.0])[:2])); picked = []; q = ft["F"][t].astype(float)
    for lim in (2.0, None):      # 카드로 보여 줄 사례는 그때와 지금의 변동성이 2배 안에서 비슷한 것부터(하나도 없을 때만 제한을 푼다). 확률 계산에 쓰는 300건은 그대로
        for a in reps:
            i = idx[a]
            if lim is not None and not (1 / lim <= float(sc[a]) <= lim): continue
            if all(abs(int(pool.ts[i]) - int(pool.ts[idx[b]])) >= BUCKET[iv] for b in picked):
                picked.append(a)
                if len(picked) == NANA: break
        if picked: break
    out["analogs"] = []
    for a in picked:
        i = idx[a]; it = pool.items[pool.ci[i]]; ri = int(pool.ri[i]); c0 = float(it["c"][ri]); s0 = max(0, ri - PRE)
        x = pool.X[i].astype(float); df = np.abs(x - q)
        cand = sorted([kv for kv in WHY if not (novol and kv[0] in NOVOL_SKIP)], key=lambda kv: df[FEATS.index(kv[0])])[:3]
        shp = float(np.sqrt(((x - q)[len(STATE):] ** 2).mean())); parts = []
        for ky, nm in cand:
            if ky == "rsi": parts.append(f"RSI(지금 {ft['rsi'][t]:.0f}, 그때 {it['ft']['rsi'][ri]:.0f})")
            elif ky == "d20": parts.append(f"20{U(iv)}선 거리(지금 {(d['c'][t] / ft['ma'][20][t] - 1) * 100:+.1f}%, 그때 {(c0 / float(it['ft']['ma20'][ri]) - 1) * 100:+.1f}%)")
            else: parts.append(nm)
        why = "비슷한 점: " + ", ".join(parts) + (", 최근 가격 흐름 모양." if shp < 0.8 else ".")
        nn = lambda arr: [sig5(float(v_) / c0, 4) for v_ in arr[s0:ri + hm + 1]]      # 닮은 사례 그림은 그때 실제 크기 그대로
        out["analogs"].append(dict(tk=it["tk"], name=hname(it["tk"], it["name"]), date=tfmt(it["ts"][ri], iv), sim=int(round(100 * max(0.0, 1 - math.sqrt(d2[a] / d2ref)))),
                                   why=why, pre=int(ri - s0), same=bool(it["tk"] == tk), vs=sig5(float(sc[a]), 3), o=nn(it["o"]), h=nn(it["h"]), l=nn(it["l"]), c=nn(it["c"]),
                                   ret={str(H): round(float(it["c"][ri + H] / it["c"][ri] - 1), 5) for j, H in enumerate(Hs)}))
    out["plan"] = plan_block(pool, k, d, ft, t, n0, out["levels"], idx, w, sc, N, grp, hm, iv, float(out["pred"][-1]["q90"]))
    notes = []
    if special: notes.append("3배·인버스 상품이라 일반 지수와 섞지 않고 같은 종류의 과거만 썼습니다. 이 묶음은 따로 검증하지 못해 지수·ETF 묶음의 가중치를 빌려 썼습니다.")
    elif not validated: notes.append("검증하지 않은 조합입니다. 같은 그룹의 가중치를 빌려 썼으니 참고만 하세요.")
    if novol: notes.append("거래량 자료가 없어 거래량·매물대 근거는 뺐습니다.")
    if notes: out["note"] = " ".join(notes)
    return out, None


def run_pool(arg):
    pgrp, iv, only, extra = arg; V = load_valid(); tks = None
    if extra is not None:                    # 목록에 없는 종목 하나: 같은 묶음 자료가 있으면 함께 쓴다
        base = [x for x in core.groups().get((pgrp, iv), []) if x[0] != extra[0]]
        tks = base + [extra]; only = [extra[0]]
    pool = core.Pool(pgrp, iv, tks=tks, keep=False); res = []
    for k, d in enumerate(pool.items):
        if only is not None and d["tk"] not in only: continue
        try: ch, why = chart_json(pool, k, V)
        except Exception as e: ch, why = None, f"계산 오류: {type(e).__name__} {e}"
        res.append((f"{d['tk']}_{iv}", d["name"], json.dumps(ch, ensure_ascii=False, separators=(",", ":"), allow_nan=False) if ch else None, why))
    return res


def valid_block(V, extra_note=None):
    return dict(rows=V.get("rows", []), calib=V.get("calib", []), cover=V.get("cover", []), note=list(V.get("note", [])) + (extra_note or []))


def plan_block(pool, k, d, ft, t, n0, lv, idx, w, sc, N, grp, hm, iv, cap=None):
    """추천 진입가·손절가·목표가(plan.py)와, 같은 계획을 닮은 과거·같은 그룹 무작위 과거·이 종목 자체 과거에 적용한 빈도."""
    price = float(d["c"][t]); atr = float(ft["atr"][t])
    if not (atr == atr and atr > 0): return dict(atr=None, pull=None, brk=None, why="ATR 을 계산할 수 없음")
    lp, ep = ft["zz"][0][t], ft["zz"][5][t]
    cs = plan.cands(price, lv, {m_: float(ft["ma"][m_][t]) for m_ in (20, 60, 200)}, float(lp), float(ep), float(d["h"][max(0, t - 119):t + 1].max()), float(d["l"][max(0, t - 119):t + 1].min()), t - n0, U(iv))
    cost = plan.COST.get(grp, 0.002); sig_now = float(ft["sig"][t])
    m20, m60, m200 = (float(ft["ma"][m_][t]) for m_ in (20, 60, 200)); slow = m200 if m200 == m200 else None
    trend = "up" if (price > m60 and (m60 > slow if slow else m20 > m60)) else "down" if (price < m60 and (m60 < slow if slow else m20 < m60)) else "mix"
    pls = plan.make(price, atr, cs, cap=cap, trend=trend, cost=cost)
    def paths(rows, scale):
        P = [np.zeros((len(rows), hm)) for _ in range(4)]
        for a, i in enumerate(rows):
            it = pool.items[pool.ci[i]]; ri = int(pool.ri[i]); c0 = float(it["c"][ri])
            for q_, ky in enumerate("ohlc"): P[q_][a] = np.exp(np.log(it[ky][ri + 1:ri + hm + 1] / c0) * scale[a])      # 구름과 같은 방식: 그때 움직임을 지금 변동성 크기로
        return P
    def wts(rows):
        ww, _ = core.cluster_weights(pool.bucket[rows][None, :], np.ones((1, len(rows)), bool)); return ww[0]
    scl = lambda rows: np.clip(sig_now / np.maximum(pool.sg[rows].astype(float), 1e-6), 1 / 3, 3)
    rng = np.random.default_rng(zlib.crc32(f"{d['tk']}_{iv}".encode()))
    grows = np.sort(rng.choice(N, min(N, NBASE), replace=False)); own = np.nonzero(pool.ci[:N] == k)[0]
    if len(own) > NOWN: own = own[np.linspace(0, len(own) - 1, NOWN).astype(int)]
    sets = dict(ana=(idx, paths(idx, sc), w), grp=(grows, paths(grows, scl(grows)), wts(grows)))
    if len(own) >= 30: sets["own"] = (own, paths(own, scl(own)), wts(own))
    until = max(int(pool.rdy[r_.max()]) for r_, _, _ in sets.values())      # 쓴 과거 가운데 결과가 가장 늦게 나온 시각(지금 봉보다 뒤면 안 된다)
    out = dict(atr=sig5(atr, 5), until=tfmt(until, iv), hm=int(hm), trend=trend, cap=cap)
    for kind, p in pls.items():
        if p["entry"] is None: out[kind] = dict(entry=None, stop=None, t1=None, t2=None, why={}, basis=p["basis"], stat=None, flags=p.get("flags", [])); continue
        e, s_, t1 = p["entry"] / price, p["stop"] / price, p["t1"] / price; now = kind == "pull" and p["entry"] == price; st = {}
        for nm, (rows, P, ww) in sets.items():
            z = plan.stat(kind, e, s_, t1, P, ww, pool.bucket[rows], cost, now=now)
            if nm == "ana": st.update(z)
            else:
                sfx = "base" if nm == "grp" else "own"; st[f"win_{sfx}"] = z["win"]; st[f"ev_{sfx}"] = z["ev"]; st[f"fill_{sfx}"] = z["fill"]
                if nm == "grp": st["n_base"] = z["n"]
        fl = list(p["flags"]); pf = []      # fl = 규칙으로 걸리는 것(가격 구조만 봄), pf = 닮은 과거 성적으로 본 주의(규칙 통과 여부와 따로 표시: 성적으로 고르면 남은 것이 좋아 보이는 선택 효과가 생긴다)
        if st.get("n", 0) >= 2 and st.get("win") is not None:
            st["se"] = float(math.sqrt(max(st["win"] * (1 - st["win"]), 1e-9) / st["n"]))      # 목표 먼저 비율의 표본 오차(겹침 뺀 사례 수 기준)
            wb, nb = st.get("win_base"), st.get("n_base", 0)      # 비교 쪽(아무 때나 쓴 경우)의 오차까지 넣은 차이의 표본 오차
            if wb is not None and nb >= 2: st["se_d"] = float(math.sqrt(st["se"] ** 2 + max(wb * (1 - wb), 1e-9) / nb))
            if st["win"] < plan.WIN_MIN: pf.append(f"과거에 목표가 1에 먼저 닿은 비율이 {st['win'] * 100:.0f}%뿐")
            if st["ev"] is not None and st["ev"] < 0: pf.append(f"과거 평균 순수익이 마이너스({st['ev'] * 100:+.2f}%)")
        else: pf.append("과거 사례가 너무 적어 성적을 낼 수 없음")
        st = {a_: (sig5(b_, 4) if isinstance(b_, float) else b_) for a_, b_ in st.items()}
        out[kind] = dict(entry=sig5(p["entry"], 6), stop=sig5(p["stop"], 6), t1=sig5(p["t1"], 6), t2=sig5(p["t2"], 6) if p["t2"] is not None else None, why=p["why"], basis=p["basis"],
                         risk_pct=sig5(p["risk_pct"], 4), rr=sig5(p["rr"], 4), stat=st, flags=fl, perf=pf, mid=[dict(p=sig5(m_["p"], 6), why=m_["why"]) for m_ in p.get("mid", [])])
    return out


def write(path, made, vb, charts, skipped):
    index = []
    for cs in charts:          # 목록 표에 쓰는 값만 따로(차트 본문을 풀지 않아도 되게)
        c = json.loads(cs); index.append(dict(id=c["id"], tk=c["tk"], name=c["name"], group=c["group"], iv=c["iv"], tv=c["tv"], asof=c["asof"], last=c["last"],
                                              h=[p["h"] for p in c["pred"]], up=[p["up"] for p in c["pred"]], base=[p["base"] for p in c["pred"]], q50=[p["q50"] for p in c["pred"]]))
    s = '{"made":' + json.dumps(made) + ',"index":' + json.dumps(index, ensure_ascii=False, separators=(",", ":")) + ',"valid":' + json.dumps(vb, ensure_ascii=False, separators=(",", ":")) + ',"plan_cost":' + json.dumps(dict(plan.COST, note="왕복 비용 가정(수수료·세금·미끄러짐). 체결 건당 순수익률 ev 에서 뺌"), ensure_ascii=False, separators=(",", ":")) + ',"skipped":' + json.dumps(skipped, ensure_ascii=False, separators=(",", ":")) + ',"charts":[' + ",".join(charts) + "]}"
    Path(path).write_text(s, encoding="utf8"); return len(s.encode("utf8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", action="store_true"); ap.add_argument("--one"); ap.add_argument("--iv", default="1d")
    ap.add_argument("--group", default="미국"); ap.add_argument("--name"); ap.add_argument("--tv"); ap.add_argument("--out")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(); t0 = time.time(); V = load_valid(); made = time.strftime("%Y-%m-%d %H:%M")
    if a.one:
        if a.iv not in HZ: sys.exit(f"지원하지 않는 봉입니다: {a.iv} (가능: {', '.join(HZ)})")
        if not core.fpath(a.one, a.iv).exists(): sys.exit("자료 파일이 없습니다. 먼저 get.py 로 받아 주세요.")
        pg = core.pool_group(a.group, a.one)
        res = run_pool((pg, a.iv, None, (a.one, a.name or a.one, a.tv or a.one))); note = []
        if f"{pg}|{a.iv}" not in V.get("const", {}):
            note.append(f"주의: {pg} {a.iv} 봉은 과거 검증을 하지 않은 조합입니다(검증 안 됨). 같은 그룹의 가중치를 빌려 계산했고 등급은 모두 '뚜렷하지 않음'입니다. 참고용으로만 보세요.")
        elif a.one not in [x[1] for x in core.universe()]:
            note.append(f"{a.one}은(는) 검증에 쓴 목록에 없던 종목입니다. 같은 그룹의 검증 결과와 상수를 빌려 씁니다.")
        out = a.out or "one.json"; out = out if os.path.isabs(out) else HERE / out
        sz = write(out, made, valid_block(V, note), [r[2] for r in res if r[2]], [dict(id=r[0], name=r[1], why=r[3]) for r in res if not r[2]])
        print(out, sz, "bytes", round(time.time() - t0, 1), "초", [r[3] for r in res if not r[2]])
        return
    G = core.groups()
    if a.sample:
        tasks = [("미국", "1d", ["NVDA"], None), ("한국", "1d", ["005930.KS"], None), ("코인", "1d", ["BTCUSDT"], None), ("코인", "4h", ["BTCUSDT"], None)]; out = "result_sample.json"; want = {f"{t[2][0]}_{t[1]}" for t in tasks}
    else:
        size = {k: sum(core.fpath(x[0], k[1]).stat().st_size for x in v) for k, v in G.items()}
        tasks = [(g, iv, None, None) for g, iv in sorted(G, key=lambda x: -size[x])]; out = "result.json"
    from multiprocessing import Pool as MP
    with MP(min(a.procs, 4, len(tasks)), maxtasksperchild=1) as mp: res = mp.map(run_pool, tasks, chunksize=1)
    by = {r[0]: r for rr in res for r in rr}; ch = []; skipped = []
    for g, tk, nm, tv, ivs in core.universe():
        for iv in ivs:
            r = by.get(f"{tk}_{iv}")
            if a.sample and f"{tk}_{iv}" not in want: continue
            if r is None: skipped.append(dict(id=f"{tk}_{iv}", name=nm, why="자료 파일 없음")); continue
            if r[2]: ch.append(r[2])
            else: skipped.append(dict(id=r[0], name=r[1], why=r[3]))
    size = write(HERE / out, made, valid_block(V), ch, skipped)
    print(out, len(ch), "개 차트, 뺀 것", len(skipped), "개,", round(size / 1e6, 2), "MB", round(time.time() - t0, 1), "초")


if __name__ == "__main__":
    main()
