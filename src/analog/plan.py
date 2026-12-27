"""추천 진입가·손절가·목표가(매수만)와 그 계획을 과거에 그대로 적용했을 때의 빈도.

수준은 이미 계산한 구조(선·매물대·피보나치·이동평균·꼭짓점·120봉 고저)에서 규칙으로만 뽑는다. 맞춤(fit)은 없다.
- cands(): 지지·저항 후보 (값, 이름)
- cluster(): 0.5 ATR 안의 후보를 한 묶음으로(값 = 평균)
- make(): 눌림 매수(pull)·돌파 매수(brk) 계획. 목표가 1은 가장 가까운 저항(건너뛰지 않음), 걸리는 조건은 flags 에 적는다
- sim(): 한 계획을 여러 과거 경로(닮은 날 종가 = 1 로 맞춘 비율 경로)에 적용
"""
import math
import numpy as np

COST = {"코인": 0.0010, "한국": 0.0025, "미국": 0.0020, "지수·ETF": 0.0020}      # 왕복 비용 가정
MERGE, NEAR, FAR, STOP, BRK, RR_MIN, RR_DEF = 0.5, 0.25, 3.0, 1.0, 0.25, 1.5, 2.0      # 모두 ATR 배수(RR_* 은 손익비)


RR_MAX = 4.0
CHASE = 0.5      # 돌파 매수: 다음 봉 시가가 진입가 + 손절 폭×CHASE 보다 높으면 따라 사지 않음
STOP_S, BRK_FAR = 0.5, 3.0
STOP_MIN = 1.0      # 손절은 진입가에서 최소 평균 변동폭 1배(한 봉의 평소 흔들림보다 좁은 손절은 잡음에 걸린다)
RISK_MAX, RISK_COST, WIN_MIN, TGAP = 0.10, 10.0, 0.10, 0.5      # 손절 폭 상한, 손절 폭 ÷ 왕복 비용 하한, 목표 도달 하한, 목표가와 진입가 최소 간격(ATR)


def cands(price, lv, ma, lp, ep, hi120, lo120, nlast, u="봉"):
    """지지·저항 후보 (값, 이름, 역할). 역할: sup = 지지로만, res = 저항으로만, both = 둘 다.
    아직 깨지지 않은 고점선은 저항으로만, 저점선은 지지로만 쓴다(안 깨진 고점선을 '지지'로 삼지 않는다)."""
    out = []
    def add(v, nm, role="both"):
        if v is not None and v == v and v > 0 and math.isfinite(v): out.append((float(v), nm, role))
    for z in lv.get("lines") or []:
        if z.get("kind") not in ("고점선", "저점선") or z["i1"] == z["i0"] or z.get("tent"): continue      # 두 점만 이은 잠정 선은 확인되지 않은 선이라 계획 근거로 쓰지 않는다
        v = z["p0"] + (z["p1"] - z["p0"]) / (z["i1"] - z["i0"]) * (nlast - z["i0"])      # 선의 오늘 값(깨진 선도 그대로 늘린 값)
        top = z["kind"] == "고점선"
        if not z.get("brk"): add(v, f"{z['kind']}({z['n']}번 닿음)", "res" if top else "sup")
        else: add(v, "넘어선 고점선(이제 지지가 될 수 있음)" if top else "깨진 저점선(이제 저항이 될 수 있음)")
    for z in ((lv.get("long") or {}).get("lines") or []):
        if z.get("kind") in ("고점선", "저점선") and not z.get("brk") and z.get("c1") is not None and not z.get("tent"):
            add(z["c1"], f"장기 {z['kind']}({z['n']}번 닿음)", "res" if z["kind"] == "고점선" else "sup")
    add(lv.get("poc"), "거래가 가장 많았던 가격")
    if not lv.get("vahEdge"): add(lv.get("vah"), "거래 많은 구간의 위 끝")
    if not lv.get("valEdge"): add(lv.get("val"), "거래 많은 구간의 아래 끝")
    for f in ([] if lv.get("fibWick") else lv.get("fib") or []):      # 끝점이 긴 꼬리인 피보나치는 기준점이 불안해 계획 근거로 쓰지 않는다
        if 0 < f["r"] < 1: add(f["p"], f"피보나치 {f['r'] * 100:.1f}%")
    for k in (20, 60, 200): add(ma.get(k), f"{k}{u}선")
    if lp == lp and ep == ep and lp != ep:
        add(lp, "직전 큰 고점" if lp > ep else "직전 큰 저점"); add(ep, "최근 저점" if lp > ep else "최근 고점")
    add(hi120, f"최근 120{u} 최고가"); add(lo120, f"최근 120{u} 최저가")
    return out


def cluster(cs, atr):
    """값 순서로 늘어놓고, 묶음의 첫 값에서 0.5 ATR 안에 있는 후보를 한 묶음으로. -> [(평균값, [이름...])] 오름차순."""
    out = []; cur = []
    for v, nm in sorted((c[0], c[1]) for c in cs):
        if cur and v - cur[0][0] > MERGE * atr: out.append(cur); cur = []
        cur.append((v, nm))
    if cur: out.append(cur)
    return [(float(np.mean([v for v, _ in g])), list(dict.fromkeys(nm for _, nm in g))) for g in out]


STRONG = ("고점선", "저점선", "장기", "넘어선", "깨진", "직전 큰", "최근 고점", "최근 저점", "최근 120", "거래가 가장 많았던")


def firm(names):
    """선·큰 꼭짓점·구간 최고가·거래가 가장 많았던 가격처럼 그 자체로 강한 근거가 하나라도 들었는가(약한 자리끼리 겹친 것은 아님)."""
    return any(n.startswith(STRONG) for n in names)


def strong(names):
    """목표로 삼을 만한 저항인가: 근거가 두 가지 이상 겹쳤거나, 선·큰 꼭짓점·구간 최고가·거래가 가장 많았던 가격.
    이동평균 하나, 피보나치 한 줄, 매물대 끝 하나만 있는 자리는 '도중의 약한 저항'으로만 적는다."""
    return len(names) >= 2 or any(n.startswith(STRONG) for n in names)


def _targets(entry, risk, atr, rcl, pl):
    """목표가 1 = 진입가 위 가장 가까운 '강한' 저항(건너뛰지 않는다). 그 앞의 약한 저항은 mid 에 적는다. 손익비가 낮으면 계획 쪽에 경고를 단다."""
    ups = [(v, nm) for v, nm in rcl if v >= entry + TGAP * atr]; st = [x for x in ups if strong(x[1])]
    if st:
        pl["t1"] = st[0][0]; pl["why"]["t1"] = "·".join(st[0][1])
        if len(st) > 1: pl["t2"] = st[1][0]; pl["why"]["t2"] = "·".join(st[1][1])
    else:
        pl["t1"] = entry + RR_DEF * risk; pl["why"]["t1"] = f"위에 강한 저항 후보가 없어 위험의 {RR_DEF:g}배로 잡음"
    if (pl["t1"] - entry) / risk > RR_MAX:      # 강한 저항이 너무 멀면, 그 앞의 약한 저항 가운데 손익비가 기준(1.5~4) 안인 첫 자리를 목표가 1로 당긴다
        wk = [x for x in ups if x[0] < pl["t1"] and RR_MIN <= (x[0] - entry) / risk <= RR_MAX]
        if wk:
            if st: pl["t2"] = pl["t1"]; pl["why"]["t2"] = pl["why"]["t1"]
            pl["t1"] = wk[0][0]; pl["why"]["t1"] = "·".join(wk[0][1]) + "(강한 저항은 너무 멀어 앞의 자리로 당김)"
    pl["mid"] = [dict(p=float(v), why="·".join(nm)) for v, nm in ups if v < pl["t1"] - TGAP * atr and not strong(nm)][:3]


def make(price, atr, cs, cap=None, trend=None, cost=0.002):
    """계획 두 가지. 값은 가격 그대로. 못 만들면 {'entry': None, 'basis': 까닭}.
    cs = cands() 결과, cap = 가장 긴 기간 예상 범위의 90% 선(수익률), trend = 'up'|'down'|'mix'.
    flags = 이 계획을 권하지 않는 까닭 목록(비어 있으면 규칙상 걸리는 것이 없음)."""
    res = {}
    sup = [x for x in cluster([c for c in cs if c[2] != "res"], atr) if x[0] < price]
    rcl = cluster([c for c in cs if c[2] != "sup"], atr)
    rst = [x for x in rcl if x[0] >= price - BRK * atr]
    # ---- 눌림 매수
    pl = dict(entry=None, stop=None, t1=None, t2=None, why={}, basis=[], flags=[])
    near = [x for x in sup if price - x[0] <= FAR * atr]
    if near:
        s = near[-1]
        if price - s[0] < NEAR * atr: pl["entry"] = price; pl["why"]["entry"] = "현재가(바로 아래 지지: " + "·".join(s[1]) + ")"; pl["basis"].append("지지가 현재가 부근이라 현재가에 진입")
        else: pl["entry"] = s[0]; pl["why"]["entry"] = "·".join(s[1]); pl["basis"].append("현재가 아래 가장 가까운 지지에서 진입")
        if not strong(s[1]): pl["flags"].append("지지가 약한 자리 한 줄뿐(" + "·".join(s[1]) + ")")
        tight = strong(s[1])      # 지지가 강한 자리(선·큰 꼭짓점·근거 겹침)면 그 아래 0.5배, 약한 자리면 1배 아래
        stop = s[0] - (STOP_S if tight else STOP) * atr; pl["why"]["stop"] = f"진입 지지에서 평균 변동폭 {'0.5' if tight else '1'}배 아래"
        if stop > pl["entry"] - STOP_MIN * atr: stop = pl["entry"] - STOP_MIN * atr; pl["why"]["stop"] = "진입가에서 평균 변동폭 1배 아래(지지 바로 아래는 너무 좁아 넓힘)"
        below = [x for x in sup if stop - MERGE * atr <= x[0] <= stop]      # 손절 자리 바로 아래 0.5 ATR 안에 다른 지지가 있으면 그 아래로
        if below: stop = below[0][0] - MERGE * atr; pl["why"]["stop"] = "아래 지지(" + "·".join(below[0][1]) + ")에서 평균 변동폭 0.5배 아래"
        pl["stop"] = stop
    else:
        pl["entry"] = price - atr; pl["stop"] = price - 2 * atr; pl["why"]["entry"] = "현재가에서 평균 변동폭 1배 아래"; pl["why"]["stop"] = "진입가에서 평균 변동폭 1배 아래"
        pl["basis"].append("가까운 지지 없음(평균 변동폭 3배 안)"); pl["flags"].append("가까운 지지가 없어 진입가에 근거가 약함")
    if trend == "down": pl["flags"].append("내리는 흐름을 거슬러 사는 자리(가격이 60선 아래, 60선이 200선 아래)")
    res["pull"] = pl
    # ---- 돌파 매수
    bk = dict(entry=None, stop=None, t1=None, t2=None, why={}, basis=[], flags=[])
    if rst:
        nearb = [x for x in rst if x[0] + BRK * atr <= price + BRK_FAR * atr]      # 현재가에서 3 ATR 안의 저항만 돌파 대상으로 본다
        r = next((x for x in nearb if firm(x[1])), nearb[0] if nearb else None)      # 넘을 저항은 선·큰 꼭짓점 같은 강한 근거가 든 자리를 먼저
    if rst and r is None:
        bk["basis"].append(f"가장 가까운 저항이 현재가에서 평균 변동폭의 {BRK_FAR:g}배보다 멀어 지금은 돌파 매수 자리가 아님")
    elif rst:
        rst = [r]      # 넘어설 저항도 강한 저항을 먼저 본다(이동평균 한 줄만 넘는 것은 돌파로 치지 않음)
        bk["entry"] = max(r[0] + BRK * atr, price)
        bk["stop"] = r[0] - (STOP_S if strong(r[1]) else STOP) * atr
        bk["why"]["entry"] = "·".join(r[1]) + "보다 평균 변동폭 0.25배 위"; bk["why"]["stop"] = f"넘어선 저항에서 평균 변동폭 {'0.5' if strong(r[1]) else '1'}배 아래"
        if bk["stop"] > bk["entry"] - STOP_MIN * atr: bk["stop"] = bk["entry"] - STOP_MIN * atr; bk["why"]["stop"] = "진입가에서 평균 변동폭 1배 아래(넘어선 저항 바로 아래는 너무 좁아 넓힘)"
        if not firm(r[1]): bk["flags"].append("넘을 저항에 추세선·큰 고점 같은 강한 근거가 없음(" + "·".join(r[1]) + ")")
        if trend == "down": bk["flags"].append("내리는 흐름 속의 돌파(가격이 60선 아래, 60선이 200선 아래)")
        bk["basis"].append("현재가 위 가장 가까운 저항을 종가로 넘으면 다음 봉 시가에 진입")
    else: bk["basis"].append("현재가 위에 저항 후보가 없음")
    res["brk"] = bk
    for p in res.values():
        if p["entry"] is None: p["basis"] = " ".join(p["basis"]); continue
        if p["stop"] <= 0 or p["stop"] >= p["entry"]:
            p.update(entry=None, stop=None, why={}); p["basis"] = "평균 변동폭이 가격에 비해 너무 커서 손절가를 잡을 수 없음"; continue
        if p["entry"] - p["stop"] < RISK_COST * cost * p["entry"]:      # 변동이 작은 종목: 평균 변동폭 1배가 왕복 비용의 10배보다 좁으면 그만큼 넓힌다
            p["stop"] = p["entry"] * (1 - RISK_COST * cost); p["why"]["stop"] = f"진입가에서 왕복 비용의 {RISK_COST:g}배 아래(평균 변동폭 1배는 비용에 비해 너무 좁아 넓힘)"
        risk = p["entry"] - p["stop"]; _targets(p["entry"], risk, atr, [x for x in rcl if x[0] > (rst[0][0] if p is bk else 0)], p)
        p["risk_pct"] = risk / p["entry"]; p["rr"] = (p["t1"] - p["entry"]) / risk; p["basis"] = ". ".join(p["basis"])
        if p["rr"] < RR_MIN: p["flags"].append(f"가장 가까운 저항까지 손익비가 1 : {p["rr"]:.2f} 로 낮음(기준 1 : {RR_MIN:g})")
        if p["rr"] > RR_MAX: p["flags"].append(f"목표가 1이 너무 멂(손익비 1 : {p['rr']:.1f}, 기준 1 : {RR_MAX:g} 이하)")
        if cap is not None and p["t1"] > price * (1 + cap): p["flags"].append("목표가 1이 예상 범위(가장 긴 기간의 위쪽 90% 선) 밖")
        if p["risk_pct"] > RISK_MAX: p["flags"].append(f"손절 폭이 {p['risk_pct'] * 100:.1f}%로 큼(기준 {RISK_MAX * 100:g}%)")
        if p["risk_pct"] < RISK_COST * cost * 0.999: p["flags"].append(f"손절 폭 {p['risk_pct'] * 100:.2f}%가 왕복 비용 {cost * 100:.2f}%에 비해 너무 좁음")
    return res


def sim(kind, e, s, t, O, H, L, C, cost, now=False):
    """계획(진입 e, 손절 s, 목표 t: 모두 기준 종가 = 1 대비 비율)을 경로들에 적용. O,H,L,C = (사례 수, 봉 수) 비율 경로, 0번 열 = 기준 봉 다음 봉.
    pull: 저가가 e 에 닿으면 체결(시가가 더 낮으면 시가). now=True 면 기준 봉 종가(=1)에 이미 체결.
    brk: 종가가 e 위이고 다음 봉 시가가 e + CHASE×(e−s) 이하면 그 시가에 체결(더 높이 뛰어 시작하면 건너뛰고 다음 신호). 같은 봉에서 손절과 목표가 다 닿으면 손절. 끝까지 결말이 없으면 끝 종가로 정산.
    -> filled(bool), res(1 목표, -1 손절, 0 미결), ret(체결 건의 순수익률), bars(체결부터 결말까지 봉 수), fps(실제 체결가 비율)"""
    n, m = C.shape; filled = np.zeros(n, bool); res = np.zeros(n, int); ret = np.full(n, np.nan); bars = np.full(n, np.nan); fps = np.full(n, np.nan)
    for a in range(n):
        o, h, l, c = O[a], H[a], L[a], C[a]; fp = None; j0 = None; done = False
        if kind == "pull" and now: fp = 1.0; j0 = -1; start = 0; fps[a] = fp
        elif kind == "pull":
            hit = np.nonzero(l <= e)[0]
            if len(hit) == 0: continue
            j0 = int(hit[0]); fp = min(float(o[j0]), e); start = j0 + 1; fps[a] = fp
            if l[j0] <= s:      # 체결 봉에서 손절까지 닿음(체결 봉의 고가는 체결 전일 수 있어 목표로 세지 않는다)
                filled[a] = True; res[a] = -1; ret[a] = min(s, fp) / fp - 1 - cost; bars[a] = 0; continue
        else:
            hit = np.nonzero((c[:-1] > e) & (o[1:] <= e + CHASE * (e - s)))[0]      # 다음 봉 시가가 진입가에서 손절 폭의 CHASE 배 넘게 뛰어 시작하면 따라 사지 않고 다음 신호를 기다린다
            if len(hit) == 0: continue
            j0 = int(hit[0]) + 1; fp = float(o[j0]); start = j0 + 1; fps[a] = fp
            if fp <= s: filled[a] = True; res[a] = -1; ret[a] = -cost; bars[a] = 0; continue
            if l[j0] <= s: filled[a] = True; res[a] = -1; ret[a] = s / fp - 1 - cost; bars[a] = 0; continue
            if h[j0] >= t: filled[a] = True; res[a] = 1; ret[a] = max(t, fp) / fp - 1 - cost; bars[a] = 0; continue
        filled[a] = True
        for j in range(start, m):
            if l[j] <= s: res[a] = -1; ret[a] = min(s, float(o[j])) / fp - 1 - cost; bars[a] = j - j0; done = True; break
            if h[j] >= t: res[a] = 1; ret[a] = max(t, float(o[j])) / fp - 1 - cost; bars[a] = j - j0; done = True; break
        if not done: ret[a] = float(c[-1]) / fp - 1 - cost; bars[a] = m - 1 - j0
    return filled, res, ret, bars, fps


def stat(kind, e, s, t, P, w, bucket, cost, now=False):
    """sim 결과를 무게(겹침 묶음 무게)로 요약. P = (O,H,L,C)."""
    f, r, ret, bars, fps = sim(kind, e, s, t, *P, cost, now=now); w = np.asarray(w, float); wf = w[f].sum()
    if wf <= 0: return dict(fill=0.0, win=None, lose=None, open=None, ev=None, bars=None, n=0)
    ww = w[f] / wf; rr = r[f]; o = np.argsort(bars[f]); cw = np.cumsum(ww[o])
    avg = lambda m_: float((ww[m_] * ret[f][m_]).sum() / ww[m_].sum()) if ww[m_].sum() > 0 else None      # 이긴 건·진 건의 평균 순수익(실제 체결가 기준)
    return dict(fill=float(wf / w.sum()), win=float(ww[rr == 1].sum()), lose=float(ww[rr == -1].sum()), open=float(ww[rr == 0].sum()),
                ev=float((ww * ret[f]).sum()), fp=float((ww * fps[f]).sum() / e - 1), gain=avg(rr == 1), loss=avg(rr == -1), bars=float(bars[f][o][min(int(np.searchsorted(cw, 0.5)), len(o) - 1)]), n=int(len(np.unique(np.asarray(bucket)[f]))))
