"""엔진 점검. python test_engine.py  (result.json 이 있으면 그것을, 없으면 result_sample.json 을 검사)"""
import sys, json, gzip, math
import numpy as np
from pathlib import Path
import core

HERE = Path(__file__).resolve().parent
fails = []


def check(name, cond, info=""):
    if not cond: fails.append(f"{name} {info}")
    return cond


def eqnan(a, b): return bool(np.array_equal(a, b, equal_nan=True))


def test_no_lookahead():
    """뒤쪽 자료를 잘라 내도 그 전 봉의 지표가 똑같아야 한다."""
    G = core.groups(); picks = []
    for key in G:
        if G[key]: picks.append((G[key][0][0], key[1]))
    for tk, iv in picks[:8]:
        d = core.load(tk, iv); n = len(d["c"])
        if n < 700: continue
        for cut in (n - 1, n - 137, n // 2):
            d2 = {k: (v[:cut] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
            a = core.feats(d); b = core.feats(d2)
            check("특징 미래참조", eqnan(a["F"][:cut], b["F"]), f"{tk} {iv} {cut}")
            check("구간 미래참조", eqnan(a["B"][:cut], b["B"]), f"{tk} {iv} {cut}")
            check("ok 미래참조", eqnan(a["ok"][:cut], b["ok"]), f"{tk} {iv} {cut}")
            for i in (0, 1, 2, 3, 5, 6): check("꼭짓점·피보나치 미래참조", eqnan(a["zz"][i][:cut], b["zz"][i]), f"{tk} {iv} {cut} {i}")
            # 피보나치 끝점은 시작 꼭짓점 뒤 그 봉까지의 극값이어야 한다
            t = cut - 1; li, ei, lp, ep = b["zz"][2][t], b["zz"][6][t], b["zz"][0][t], b["zz"][5][t]
            if li >= 0 and ei >= 0:
                check("피보나치 끝점 = 그때까지 극값", li <= ei <= t and (abs(ep - d["l"][li:cut].min()) < 1e-9 if lp > ep else abs(ep - d["h"][li:cut].max()) < 1e-9), f"{tk} {iv} {cut}")
            check("POC 미래참조", eqnan(a["poc"][:cut], b["poc"]), f"{tk} {iv} {cut}")
            check("꼭짓점 확정", all(p[0] > p[1] for p in a["zz"][4]), f"{tk} 꼭짓점은 뒤 봉에서만 확정")


def test_touch_lines():
    """표시용 고점선·저점선(chan.py): 닿은 횟수, 깨진 봉, 미래 봉을 쓰지 않는지. 원본 시세로 직접 다시 센다."""
    import chan
    G = core.groups(); nline = 0
    for key in G:
        for tk, _, _ in G[key][:5]:
            d = core.load(tk, key[1]); n = len(d["c"])
            if n < 600: continue
            for m in (n, n - 11, n - 45):
                h, l, c, v = d["h"][:m], d["l"][:m], d["c"][:m], d["v"][:m]; t = m - 1; atr = chan.atr14(h, l, c)
                A0 = chan.analyze(h, l, c, v)
                # 뒤에 엉뚱한 봉을 붙인 배열에서 앞부분만 넘겨도(=미래가 달라도) 결과가 같아야 한다
                A1 = chan.analyze(np.r_[h, h[-1] * 5][:m], np.r_[l, l[-1] / 5][:m], np.r_[c, c[-1] * 3][:m], np.r_[v, 1.0][:m])
                check("선 미래참조", json.dumps(A0, sort_keys=True, default=float) == json.dumps(A1, sort_keys=True, default=float), f"{tk} {m}")
                for z in A0["lines"]:
                    nline += 1; arr = h if z["kind"] == "고점선" else l; dr = 1 if z["kind"] == "고점선" else -1; tag = f"{tk} {key[1]} {m}"
                    g = (z["p1"] - z["p0"]) / (z["i1"] - z["i0"]); line = lambda x: z["p0"] + g * (x - z["i0"])
                    check("닿은 횟수", z["n"] == len(z["touch"]) >= (2 if z.get("tent") else 3), tag)      # 잠정 선은 두 점
                    check("닿은 점은 확정된 꺾인 점", all(m - 90 <= i <= t - 3 and ((arr[i] == arr[i - 3:i + 4].max()) if dr > 0 else (arr[i] == arr[i - 3:i + 4].min())) for i in z["touch"]), tag)
                    check("닿은 점 거리", all(abs(arr[i] - line(i)) <= 0.35 * atr[i] + 1e-6 * arr[i] for i in z["touch"]), tag)
                    x = np.arange(z["i0"] + 1, m); out = (c[x] - line(x)) * dr > 0.25 * atr[x] + 1e-9 * c[x]
                    first = int(x[np.argmax(out)]) if out.any() else None
                    check("깨진 봉", (z["brk"]["i"] if z["brk"] else None) == first, f"{tag} {z['brk'] and z['brk']['i']} {first}")
                    if first is not None: check("깨지기 전 닿음·최근 깨짐", max(z["touch"]) < first and (z.get("old") or t - first <= 20), tag)
    check("선 검사 표본", nline > 5, f"{nline}")


def test_pool_and_knn():
    key = ("지수·ETF", "1d") if ("지수·ETF", "1d") in core.groups() else list(core.groups())[0]
    pool = core.Pool(*key)
    check("후보 정렬", bool((np.diff(pool.rdy) >= 0).all()))
    hm = pool.H[-1]
    for i in np.linspace(0, len(pool.X) - 1, 200).astype(int):       # 후보의 결과 시각 = 그 봉에서 가장 긴 기간 뒤의 봉
        it = pool.items[pool.ci[i]]; lag = 86400 if (key == ("지수·ETF", "1d") and not core.is_kr(it["tk"])) else 0      # 섞인 묶음에서는 미국 후보를 하루 늦춘다
        check("ready 시각", it["ts"][pool.ri[i] + hm] + lag == pool.rdy[i]); check("후보 시각", it["ts"][pool.ri[i]] == pool.ts[i])
    it = pool.items[0]; F = it["ft"]["F"]; rows = np.where(it["ft"]["ok"])[0][::97][:40]
    T = it["ts"][rows]; npref = np.searchsorted(pool.rdy, T, "right")
    I, D = pool.knn(F[rows], npref, core.weight_vec(), 50)
    for q in range(len(rows)):
        v = I[q] >= 0
        check("이웃은 결과가 이미 나온 봉만", bool((pool.rdy[I[q][v]] <= T[q]).all()), f"q{q}")
        check("거리 오름차순", bool((np.diff(D[q][v]) >= -1e-5).all()))
    # 무작위로 직접 계산한 것과 견줌
    q = len(rows) - 1; wv = core.weight_vec(); d2 = (((pool.X[:npref[q]] - F[rows[q]]) * wv) ** 2).sum(1)
    if npref[q] > 60: check("가장 가까운 이웃", abs(np.sort(d2)[0] - D[q][0]) < 1e-3, f"{np.sort(d2)[0]} {D[q][0]}")


def test_cluster():
    b = np.array([[1, 1, 1, 2, 3, 3, 9, 9]]); val = np.ones_like(b, bool); val[0, 6:] = False
    w, neff = core.cluster_weights(b, val)
    check("겹침 제거 실질 표본", abs(neff[0] - 3) < 1e-9, str(neff)); check("가중치 합", abs(w.sum() - 1) < 1e-9)
    check("묶음별 같은 무게", abs(w[0, :3].sum() - 1 / 3) < 1e-9 and abs(w[0, 3] - 1 / 3) < 1e-9 and w[0, 6] == 0)
    w0 = np.full(10, 0.1); up = np.arange(10) < 3; t = core.tilt(w0, up, 0.6)
    check("무게 조정", abs(t[up].sum() - 0.6) < 1e-9 and abs(t.sum() - 1) < 1e-9)
    x = np.random.default_rng(0).normal(size=(5, 200)); ww = np.full((5, 200), 1 / 200)
    check("분위수", np.abs(core.wq_rows(x, ww, [0.5])[:, 0] - np.median(x, 1)).max() < 0.05)


def test_mixed_pool_lag():
    """지수·ETF 묶음: 한국 지수 질의에, 같은 날짜에 끝나는 미국 후보가 들어가면 안 된다."""
    key = ("지수·ETF", "1d")
    if key not in core.groups(): return
    pool = core.Pool(*key); kr = [k for k, d in enumerate(pool.items) if core.is_kr(d["tk"])]
    if not kr: return
    d = pool.items[kr[0]]; hm = pool.H[-1]
    for t in np.linspace(core.WARM + 500, len(d["c"]) - 1, 50).astype(int):
        N = int(np.searchsorted(pool.rdy, d["ts"][t], "right")); us = np.array([not core.is_kr(pool.items[c]["tk"]) for c in pool.ci[:N]])
        if us.any():
            end = np.array([pool.items[c]["ts"][r + hm] for c, r in zip(pool.ci[:N][us], pool.ri[:N][us])])
            check("미국 후보의 결과는 질의 날짜보다 앞", bool((end < d["ts"][t]).all()), str(t))


def test_own_counts():
    """종목 자체 횟수: 모든 봉에서 세고, i 번 봉까지의 값은 뒤 자료를 붙여도 바뀌지 않는다."""
    tk = core.groups()[list(core.groups())[0]][0][0]; iv = list(core.groups())[0][1]; d = core.load(tk, iv); H = core.HZ[iv][0]
    cn, cu = core.own_counts(d, H); r = core.labels(d, H)
    check("횟수 = 결과 있는 봉 수", cn[-1] == np.isfinite(r).sum() and cu[-1] == (r[np.isfinite(r)] > 0).sum())
    m = len(d["c"]) - 300; d2 = {a: (b[:m] if isinstance(b, np.ndarray) else b) for a, b in d.items()}; cn2, cu2 = core.own_counts(d2, H)
    check("앞부분만으로 센 값과 같음", cn2[-1] == cn[m - 1 - H] and cu2[-1] == cu[m - 1 - H], f"{cn2[-1]} {cn[m - 1 - H]}")


def test_labels():
    d = dict(c=np.arange(1.0, 31.0), brk=np.zeros(30, bool)); d["brk"][10] = True
    r = core.labels(d, 5)
    check("끊김을 지나는 수익률 제외", np.isnan(r[5:10]).all() and np.isfinite(r[10]) and np.isfinite(r[4]) and np.isnan(r[25:]).all())


def test_json(path):
    R = json.loads(Path(path).read_text(encoding="utf8"))
    for k in ("made", "valid", "charts"): check("최상위 키", k in R, k)
    for k in ("rows", "calib", "note"): check("valid 키", k in R["valid"], k)
    okcell = {(r["group"], r["iv"], r["h"]): r["ok"] for r in R["valid"]["rows"]}
    tol = 2e-4
    for c in R["charts"]:
        cid = c["id"]; iv = c["iv"]; Hs = core.HZ[iv]; hm = Hs[-1]
        for k in ("id", "tk", "name", "group", "tv", "iv", "asof", "last", "cur", "levels", "state", "pred", "fan", "analogs", "paths"): check("차트 키", k in c, f"{cid} {k}")
        n = len(c["cur"]["t"])
        for k in ("o", "h", "l", "c", "v", "ma10", "ma20", "ma60", "ma200", "bbu", "bbl", "rsi", "macd", "sig", "hist"): check("cur 길이", len(c["cur"][k]) == n, f"{cid} {k}")
        check("pred 기간", [p["h"] for p in c["pred"]] == list(Hs), cid)
        for q in ("q10", "q25", "q50", "q75", "q90"): check("fan 길이", len(c["fan"][q]) == hm, cid)
        for s in range(hm): check("fan 순서", c["fan"]["q10"][s] <= c["fan"]["q25"][s] <= c["fan"]["q50"][s] <= c["fan"]["q75"][s] <= c["fan"]["q90"][s], f"{cid} {s}")
        for p in c["pred"]:
            H = p["h"]; tag = f"{cid} h{H}"
            check("up+dn=1", abs(p["up"] + p["dn"] - 1) < tol, tag)
            check("범위", 0 <= p["lo"] <= p["up"] <= p["hi"] <= 1, tag)
            check("분위수 순서", p["q10"] <= p["q25"] <= p["q50"] <= p["q75"] <= p["q90"], tag)
            check("확률과 가운데 값 방향", (p["up"] <= 0.5 or p["q50"] >= 0) and (p["up"] >= 0.5 or p["q50"] <= 0), f"{tag} up{p['up']} q50 {p['q50']}")
            check("fan 끝 = 분위수", abs(c["fan"]["q50"][H - 1] - p["q50"]) < 1e-9, tag)
            check("실질 표본 <= 표본", 1 <= p["neff"] <= p["n"], tag)
            check("등급 값", p["verdict"] in ("상승 우세", "하락 우세", "뚜렷하지 않음"), tag)
            if p["verdict"] != "뚜렷하지 않음":
                check("등급은 검증 통과 칸만", okcell.get((c["group"], iv, H)) is True, tag)
                check("등급 방향", (p["verdict"] == "상승 우세") == (p["up"] > 0.5 and p["up"] > p["base"]), tag)
            check("보합 비율", "flat" in p and -1e-9 <= p["flat"] <= p["dn"] + 1e-4, tag)
            pp = sum(r["pp"] for r in p["reasons"])
            if 0.035 < p["up"] < 0.965: check("기여 합 = 확률-평소", abs(pp / 100 - (p["up"] - p["base"])) < 0.004, f"{tag} {pp} {p['up'] - p['base']}")
            for r in p["reasons"]:
                for k in ("name", "pp", "text", "lean", "past", "pbase", "n", "neff", "sig", "book"): check("reason 키", k in r, f"{tag} {k}")
                d = r["past"] - r["pbase"]; check("lean 부호", r["lean"] == (0 if abs(round(d, 4)) < 0.005 else (1 if d > 0 else -1)), f"{tag} {r['name']}")
            pt = c["paths"].get(str(H), {}); wid = math.log1p(p["q75"]) - math.log1p(p["q25"])
            for nm, e in pt.items():
                check("캔들 길이", len(e["o"]) == len(e["h"]) == len(e["l"]) == len(e["c"]) == H, f"{tag} {nm}")
                check("캔들 고저", all(l <= min(o, cc) and h >= max(o, cc) for o, h, l, cc in zip(e["o"], e["h"], e["l"], e["c"])), f"{tag} {nm}")
            if "up" in pt: check("위 캔들 끝 > 1", pt["up"]["c"][-1] > 1, tag)
            if "dn" in pt: check("아래 캔들 끝 < 1", pt["dn"]["c"][-1] < 1, tag)
            if "mid" in pt:
                e = math.log(pt["mid"]["c"][-1]); q = math.log1p(p["q50"])
                ce = pt["mid"]["c"][-1] - 1
                check("가운데 캔들 끝 방향", ((ce > 0) if p["q50"] > 0 else (ce < 0) if p["q50"] < 0 else abs(ce) <= 0.003 + 1e-9) and (ce <= 0 if p["up"] < 0.5 else ce >= 0 if p["up"] > 0.5 else True), f"{tag} end {e:.4f} q50 {q:.4f} up {p['up']}")
        for z in c["levels"]["lines"]:
            if z["kind"] in ("고점선", "저점선"):
                check("선 필드", z["n"] == len(z["touch"]) >= (2 if z.get("tent") else 3) and all(0 <= i <= n - 4 for i in z["touch"]) and 0 <= z["i0"] < z["i1"] <= n - 1, cid)
                if z["brk"]: check("선 깨짐 위치", max(z["touch"]) < z["brk"]["i"] <= n - 1 and (z.get("old") or n - 1 - z["brk"]["i"] <= 20), cid)      # old = 다른 선이 없어 보여 주는 옛 깨진 선
        L = c["levels"].get("long")
        if c["iv"] in ("1d", "4h", "1h") and check("장기 보기 있음", bool(L) and len(L["t"]) == len(L["c"]) == len(L["h"]) == len(L["l"]) == len(L["o"]) <= 156, cid):
            for z in L["lines"]:
                nL = len(L["c"])
                check("장기 선 필드", z["n"] == len(z["touch"]) >= (2 if z.get("tent") else 3) and all(0 <= i <= nL - 4 for i in z["touch"]) and "c0" in z and abs(z["c1"] - z["now"]) <= abs(z["now"]) * 1e-3, cid)
                if z["brk"]: check("장기 선 깨짐 위치", max(z["touch"]) < z["brk"]["i"] <= nL - 1 and (z.get("old") or nL - 1 - z["brk"]["i"] <= 26), cid)
        if c["levels"].get("fibFrom"): check("피보나치 순서", c["levels"]["fibFrom"]["i"] <= c["levels"]["fibTo"]["i"], cid)
        check("닮은 사례 수", 1 <= len(c["analogs"]) <= 6, cid); seen = []
        for a in c["analogs"]:
            check("닮은 날 = 1", abs(a["c"][a["pre"]] - 1) < 1e-9, cid); check("닮은 사례 길이", len(a["c"]) == a["pre"] + 1 + hm == len(a["o"]) == len(a["h"]) == len(a["l"]), cid)
            check("sim 범위", 0 <= a["sim"] <= 100, cid); seen.append(a["date"])
        ts = sorted(np.array(seen, dtype="datetime64[s]").astype(np.int64))
        check("닮은 사례 시기 겹침 없음", all(b - a >= core.BUCKET[iv] for a, b in zip(ts, ts[1:])), cid)
        pl = c.get("plan")
        if check("plan 있음", bool(pl) and "pull" in pl and "brk" in pl, cid) and pl.get("atr"):
            check("plan 누수 없음(쓴 과거의 결과가 지금 봉 이전)", pl["until"] <= c["asof"], f"{cid} {pl['until']} {c['asof']}")
            for kind in ("pull", "brk"):
                q = pl[kind]
                if q["entry"] is None: check("plan 못 만든 까닭", bool(q["basis"]), cid); continue
                check("plan 순서 손절<진입<목표1", 0 < q["stop"] < q["entry"] < q["t1"] and (q["t2"] is None or q["t2"] > q["t1"]), f"{cid} {kind}")
                check("plan 손익비", abs(q["rr"] - (q["t1"] - q["entry"]) / (q["entry"] - q["stop"])) <= (2e-3 + 3e-6 * q["entry"] / (q["entry"] - q["stop"])) * q["rr"] + 1e-4 and q["rr"] > 0, f"{cid} {kind} {q['rr']}")
                check("plan 위험%", abs(q["risk_pct"] - (q["entry"] - q["stop"]) / q["entry"]) <= 1e-4, f"{cid} {kind}")
                check("plan 진입 위치", (q["entry"] <= c["last"] * (1 + 1e-6)) if kind == "pull" else (q["entry"] >= c["last"] * (1 - 1e-6)), f"{cid} {kind}")
                check("plan 까닭", all(q["why"].get(x) for x in ("entry", "stop", "t1")) and (q["t2"] is None or q["why"].get("t2")), f"{cid} {kind}")
                st = q["stat"]
                if check("plan 빈도 있음", st is not None and 0 <= st["fill"] <= 1, f"{cid} {kind}") and st["n"] > 0:
                    check("plan 빈도 합=1", abs(st["win"] + st["lose"] + st["open"] - 1) < 2e-3, f"{cid} {kind}")
                    check("plan ev 범위", -1 < st["ev"] < 10 and st["bars"] >= 0, f"{cid} {kind}")
    raw = Path(path).read_bytes(); gz = len(gzip.compress(raw, 6))
    if gz > 20e6: print(f"알림: gzip 크기가 목표 20MB 를 넘음({gz / 1e6:.1f}MB)")
    check("크기(gzip 32MB 이하)", gz <= 32e6, f"{gz / 1e6:.1f}MB")
    return len(R["charts"]), len(raw) / 1e6, gz / 1e6


def test_plan():
    """plan.py: 묶기, 계획 규칙, 체결·손절·목표 판정."""
    import plan
    cs = [(100, "a", "both"), (100.4, "b", "both"), (100.6, "c", "both"), (97, "d", "both"), (102.5, "20일선", "both"), (104, "고점선(3번 닿음)", "res"), (110, "최근 120일 최고가", "both")]      # 102.5 는 근거 하나뿐인 약한 저항
    cl = plan.cluster(cs, 1.0)
    check("묶기", [round(v, 2) for v, _ in cl] == [97, 100.2, 100.6, 102.5, 104, 110] and cl[1][1] == ["a", "b"], str(cl))
    pl = plan.make(101.5, 1.0, cs, cost=0.0005)
    check("눌림 진입 = 가장 가까운 지지", abs(pl["pull"]["entry"] - 100.6) < 1e-9 and abs(pl["pull"]["stop"] - 99.6) < 1e-9, str(pl["pull"]))
    check("눌림 목표 = 진입 위 가장 가까운 강한 저항, 약한 저항은 도중 목록", abs(pl["pull"]["t1"] - 104) < 1e-9 and abs(pl["pull"]["t2"] - 110) < 1e-9 and [m["p"] for m in pl["pull"]["mid"]] == [102.5], str(pl["pull"]))
    check("돌파 진입 = 저항 + 0.25 ATR", abs(pl["brk"]["entry"] - 104.25) < 1e-9 and abs(pl["brk"]["stop"] - 103.25) < 1e-9 and abs(pl["brk"]["t1"] - 110) < 1e-9, str(pl["brk"]))
    p2 = plan.make(100.3, 1.0, [(99.0, "z", "both"), (100.2, "a", "both")], cost=0.0005)
    check("현재가 부근 지지 -> 현재가 진입, 손절 아래 지지 밑으로", p2["pull"]["entry"] == 100.3 and abs(p2["pull"]["stop"] - 98.5) < 1e-9, str(p2["pull"]))
    p3 = plan.make(100.0, 1.0, [(90.0, "x", "both")], cost=0.0005)
    check("가까운 지지 없음", abs(p3["pull"]["entry"] - 99) < 1e-9 and abs(p3["pull"]["stop"] - 98) < 1e-9 and abs(p3["pull"]["t1"] - 101) < 1e-9 and p3["brk"]["entry"] is None, str(p3))
    A = lambda *rows: np.array(rows, float)
    # 경로 4개: (1) 닿고 목표, (2) 닿은 봉에서 손절, (3) 안 닿음, (4) 같은 봉에서 손절·목표 모두 -> 손절
    O = A([1.00, 0.99, 1.00, 1.03], [1.00, 0.99, 0.95, 0.95], [1.01, 1.02, 1.03, 1.04], [1.00, 0.985, 0.99, 0.99])
    H = A([1.01, 1.00, 1.03, 1.06], [1.00, 0.99, 0.96, 0.96], [1.02, 1.03, 1.04, 1.05], [1.00, 0.99, 1.06, 1.00])
    L = A([0.99, 0.975, 0.99, 1.02], [0.99, 0.94, 0.94, 0.94], [1.00, 1.01, 1.02, 1.03], [0.99, 0.975, 0.95, 0.98])
    C = A([1.00, 0.99, 1.02, 1.05], [0.99, 0.95, 0.95, 0.95], [1.01, 1.02, 1.03, 1.04], [0.99, 0.985, 0.99, 0.99])
    f, r, ret, bars, _fp = plan.sim("pull", 0.98, 0.96, 1.05, O, H, L, C, 0.0)
    check("눌림 판정", list(f) == [True, True, False, True] and list(r[[0, 1, 3]]) == [1, -1, -1], f"{f} {r}")
    check("눌림 수익률", abs(ret[0] - (1.05 / 0.98 - 1)) < 1e-9 and abs(ret[1] - (0.96 / 0.98 - 1)) < 1e-9 and abs(ret[3] - (0.96 / 0.98 - 1)) < 1e-9 and bars[0] == 2 and bars[1] == 0, f"{ret} {bars}")
    # 돌파: 종가가 1.02 위에서 끝난 다음 봉 시가에 체결
    f, r, ret, bars, _fp = plan.sim("brk", 1.02, 1.00, 1.045, O, H, L, C, 0.001)
    check("돌파: 높이 뛰어 시작하면 안 삼", not f.any(), f"{f}")
    f, r, ret, bars, _fp = plan.sim("brk", 1.02, 0.97, 1.045, O, H, L, C, 0.001)
    check("돌파 판정", list(f) == [False, False, True, False] and r[2] == 1 and abs(ret[2] - (1.045 / 1.04 - 1 - 0.001)) < 1e-9, f"{f} {r} {ret}")
    f, r, ret, bars, _fp = plan.sim("pull", 1.0, 0.985, 1.2, O, H, L, C, 0.0, now=True)
    check("현재가 진입: 모두 체결, 끝까지 가면 끝 종가", f.all() and r[2] == 0 and abs(ret[2] - 0.04) < 1e-9 and r[0] == -1, f"{r} {ret}")
    st = plan.stat("pull", 0.98, 0.96, 1.05, (O, H, L, C), np.ones(4) / 4, np.array([1, 2, 3, 4]), 0.0)
    check("요약", abs(st["fill"] - 0.75) < 1e-9 and abs(st["win"] - 1 / 3) < 1e-9 and abs(st["lose"] - 2 / 3) < 1e-9 and st["n"] == 3, str(st))


if __name__ == "__main__":
    test_no_lookahead(); test_touch_lines(); test_pool_and_knn(); test_cluster(); test_labels(); test_plan(); test_mixed_pool_lag(); test_own_counts()
    p = HERE / "result.json"
    if not p.exists(): p = HERE / "result_sample.json"
    n, mb, gz = test_json(p)
    print(f"{p.name}: 차트 {n}개, {mb:.1f}MB (gzip {gz:.1f}MB)")
    if fails:
        print("실패", len(fails)); [print(" -", f) for f in fails[:40]]; sys.exit(1)
    print("모두 통과")
