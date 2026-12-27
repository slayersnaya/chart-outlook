"""추세선·채널 읽기(표시용, 확률 계산에는 쓰지 않음).

규칙(모든 종목·봉에 똑같이 적용):
- 꺾인 점 = 좌우 k봉보다 높은 고가(낮은 저가). 마지막 k봉은 아직 확정이 아니라 쓰지 않는다.
- 선 = 꺾인 점 두 개(간격 gap봉 이상)를 이은 직선. 본 차트는 일반 가격, 장기 보기는 로그 가격(일정 비율).
- 닿음 = 꺾인 점이 선에서 0.35 ATR 이내. 깨짐 = 종가가 선을 0.25 ATR 넘게 벗어난 첫 봉.
- 깨지기 전까지 3번 이상 닿은 선만 쓴다. 자격 있는 선이 없으면 아무것도 돌려주지 않는다.
- 마지막 봉까지의 자료만 쓴다(미래 봉 없음).
"""
import numpy as np
import pandas as pd

TCH, BK = 0.35, 0.25


def atr14(h, l, c):
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    a = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().to_numpy().copy()
    a[:14] = np.nan
    return a


def _break_info(z, W, c, v, dr):
    """선이 깨진 봉에서 무슨 일이 있었고 그 뒤 어떻게 됐는지. W = 선 계산에 쓴 (고가, 저가, 종가, ATR): 로그 선이면 로그 값."""
    h, l, cw, atr = W
    b = z["brk_i"]; n = len(c); t = n - 1; g = z["slope"]; A = z["i0"]
    L = lambda i: z["w0"] + g * (i - A)
    v0 = v[max(0, b - 20):b]; vm = float(np.mean(v0)) if len(v0) and np.mean(v0) > 0 else 0.0
    out = dict(i=int(b), dir=int(dr), chg=float(c[b] / c[b - 1] - 1), gap=bool(l[b] > h[b - 1] if dr > 0 else h[b] < l[b - 1]),
               volr=(float(v[b] / vm) if vm > 0 and v[b] > 0 else None), over=float((cw[b] - L(b)) * dr / atr[b]),
               since=float(c[t] / c[b] - 1), ret=None, fail=None)
    for m in range(b + 1, n):                     # 깨진 뒤 선까지 되돌아와 확인(되돌림)했는가, 다시 반대쪽으로 넘어갔는가(실패)
        if out["ret"] is None and ((l[m] if dr > 0 else h[m]) - L(m)) * dr <= TCH * atr[m]: out["ret"] = int(m)
        if (cw[m] - L(m)) * dr < -BK * atr[m]: out["fail"] = int(m); break
    return out


SEP, MAJ, WICK, GAPMAX, EXT, WIDE = 5, 10, 1.5, 0.7, 1.5, 8.0
SPANMIN, APEXK = 13, 1.5
TENT_OLD, TENT_FAR = 6, 3.0      # 잠정 선: 두 번째 점이 6봉 이상 지났고, 선이 지금 가격에서 3 ATR 안일 때만
LOGFAR, LOGWIDE = 0.40, 0.47      # 로그 선: 현재가에서 약 ±50% 넘게 떨어진 선은 살아 있다고 보지 않고, 폭이 60% 넘는 두 선은 한 모양으로 묶지 않는다


def analyze(h, l, c, v, W=90, k=3, gap=8, far=4.0, old=20, log=False, recent=None):
    """-> dict(lines=[...], shape=이름|None, now=현재 채널|None). 번호는 넘겨받은 배열 기준.
    log=True 면 로그 가격에서 직선(= 일정한 비율로 오르내리는 선)을 긋는다. 긴 기간에는 이쪽이 맞다.
    추가 조건(손으로 긋는 선에 가깝게):
    - 닿은 점끼리 SEP봉 이상 떨어져야 따로 센다(붙은 봉은 1번).
    - 선의 두 기준점 중 하나는 좌우 MAJ봉 안에서 가장 높은(낮은) 큰 꼭짓점.
    - 선 구간 안에서 꼬리가 선을 WICK ATR 넘게 뚫었으면 버린다.
    - 닿은 점 사이 가장 큰 빈칸이 닿은 구간의 GAPMAX 배를 넘으면 버린다(한쪽에 몰린 선).
    - 마지막 닿은 뒤 지금까지가 닿은 구간의 EXT 배를 넘으면 버린다(짧게 닿고 길게 늘인 선).
    - 살아 있는 선은 마지막으로 닿은 지 recent봉 이내."""
    h, l, c, v = (np.asarray(x, float) for x in (h, l, c, v))
    n = len(c); t = n - 1; res = []; sw = {}
    if recent is None: recent = W // 2
    if n < 30: return dict(lines=[], shape=None, now=None)
    hw, lw, cw = (np.log(h), np.log(l), np.log(c)) if log else (h, l, c)
    px = (lambda x: float(np.exp(x))) if log else float
    atr = atr14(hw, lw, cw)
    if not atr[t] == atr[t]: return dict(lines=[], shape=None, now=None)
    a0 = max(k, n - W, 14); Wk = (hw, lw, cw, atr)
    for kind, arr, dr in (("고점선", hw, 1), ("저점선", lw, -1)):
        ext = (lambda i, m: arr[i] == arr[max(i - m, 0):i + m + 1].max()) if dr > 0 else (lambda i, m: arr[i] == arr[max(i - m, 0):i + m + 1].min())
        pv = [i for i in range(a0, n - k) if ext(i, k)]; mj = {i for i in pv if ext(i, MAJ)}
        sw["hi" if dr > 0 else "lo"] = [[int(i), px(arr[i])] for i in sorted(mj)[-2:]]      # 최근 큰 고점(저점) 두 개: 선이 없을 때도 흐름을 말해 주려고
        cands = []
        for ia, A in enumerate(pv):
            for B in pv[ia + 1:]:
                if B - A < gap or not (A in mj or B in mj): continue
                g = (arr[B] - arr[A]) / (B - A); x = np.arange(A + 1, n); ln = arr[A] + g * (x - A)
                o_ = (cw[x] - ln) * dr > BK * atr[x]
                br = int(x[np.argmax(o_)]) if o_.any() else None
                if br is not None and br <= B: continue
                end = br if br is not None else n
                m_ = x < end
                if ((arr[x[m_]] - ln[m_]) * dr > WICK * atr[x[m_]]).any(): continue
                tc = []
                for i in pv:
                    if not (A <= i < end): continue
                    dv = abs(arr[i] - (arr[A] + g * (i - A)))
                    if dv > TCH * atr[i]: continue
                    if tc and i - tc[-1][0] < SEP:
                        if dv < tc[-1][1]: tc[-1] = (i, dv)
                    else: tc.append((i, dv))
                tc = [int(i) for i, _ in tc]
                if len(tc) < 3 or len(set(tc) & mj) < 2: continue      # 큰 꼭짓점 2개 이상에 닿아야 한다
                span = tc[-1] - tc[0]
                if span < SPANMIN: continue
                if max(np.diff(tc)) > GAPMAX * span or (end - 1 - tc[-1]) > EXT * span: continue
                now = arr[A] + g * (t - A)
                if not log and now <= 0: continue
                if br is None and (abs(now - cw[t]) > (min(far * atr[t], LOGFAR) if log else far * atr[t]) or t - tc[-1] > recent): continue
                stale = br is not None and t - br > old      # 오래전에 깨진 선: 다른 선이 하나도 없을 때만 흐리게 보여 준다
                e = br if br is not None else t
                cands.append(dict(kind=kind, i0=int(A), p0=px(arr[A]), i1=int(e), p1=px(arr[A] + g * (e - A)), touch=tc, n=len(tc), nmaj=len(set(tc) & mj), stale=bool(stale),
                                  bars=int(end - 1 - A), now=px(now), slope=float(g), w0=float(arr[A]), wnow=float(now),
                                  sl=float(np.expm1(g) if log else g / now), brk_i=br, log=bool(log)))
        cands.sort(key=lambda z: (-z["nmaj"], -z["n"], -z["bars"], z["i0"]))
        keep = []
        for z in cands:
            if any(abs(z["wnow"] - y["wnow"]) <= 0.5 * atr[t] and len(set(z["touch"]) & set(y["touch"])) >= 2 for y in keep): continue
            keep.append(z)
        live = [z for z in keep if z["brk_i"] is None][:1]
        dall = sorted([z for z in keep if z["brk_i"] is not None], key=lambda z: (-z["brk_i"], -z["nmaj"], -z["n"]))
        dead = [z for z in dall if not z["stale"]][:1]; stl = [z for z in dall if z["stale"]][:1]      # 가장 최근에 깨진 선
        if not live:      # 세 번 닿은 살아 있는 선이 없으면: 큰 꼭짓점 두 개를 이은 잠정 선(2번 닿음) 하나를 흐리게 보여 준다
            tn = []; mjs = sorted(mj)
            for ia, A in enumerate(mjs):
                for B in mjs[ia + 1:]:
                    if B - A < gap or t - B > recent or t - B < TENT_OLD: continue      # 두 번째 점이 방금 찍힌 꼭짓점이면 지금 가격이 선 근처인 것이 당연하므로 그리지 않는다
                    g = (arr[B] - arr[A]) / (B - A); x = np.arange(A + 1, n); ln = arr[A] + g * (x - A)
                    if ((cw[x] - ln) * dr > BK * atr[x]).any() or ((arr[x] - ln) * dr > WICK * atr[x]).any(): continue
                    now = arr[A] + g * (t - A)
                    if abs(now - cw[t]) > (min(TENT_FAR * atr[t], LOGFAR) if log else TENT_FAR * atr[t]) or (t - B) > EXT * (B - A): continue
                    tn.append(dict(kind=kind, i0=int(A), p0=px(arr[A]), i1=int(t), p1=px(now), touch=[int(A), int(B)], n=2, nmaj=2, bars=int(t - A), now=px(now),
                                   slope=float(g), w0=float(arr[A]), wnow=float(now), sl=float(np.expm1(g) if log else g / now), brk_i=None, log=bool(log), tent=True))
            tn.sort(key=lambda z: (-z["touch"][1], -z["bars"])); live = tn[:1]
        if not live and not dead: dead = stl      # 살아 있는 선도, 잠정 선도, 최근에 깨진 선도 없으면 가장 최근에 깨진 옛 선 하나
        for z in live + dead:
            z["brk"] = _break_info(z, Wk, c, v, dr) if z["brk_i"] is not None else None
            z.pop("brk_i")
            if not z.pop("stale", False): z.pop("stale", None)
            else: z["old"] = True
            res.append(z)
    up = next((z for z in res if z["kind"] == "고점선" and z["brk"] is None and not z.get("tent")), None)      # 모양·현재 채널은 세 번 닿은 선끼리만
    lo = next((z for z in res if z["kind"] == "저점선" and z["brk"] is None and not z.get("tent")), None)
    shape = None; now = None
    if up and lo and up["wnow"] > lo["wnow"]:
        wd = up["wnow"] - lo["wnow"]; L = t - min(up["touch"][0], lo["touch"][0])
        u = up["slope"] * L / wd; w = lo["slope"] * L / wd; f = 0.25          # 본 구간 동안 선이 움직인 양 ÷ 지금 폭. 0.25 미만 차이는 같은 기울기로 본다
        if wd <= (min(WIDE * atr[t], LOGWIDE) if log else WIDE * atr[t]):                                             # 폭이 8 ATR 을 넘는 두 선은 한 모양으로 묶지 않는다
            if abs(u - w) < f: m = (u + w) / 2; shape = "박스" if abs(m) < f else "상승 채널" if m > 0 else "하락 채널"
            elif u < w and wd / (lo["slope"] - up["slope"]) > APEXK * L:      # 좁아지긴 하지만 만나는 점이 모양 길이의 1.5배보다 멀면 채널로 부른다
                m = (u + w) / 2; shape = ("박스" if abs(m) < f else "상승 채널" if m > 0 else "하락 채널") + "(조금 좁아짐)"
            elif u < w: shape = "상승 쐐기" if (u > f and w > f) else "하락 쐐기" if (u < -f and w < -f) else "삼각 수렴"
            else: shape = "확대형"
        dg = lo["slope"] - up["slope"]
        apex = wd / dg if dg > 0 else None           # 두 선이 만나는 데까지 남은 봉 수
        now = dict(up=up["now"], lo=lo["now"], pos=float((cw[t] - lo["wnow"]) / wd), width=float(up["now"] / lo["now"] - 1), watr=float(wd / atr[t]),
                   apex=(float(apex) if apex is not None and apex < 400 else None))
    for z in res:
        for ky in ("slope", "w0", "wnow"): z.pop(ky)
    return dict(lines=res, shape=shape, now=now, swing=sw)


LONG = {"1d": "1w", "4h": "1d", "1h": "4h"}


def long_view(ts, o, h, l, c, v, iv, coin, ncur, NB=156):
    """굵게 묶은 봉으로 본 장기 선. ts = 초 단위 시각. ncur = 본 차트에 보이는 봉 수(선을 본 차트에도 긋기 위한 좌표용)."""
    big = LONG[iv]
    idx = pd.to_datetime(np.asarray(ts, np.int64), unit="s")
    rule = ("W-SUN" if coin else "W-FRI") if big == "1w" else "1D" if big == "1d" else "4h"
    s = pd.DataFrame(dict(o=o, h=h, l=l, c=c, v=v, n=1.0, last=np.arange(len(c), dtype=float)), index=idx)
    g = s.resample(rule, label="right", closed="right" if big == "1w" else "left")
    r = g.agg(dict(o="first", h="max", l="min", c="last", v="sum", n="sum", last="max")).dropna(subset=["c"])
    r = r.iloc[-(NB + 30):]
    a = analyze(r["h"].values, r["l"].values, r["c"].values, r["v"].values, W=NB, far=4.0, old=26, log=True, recent=52)
    cut = max(0, len(r) - NB); m = len(r); last = r["last"].values
    # 본 차트 좌표: 묶은 봉 j의 끝 = 그 봉에 든 마지막 작은 봉. 작은 봉 i의 위치를 묶은 봉 번호로 바꿔 선 값을 구한다.
    def at(z, i):
        j = int(np.searchsorted(last, i)); j = min(j, m - 1)
        prev = last[j - 1] if j > 0 else last[j] - r["n"].values[j]
        x = j - 1 + (i - prev) / max(last[j] - prev, 1.0)
        sl = (np.log(z["p1"]) - np.log(z["p0"])) / (z["i1"] - z["i0"]) if z["i1"] != z["i0"] else 0.0      # 장기 선은 로그 직선
        return float(np.exp(np.log(z["p0"]) + sl * (x - z["i0"])))
    n = len(c)
    for z in a["lines"]:
        z["c0"] = at(z, n - ncur); z["c1"] = at(z, n - 1)
        if z["brk"]: z["cb"] = int(last[z["brk"]["i"]] - (n - ncur))          # 깨진 봉이 본 차트의 몇 번째 봉인가(음수면 화면 밖)
        for key in ("i0", "i1"): z[key] -= cut
        z["touch"] = [i - cut for i in z["touch"]]
        if z["brk"]:
            for key in ("i", "ret", "fail"):
                if z["brk"][key] is not None: z["brk"][key] -= cut
    swg = {k_: [[i - cut, p_] for i, p_ in v_ if i - cut >= 0] for k_, v_ in (a.get("swing") or {}).items()}
    r = r.iloc[cut:]
    fmt = "%Y-%m-%d" if big in ("1w", "1d") else "%Y-%m-%d %H:%M"
    lab = (r.index - pd.Timedelta(days=1) if big == "1d" else r.index).strftime(fmt).tolist() if big != "1w" else [idx[int(i)].strftime(fmt) for i in r["last"].values]
    return dict(iv=big, t=lab, o=r["o"].tolist(), h=r["h"].tolist(), l=r["l"].tolist(), c=r["c"].tolist(), lines=a["lines"], shape=a["shape"], now=a["now"], swing=swg)
