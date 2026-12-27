"""선택 연구(앞 기간만): 3번 이상 닿은 고점선을 종가로 위로 돌파한 날, 저점선을 아래로 깬 날 뒤 5·20일 상승 비율이 평소와 다른가.
주식 일봉, 2016-12-31 까지(뒤 기간은 보지 않음). python study_break.py <조각 번호 0..3> -> tmp/break_<k>.json"""
import sys, json
import numpy as np, pandas as pd
import core, chan
k = int(sys.argv[1]); cut = pd.Timestamp("2016-12-31").value // 10**9; start = pd.Timestamp("2009-01-01").value // 10**9
G = core.groups(); tks = [x[0] for x in G[("미국", "1d")][::30]] + [x[0] for x in G[("한국", "1d")][::13]]
ev = []; base = []
for tk in tks[k::4]:
    d = core.load(tk, "1d"); m = int(np.searchsorted(d["ts"], cut, "right"))
    if m < 800: continue
    d = {a: (b[:m] if isinstance(b, np.ndarray) else b) for a, b in d.items()}; atr = core.feats(d)["atr"]; c = d["c"]; s = max(300, int(np.searchsorted(d["ts"], start)))
    r5 = core.labels(d, 5); r20 = core.labels(d, 20)
    for t in range(s, m - 20):
        if r5[t] == r5[t] and r20[t] == r20[t]: base.append((int(d["ts"][t] // (91 * 86400)), r5[t] > 0, r20[t] > 0))
        tl = chan.analyze(d["h"][max(0, t - 199):t + 1], d["l"][max(0, t - 199):t + 1], c[max(0, t - 199):t + 1], d["v"][max(0, t - 199):t + 1])["lines"]; off = max(0, t - 199)
        for z in tl:
            if z["brk"] and z["brk"]["i"] + off == t and r5[t] == r5[t] and r20[t] == r20[t]:
                ev.append((tk, int(d["ts"][t]), z["brk"]["dir"], z["n"], bool(r5[t] > 0), bool(r20[t] > 0)))
json.dump(dict(ev=ev, base=[[int(a), int(b), int(c_)] for a, b, c_ in base]), open(core.HERE / "tmp" / f"break_{k}.json", "w"))
print(k, len(ev), len(base))
