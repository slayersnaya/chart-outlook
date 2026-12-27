"""과거 어느 날에 서서 그 전 자료만으로 예측해 보고(walk-forward) 성적을 잰다. 주문·봇과 관계없음.
  python validate.py part <그룹> <봉> <조각>   조각: base | knn0 | knn1 | knn2 | pine   -> tmp/v_<그룹>_<봉>_<조각>.npz
  python validate.py front                     앞 기간만 보고 방법을 견준다 -> tmp/front.json
  python validate.py back "<방법 이름>"        고른 방법을 뒤 기간에서 한 번 확인 -> valid.json
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_k, "1")
import sys, json, time, math
import numpy as np, pandas as pd
from pathlib import Path
import core
from core import HZ, IND, FEATS, STATE

HERE = Path(__file__).resolve().parent; TMP = HERE / "tmp"; TMP.mkdir(exist_ok=True)
QS = {"1d": 5, "4h": 6, "1h": 12}                         # 적어도 몇 봉마다 한 번씩 예측해 보는지
MAXQ = 40000                                              # 한 그룹의 질의 수 상한(넘으면 더 성기게)
WVS = [(1.0, 1.0, True), (1.0, 0.0, True), (0.0, 1.0, True), (1.0, 1.0, False)]   # 거리 가중(지표 상태, 가격 경로, 장기 채널 특징을 넣는지)
NOLONG = [j for j, (k, _) in enumerate(IND) if k not in core.LONGF]
ALPHAS = (0.003, 0.03)                                    # 로지스틱 규제(×표본 수)
PINE = ["d20", "d60", "d200", "rsi", "macdh", "bbp", "vol1", "p5", "p21"]; PINE_K = 40; PINE_N = 5000
SPLIT = {"미국|1d": "2017-01-01", "한국|1d": "2017-01-01", "지수·ETF|1d": "2017-01-01", "코인|1d": "2023-01-01", "코인|4h": "2023-07-01", "코인|1h": "2025-01-01"}
BLOCK = {"1d": 91 * 86400, "4h": 14 * 86400, "1h": 7 * 86400}   # 부트스트랩 묶음(같은 시기는 통째로 뽑는다)
MS = (300, 1000, 3000, 10000)                          # 종목 자체 비율을 그룹 비율 쪽으로 당기는 세기(봉 수 단위)
NMIN = 3000


def fn(grp, iv, piece): return TMP / f"v_{grp.replace('·', '')}_{iv}_{piece}.npz"


def make_queries(pool):
    iv = pool.iv; hm = pool.H[-1]; per = []; tot = 0
    for k, d in enumerate(pool.items):
        if d["ft"] is None: continue
        n = len(d["c"]); idx = np.arange(core.WARM, n - hm)
        if len(idx) == 0: continue
        m = d["ft"]["ok"][idx].copy()
        for j in range(3): m &= np.isfinite(d["ret"][j][idx])
        idx = idx[m]; per.append((k, idx)); tot += len(idx)
    qs = max(QS[iv], int(math.ceil(tot / MAXQ)))
    K = []; I = []; T = []; R = []
    for k, idx in per:
        d = pool.items[k]; idx = idx[idx % qs == 0]
        K.append(np.full(len(idx), k)); I.append(idx); T.append(d["ts"][idx]); R.append(d["ts"][idx + hm])
    K, I, T, R = map(np.concatenate, (K, I, T, R)); o = np.argsort(T, kind="stable"); K, I, T, R = K[o], I[o], T[o], R[o]
    npref = np.searchsorted(pool.rdy, T, "right"); keep = npref >= NMIN
    return K[keep], I[keep], T[keep], R[keep], npref[keep], qs


def cond_rate(codes_pool, up_pool, codes_q, npref, bg, nmin=50):
    """질의 시점까지 결과가 나온 봉 가운데 같은 구간이었던 봉의 상승 비율. -> (Q×3, Q)"""
    rate = bg.copy(); cnt = np.zeros(len(codes_q), np.int64)
    for b in np.unique(codes_q):
        mk = codes_pool == b; cn = np.cumsum(mk); cu = np.cumsum(mk[:, None] * up_pool, 0)
        q = codes_q == b; c = cn[npref[q] - 1]; cnt[q] = c
        r = cu[npref[q] - 1] / np.maximum(c, 1)[:, None]
        rate[q] = np.where((c >= nmin)[:, None], r, bg[q])
    return rate, cnt


def ridge_logit(X, y, alpha, iters=8):
    n, p = X.shape; b = np.zeros(p + 1); Xb = np.c_[X, np.ones(n)]; R = np.eye(p + 1) * alpha * n; R[p, p] = 0
    for _ in range(iters):
        z = Xb @ b; pr = 1 / (1 + np.exp(-z)); w = np.maximum(pr * (1 - pr), 1e-6)
        H = (Xb * w[:, None]).T @ Xb + R; g = Xb.T @ (y - pr) - R @ b
        b = b + np.linalg.solve(H, g)
    return b


def own_all(pool, qk, qi):
    """종목 자체의 '평소 오른 비율'용 횟수: 풀에 뽑힌 봉이 아니라 그 종목의 모든 봉(질의 시점에 결과가 이미 나온 것만)에서 센다. -> (Q×3 봉 수, Q×3 오른 수)"""
    nown = np.zeros((len(qk), 3)); upown = np.zeros((len(qk), 3))
    for k in np.unique(qk):
        q = qk == k; d = pool.items[k]
        for j, H in enumerate(pool.H):
            cn, cu = core.own_counts(d, H); pos = qi[q] - H; g = pos >= 0
            nown[q, j] = np.where(g, cn[np.maximum(pos, 0)], 0); upown[q, j] = np.where(g, cu[np.maximum(pos, 0)], 0)
    return nown, upown


def part(grp, iv, piece):
    t0 = time.time(); pool = core.Pool(grp, iv); qk, qi, qT, qR, npref, qs = make_queries(pool)
    out = dict(qk=qk, qi=qi, qT=qT, qR=qR, tks=np.array([d["tk"] for d in pool.items]), nbar=np.array([len(d["c"]) for d in pool.items]))
    uk = np.unique(qk)
    Q = np.zeros((len(qk), len(FEATS)), np.float32)
    for k in uk: Q[qk == k] = pool.items[k]["ft"]["F"][qi[qk == k]]
    if piece == "own":          # 종목 자체 횟수만 다시 센다(다른 조각은 그대로 쓸 때)
        b0 = np.load(fn(grp, iv, "base")); assert (b0["qT"] == qT).all() and (b0["qk"] == qk).all()
        nown, upown = own_all(pool, qk, qi); out.update(nown=nown, upown=upown)
    elif piece == "base":
        up = pool.up.astype(np.float64); cu = np.cumsum(up, 0)
        bg = cu[npref - 1] / npref[:, None]
        nown, upown = own_all(pool, qk, qi); ret = np.zeros((len(qk), 3))
        s1q = np.zeros(len(qk), np.int8); Bq = np.zeros((len(qk), len(IND)), np.int8)
        for k in uk:
            q = qk == k; ft = pool.items[k]["ft"]; s1q[q] = ft["s1"][qi[q]]; Bq[q] = ft["B"][qi[q]]
            for j in range(3): ret[q, j] = pool.items[k]["ret"][j][qi[q]]
        r1, _ = cond_rate(pool.s1, up, s1q, npref, bg)
        dev = np.zeros((len(qk), len(IND), 3), np.float32)
        for j in range(len(IND)):
            r, _ = cond_rate(pool.B[:, j], up, Bq[:, j], npref, bg); dev[:, j] = r - bg
        # 규제된 로지스틱: 정해진 시각마다 그때까지 결과가 나온 자료로만 다시 맞춘다
        step = 365 * 86400 if iv == "1d" else 91 * 86400
        plog = np.full((len(ALPHAS), len(qk), 3), np.nan); Xp = pool.X.astype(np.float64)
        tr = qT[0]
        while tr <= qT[-1]:
            q = (qT >= tr) & (qT < tr + step); ntr = int(np.searchsorted(pool.rdy, tr, "right"))
            if q.any() and ntr >= NMIN:
                for ai, al in enumerate(ALPHAS):
                    for j in range(3):
                        b = ridge_logit(Xp[:ntr], up[:ntr, j], al)
                        plog[ai, q, j] = 1 / (1 + np.exp(-(Q[q].astype(np.float64) @ b[:-1] + b[-1])))
            tr += step
        out.update(bg=bg, nown=nown, upown=upown, ret=ret, r1=r1, dev=dev, plog=plog)
    elif piece.startswith("knn"):
        wv = core.weight_vec(*WVS[int(piece[3])]); I, D = pool.knn(Q, npref, wv, core.KNN)
        for K in (100, 300):
            Ik = I[:, :K]; val = Ik >= 0; w, neff = core.cluster_weights(pool.bucket[np.maximum(Ik, 0)], val)
            pk = np.einsum("qk,qkh->qh", w, pool.up[np.maximum(Ik, 0)].astype(np.float64))
            out[f"pk{K}"] = pk; out[f"neff{K}"] = neff
        out["nself"] = (pool.ci[np.maximum(I, 0)] == qk[:, None]).sum(1)
    elif piece == "fan":          # 고른 방법(tmp/choice.txt)으로 예상 범위(분위수)를 계산. 계수는 앞 기간 질의로만 맞춘다(뒤 기간 결과는 보지 않음)
        name = (TMP / "choice.txt").read_text(encoding="utf8").strip(); m = json.load(open(TMP / "front.json", encoding="utf8"))["m"]
        wvt = eval(name.split("w=")[1].split(" K=")[0]) if "w=" in name else (1.0, 1.0, True); K = int(name.split("K=")[1]) if "K=" in name else core.KNN; cfg = WVS.index(tuple(wvt))
        I, D = pool.knn(Q, npref, core.weight_vec(*wvt), K)
        Ik = np.maximum(I, 0); val = I >= 0; w, neff = core.cluster_weights(pool.bucket[Ik], val)
        b = load_base(grp, iv); assert (b["qT"] == qT).all(); b["y"] = (b["ret"] > 0).astype(float)
        b[f"pk{cfg}_{K}"] = np.einsum("qk,qkh->qh", w, pool.up[Ik].astype(np.float64))
        sp = pd.Timestamp(SPLIT[f"{grp}|{iv}"]).value // 10**9; fr = qR <= sp; base = base_of(b, m); fs = dict(models())[name]
        qsig = np.zeros(len(qk))
        for k in uk: qsig[qk == k] = pool.items[k]["ft"]["sig"][qi[qk == k]]
        sc = np.clip(qsig[:, None] / np.maximum(pool.sg[Ik].astype(float), 1e-6), 1 / 3, 3)
        fq = np.zeros((len(qk), 3, 5)); pf = np.zeros((len(qk), 3))
        for j in range(3):
            xs = [f(b, j) for f in fs]; co = fit_coef([x[fr] for x in xs], b["y"][fr, j] - base[fr, j]); pf[:, j] = predict(base[:, j], xs, co)
            x = np.log1p(pool.ret[Ik, j].astype(float)) * sc
            fq[:, j] = core.wq_rows(x, core.tilt(w, x > 0, pf[:, j]), [0.1, 0.25, 0.5, 0.75, 0.9])
        out.update(fq=fq, pf=pf, qsig=qsig, pool_z=(np.log1p(pool.ret.astype(float)) / np.maximum(pool.sg.astype(float), 1e-6)[:, None]).astype(np.float32), pool_rdy=pool.rdy)
    elif piece == "pine":
        cols = [FEATS.index(c) for c in PINE]; hm = pool.H[-1]; pp = np.full((len(qk), 3), np.nan); bo = np.full((len(qk), 3), np.nan); ne = np.zeros(len(qk))
        for k in uk:
            d = pool.items[k]; ft = d["ft"]; q = np.where(qk == k)[0]
            okc = ft["ok"].copy()
            for j in range(3): okc &= np.isfinite(d["ret"][j])
            rows = np.where(okc)[0]
            if len(rows) < 400: continue
            X = ft["F"][rows][:, cols]; x2 = (X * X).sum(1)
            upk = np.stack([d["ret"][j][rows] > 0 for j in range(3)], 1).astype(np.float64); bk = (d["ts"][rows] // core.BUCKET[iv])
            for a in range(0, len(q), 128):
                qq = q[a:a + 128]; t = qi[qq]; G = -2 * (ft["F"][t][:, cols] @ X.T) + x2
                bad = (rows[None, :] > (t - hm)[:, None]) | (rows[None, :] < (t - PINE_N)[:, None]); G[bad] = np.inf
                nc = (~bad).sum(1); good = nc >= 300
                bo[qq] = ((~bad).astype(np.float64) @ upk) / np.maximum(nc, 1)[:, None]
                Kk = min(PINE_K, G.shape[1] - 1); ix = np.argpartition(G, Kk, axis=1)[:, :Kk]; val = np.isfinite(np.take_along_axis(G, ix, 1))
                w, neff = core.cluster_weights(bk[ix], val)
                p = np.einsum("qk,qkh->qh", w, upk[ix]); p[~good] = np.nan; pp[qq] = p; ne[qq] = neff
        out.update(pp=pp, bo=bo, ne=ne)
    np.savez_compressed(fn(grp, iv, piece), **out)
    print(grp, iv, piece, "종목", len(pool.items), "질의", len(qk), f"(매 {qs}봉)", "후보", len(pool.X), f"(매 {pool.stride}봉)", round(time.time() - t0, 1), "초", flush=True)


# ---------------------------------------------------------------- 평가
def load_base(grp, iv):
    b = dict(np.load(fn(grp, iv, "base"))); f = fn(grp, iv, "own")
    if f.exists() and f.stat().st_mtime > fn(grp, iv, "base").stat().st_mtime:      # 종목 자체 횟수를 따로 다시 센 것이 있으면 그것을 쓴다
        z = np.load(f); assert (z["qT"] == b["qT"]).all(); b["nown"] = z["nown"]; b["upown"] = z["upown"]
    assert b["nown"].ndim == 2, "종목 자체 횟수가 옛 방식(풀 표본)입니다. part ... own 을 먼저 돌리세요"
    return b


def load_all(grp, iv):
    b = load_base(grp, iv)
    for c in range(len(WVS)):
        z = np.load(fn(grp, iv, f"knn{c}")); assert (z["qT"] == b["qT"]).all()
        for K in (100, 300): b[f"pk{c}_{K}"] = z[f"pk{K}"]; b[f"neff{c}_{K}"] = z[f"neff{K}"]
    z = np.load(fn(grp, iv, "pine")); b.update(pp=z["pp"], bo=z["bo"], ne=z["ne"])
    b["y"] = (b["ret"] > 0).astype(float); return b


def base_of(b, m):
    return b["bg"] if m is None else (b["upown"] + m * b["bg"]) / (b["nown"] + m)


def fit1(x, r):
    """r ≈ λ·x 의 최소제곱 λ(0 이상)."""
    den = (x * x).sum(); return float(max(0.0, (x * r).sum() / den)) if den > 0 else 0.0


def fit2(x1, x2, r):
    A = np.array([[(x1 * x1).sum(), (x1 * x2).sum()], [(x1 * x2).sum(), (x2 * x2).sum()]]); g = np.array([(x1 * r).sum(), (x2 * r).sum()])
    try: a, k = np.linalg.solve(A + np.eye(2) * 1e-9, g)
    except Exception: a, k = 0.0, 0.0
    if a < 0 and k < 0: return 0.0, 0.0
    if a < 0: return 0.0, fit1(x2, r)
    if k < 0: return fit1(x1, r), 0.0
    return float(a), float(k)


def models():
    """이름 -> 설명변수 만드는 함수 목록. 예측 = 기저율 + Σ 계수×설명변수."""
    dv = lambda b, j: b["dev"][:, :, j].sum(1).astype(float)
    dv0 = lambda b, j: b["dev"][:, NOLONG, j].sum(1).astype(float)
    M = [("단순(20선 위아래×RSI 3구간)", [lambda b, j: b["r1"][:, j] - b["bg"][:, j]]), ("지표별 조건부 합", [dv]), ("지표별 조건부 합(장기 채널 제외)", [dv0])]
    for ai, al in enumerate(ALPHAS): M.append((f"로지스틱(규제 {al})", [lambda b, j, ai=ai: np.nan_to_num(b["plog"][ai][:, j] - b["bg"][:, j])]))
    for c in range(len(WVS)):
        for K in (100, 300):
            kn = lambda b, j, c=c, K=K: b[f"pk{c}_{K}"][:, j] - b["bg"][:, j]
            M.append((f"닮은꼴 w={WVS[c]} K={K}", [kn])); M.append((f"지표합+닮은꼴 w={WVS[c]} K={K}", [dv if WVS[c][2] else dv0, kn]))
    return M


def fit_coef(xs, r):
    return [fit1(xs[0], r)] if len(xs) == 1 else list(fit2(xs[0], xs[1], r))


def predict(base, xs, co):
    p = base.copy()
    for x, c in zip(xs, co): p = p + c * x
    return np.clip(p, 0.03, 0.97)


PNB = 400000                                              # p값을 낼 때 다시 뽑는 횟수(Holm 기준이 0.004 안팎이라 수십만 번이 필요)


def boot_p(e_m, e_b, blk, nb=PNB, seed=11, chunk=20000):
    """시기 묶음을 nb 번 다시 뽑았을 때 skill 이 0 이하인 비율(한쪽 p값)."""
    u, inv = np.unique(blk, return_inverse=True); sm = np.bincount(inv, e_m); sb = np.bincount(inv, e_b); rng = np.random.default_rng(seed); bad = 0
    for a in range(0, nb, chunk):
        ix = rng.integers(0, len(u), (min(chunk, nb - a), len(u))); bad += int((sm[ix].sum(1) >= sb[ix].sum(1)).sum())
    return (bad + 1) / (nb + 1)


def boot_skill(e_m, e_b, blk, nb=1000, seed=7, pval=False):
    """묶음(같은 시기) 단위로 다시 뽑아 skill = 1 - Brier/Brier_기저율 의 5%·95% 범위."""
    u, inv = np.unique(blk, return_inverse=True); sm = np.bincount(inv, e_m); sb = np.bincount(inv, e_b)
    rng = np.random.default_rng(seed); ix = rng.integers(0, len(u), (nb, len(u)))
    s = 1 - sm[ix].sum(1) / sb[ix].sum(1)
    if pval: return float(1 - sm.sum() / sb.sum()), float(np.percentile(s, 5)), float(np.percentile(s, 95)), len(u), float(((s <= 0).sum() + 1) / (nb + 1))
    return float(1 - sm.sum() / sb.sum()), float(np.percentile(s, 5)), float(np.percentile(s, 95)), len(u)


def scale_fit(lo, mid, hi, y, target):
    """범위 [mid+s(lo-mid), mid+s(hi-mid)] 안에 든 비율이 target 에 가장 가깝게 되는 배율 s."""
    best = (9.0, 1.0)
    for s in np.arange(0.4, 3.001, 0.02):
        cov = ((y >= mid + s * (lo - mid)) & (y <= mid + s * (hi - mid))).mean()
        if abs(cov - target) < best[0]: best = (abs(cov - target), float(s))
    return round(best[1], 2)


def winkler(l, u, y, al=0.2): return ((u - l) + 2 / al * np.maximum(l - y, 0) + 2 / al * np.maximum(y - u, 0)).mean()


def pools(): return [k.split("|") for k in SPLIT if fn(*k.split("|"), "base").exists()]


def front():
    P = {}; M = models(); lines = []
    for grp, iv in pools():
        b = load_all(grp, iv); sp = pd.Timestamp(SPLIT[f"{grp}|{iv}"]).value // 10**9
        fr = b["qR"] <= sp                                    # 결과까지 앞 기간 안에서 끝난 질의만
        t = b["qT"][fr]; cut = np.sort(t)[int(len(t) * 0.6)]
        P[(grp, iv)] = (b, fr, fr & (b["qR"] <= cut), fr & (b["qT"] > cut))
        lines.append(f"{grp} {iv}: 종목 {len(b['tks'])} 질의 {len(fr)} 앞 {int(fr.sum())} (맞춤 {int(P[(grp, iv)][2].sum())}, 고르기 {int(P[(grp, iv)][3].sum())}) 뒤 {int((b['qT'] >= sp).sum())}")
    bs = {}
    for m in (None,) + MS:
        num = den = 0.0
        for (grp, iv), (b, fr, fa, fb) in P.items():
            num += ((base_of(b, m)[fb] - b["y"][fb]) ** 2).mean(); den += 1
        bs[str(m)] = num / den
    mbest = min(bs, key=bs.get); m = None if mbest == "None" else int(mbest)
    lines.append("기저율 종류별 Brier(앞 기간 고르기 구간, 그룹 평균): " + json.dumps({k: round(v, 5) for k, v in bs.items()}) + f" -> m={m}")
    tab = []
    for name, fs in M:
        sk = []
        for (grp, iv), (b, fr, fa, fb) in P.items():
            base = base_of(b, m)
            for j in range(3):
                xs = [f(b, j) for f in fs]; co = fit_coef([x[fa] for x in xs], b["y"][fa, j] - base[fa, j])
                p = predict(base[fb, j], [x[fb] for x in xs], co)
                sk.append(1 - ((p - b["y"][fb, j]) ** 2).mean() / ((base[fb, j] - b["y"][fb, j]) ** 2).mean())
        tab.append((name, float(np.mean(sk)), float(np.median(sk)), int((np.array(sk) > 0).sum()), [round(x, 4) for x in sk]))
    tab.sort(key=lambda x: -x[1])
    lines.append("칸 순서: " + " ".join(f"{g}{iv}" for g, iv in P) + " (각 3기간)")
    for r in tab: lines.append(f"{r[0]:<34s} 평균 {r[1]:+.4f} 중앙 {r[2]:+.4f} 플러스 {r[3]}/{len(r[4])}  {r[4]}")
    print("\n".join(lines))
    (TMP / "front.txt").write_text("\n".join(lines), encoding="utf8")
    json.dump(dict(m=m, ranking=[(r[0], r[1], r[2], r[3]) for r in tab], ntried=len(M) + len(MS) + 1), open(TMP / "front.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)


def coin_tiers():
    """코인 거래대금 순위(최근 180일 일봉의 종가×거래량 중앙값, 원화는 1400원=1달러로 환산)."""
    v = {}
    for grp, tk, nm, tv, ivs in core.universe():
        if grp != "코인" or not core.fpath(tk, "1d").exists(): continue
        d = pd.read_pickle(core.fpath(tk, "1d")).iloc[-180:]
        v[tk] = float((d.c * d.v).median()) / (1400 if tk.startswith("KRW-") else 1)
    o = sorted(v, key=lambda k: -v[k]); return {tk: ("상위 30" if i < 30 else "31~100위" if i < 100 else "101위 아래") for i, tk in enumerate(o)}


def back(choice_name):
    fj = json.load(open(TMP / "front.json", encoding="utf8")); m = fj["m"]; M = dict(models()); fs = M[choice_name]
    two = len(fs) == 2
    wv = eval(choice_name.split("w=")[1].split(" K=")[0]) if "w=" in choice_name else (1.0, 1.0, True); K = int(choice_name.split("K=")[1]) if "K=" in choice_name else core.KNN
    rows = []; const = {}; calib = []; others = {}; pine_rows = []; allp = {}; seg = {}; cover = []; rawacc = []
    cfg = WVS.index(tuple(wv))
    tiers = coin_tiers()
    try:
        sys.path.insert(0, str(HERE)); from names import rows as nrows; first = {r[1] for r in nrows()}
    except Exception: first = set()
    for grp, iv in pools():
        b = load_all(grp, iv); sp = pd.Timestamp(SPLIT[f"{grp}|{iv}"]).value // 10**9
        fr = b["qR"] <= sp; bk = b["qT"] >= sp; base = base_of(b, m); blk = b["qT"] // BLOCK[iv]; ch = {}
        qtk = b["tks"][b["qk"]]; segs = {}
        if grp == "코인":
            tr = np.array([tiers.get(t, "101위 아래") for t in qtk])
            for nm_ in ("상위 30", "31~100위", "101위 아래"): segs[f"거래대금 {nm_}"] = tr == nm_
        isf = np.isin(qtk, list(first)); segs["처음 103개 목록"] = isf; segs["나중에 넣은 종목"] = ~isf
        for j, H in enumerate(HZ[iv]):
            y = b["y"][:, j]; xs = [f(b, j) for f in fs]; co = fit_coef([x[fr] for x in xs], y[fr] - base[fr, j])
            p = predict(base[:, j], xs, co)
            em = (p - y) ** 2; eb = (base[:, j] - y) ** 2
            sk, lo, hi, nb, pv = boot_skill(em[bk], eb[bk], blk[bk], nb=10000, pval=True)
            pv = boot_p(em[bk], eb[bk], blk[bk])      # 범위(lo, hi)는 1만 번, p값만 더 많이 뽑아 정밀하게
            skf = 1 - em[fr].mean() / eb[fr].mean()
            # 같은 시각 평균을 뺀 성적: 움직인 폭 d = p - 평소 를 '그 시각 전체 평균(시점 몫)'과 '종목별 나머지(종목 구별 몫)'로 나눠 따로 잰다
            dd = (p - base[:, j])[bk]; tt = b["qT"][bk]; ut, it_ = np.unique(tt, return_inverse=True); ct = np.bincount(it_); tm = np.bincount(it_, dd) / ct; tm = np.where(ct >= 3, tm, 0.0)[it_]
            p_t = np.clip(base[bk, j] + tm, 0.03, 0.97); p_x = np.clip(base[bk, j] + dd - tm, 0.03, 0.97)
            sk_t = 1 - ((p_t - y[bk]) ** 2).mean() / eb[bk].mean(); sx, sxl, sxh, _ = boot_skill((p_x - y[bk]) ** 2, eb[bk], blk[bk])
            a_, k_ = (co[0], co[1]) if two else (0.0, co[0]) if "닮은꼴" in choice_name else (co[0], 0.0)
            ok = bool(lo > 0); tested = bool(a_ > 0 or k_ > 0)      # 계수가 0 이면 확률이 평소 값 그대로라 시험할 것이 없다
            ch[str(H)] = dict(a=round(a_, 4), k=round(k_, 4), ok=ok)
            # 보정 전(닮은 사례에서 오른 비율 그대로)의 성적
            praw = b[f"pk{cfg}_{K}"][:, j]; dr = praw - b["bg"][:, j]
            rawacc.append((((praw[bk] - y[bk]) ** 2).sum(), eb[bk].sum(), (y - base[:, j])[bk & (dr >= 0.1)], (y - base[:, j])[bk & (dr <= -0.1)], dr[bk & (dr >= 0.1)], dr[bk & (dr <= -0.1)]))
            # 예상 범위(구름)의 적중률: 폭 배율은 앞 기간에서 정하고 뒤 기간에서 확인
            ff = fn(grp, iv, "fan")
            if ff.exists():
                z = np.load(ff); fq = z["fq"][:, j]; yl = np.log1p(b["ret"][:, j]); qs_ = z["qsig"]; assert np.abs(z["pf"][:, j] - p).max() < 1e-6
                s80 = scale_fit(fq[fr, 0], fq[fr, 2], fq[fr, 4], yl[fr], 0.8); s50 = scale_fit(fq[fr, 1], fq[fr, 2], fq[fr, 3], yl[fr], 0.5)
                L8 = fq[:, 2] + s80 * (fq[:, 0] - fq[:, 2]); U8 = fq[:, 2] + s80 * (fq[:, 4] - fq[:, 2]); L5 = fq[:, 2] + s50 * (fq[:, 1] - fq[:, 2]); U5 = fq[:, 2] + s50 * (fq[:, 3] - fq[:, 2])
                zq = np.quantile(z["pool_z"][z["pool_rdy"] <= sp, j].astype(float), [0.1, 0.25, 0.5, 0.75, 0.9]); bq = qs_[:, None] * zq[None, :]      # 평소 분포(변동성만 맞춘 것)
                t80 = scale_fit(bq[fr, 0], bq[fr, 2], bq[fr, 4], yl[fr], 0.8); t50 = scale_fit(bq[fr, 1], bq[fr, 2], bq[fr, 3], yl[fr], 0.5)
                l8 = bq[:, 2] + t80 * (bq[:, 0] - bq[:, 2]); u8 = bq[:, 2] + t80 * (bq[:, 4] - bq[:, 2]); l5 = bq[:, 2] + t50 * (bq[:, 1] - bq[:, 2]); u5 = bq[:, 2] + t50 * (bq[:, 3] - bq[:, 2])
                inn = lambda l, u: round(float(((yl[bk] >= l[bk]) & (yl[bk] <= u[bk])).mean()), 4)
                cover.append(dict(group=grp, iv=iv, h=H, n=int(bk.sum()), in80=inn(L8, U8), in50=inn(L5, U5), s80=s80, s50=s50, in80_base=inn(l8, u8), in50_base=inn(l5, u5),
                                  width_ratio=round(float((U8 - L8)[bk].mean() / (u8 - l8)[bk].mean()), 4), score_ratio=round(float(winkler(L8[bk], U8[bk], yl[bk]) / winkler(l8[bk], u8[bk], yl[bk])), 4)))
                ch[str(H)].update(s80=s80, s50=s50)
            rows.append(dict(group=grp, iv=iv, h=H, n=int(bk.sum()), nblock=nb, brier=round(float(em[bk].mean()), 5), brier_base=round(float(eb[bk].mean()), 5),
                             skill=round(sk, 4), skill_lo=round(lo, 4), skill_hi=round(hi, 4), ok=ok, ok_raw=ok, tested=tested, p=round(pv, 6) if tested else None, p_nb=PNB, ok_holm=False, thin=False, skill_front=round(float(skf), 4), up_rate=round(float(y[bk].mean()), 4), base_mean=round(float(base[bk, j].mean()), 4),
                             bias=round(float(base[bk, j].mean() - y[bk].mean()), 4), skill_time=round(float(sk_t), 4), skill_xs=round(float(sx), 4), skill_xs_lo=round(float(sxl), 4), skill_xs_hi=round(float(sxh), 4)))
            allp.setdefault((grp, iv), []).append((p[bk], y[bk])); allp.setdefault(("전체", iv), []).append((p[bk], y[bk]))
            for nm_, mk in segs.items():
                q = bk & mk
                if q.sum() >= 300:
                    s_, l_, h_, _ = boot_skill(em[q], eb[q], blk[q])
                    seg.setdefault((grp, iv, nm_), []).append(dict(h=H, n=int(q.sum()), skill=round(s_, 4), skill_lo=round(l_, 4), skill_hi=round(h_, 4)))
            for name, f2 in M.items():       # 참고: 다른 방법들의 뒤 기간 성적(고르는 데 쓰지 않음)
                x2 = [f(b, j) for f in f2]; c2 = fit_coef([x[fr] for x in x2], y[fr] - base[fr, j]); p2 = predict(base[:, j], x2, c2)
                others.setdefault(name, []).append(1 - ((p2[bk] - y[bk]) ** 2).mean() / eb[bk].mean())
            # 파인 간단판: 한 종목 과거만
            g = np.isfinite(b["pp"][:, j]); bo = b["bo"][:, j]; lam = fit1((b["pp"][:, j] - bo)[fr & g], (y - bo)[fr & g])
            pp = np.clip(bo + lam * (b["pp"][:, j] - bo), 0.03, 0.97); q = bk & g
            if q.sum() > 50:
                s2, l2, h2, _ = boot_skill((pp[q] - y[q]) ** 2, (bo[q] - y[q]) ** 2, blk[q])
                pine_rows.append(dict(group=grp, iv=iv, h=H, n=int(q.sum()), lam=round(lam, 4), skill=round(s2, 4), skill_lo=round(l2, 4), skill_hi=round(h2, 4),
                                      brier=round(float(((pp[q] - y[q]) ** 2).mean()), 5), brier_base=round(float(((bo[q] - y[q]) ** 2).mean()), 5)))
        const[f"{grp}|{iv}"] = dict(h=ch, split=SPLIT[f"{grp}|{iv}"])
    for (grp, iv), lst in allp.items():
        p = np.concatenate([a for a, _ in lst]); y = np.concatenate([a for _, a in lst]); bins = []
        e = np.floor(p / 0.05).astype(int)
        for v in np.unique(e):
            q = e == v
            if q.sum() >= 30: bins.append(dict(p=round(float(p[q].mean()), 4), obs=round(float(y[q].mean()), 4), n=int(q.sum())))
        calib.append(dict(group=grp, iv=iv, bins=bins))
    # 다중 비교 보정(Holm): 실제로 시험한 칸(계수가 0 이 아닌 칸)만 분모로, 한쪽 5% 기준
    T = sorted([r for r in rows if r["tested"]], key=lambda r: r["p"]); alive = True
    for i, r in enumerate(T):
        alive = alive and r["p"] <= 0.05 / (len(T) - i); r["ok_holm"] = bool(alive); r["p_need"] = round(0.05 / (len(T) - i), 5)
        r["thin"] = bool(alive and r["p"] > 0.5 * r["p_need"])      # 통과했지만 p 가 기준의 절반을 넘는 칸: 여유가 얇다
    for r in rows:
        r["ok"] = bool(r["ok_holm"]); const[f"{r['group']}|{r['iv']}"]["h"][str(r["h"])]["ok"] = r["ok"]
    nok = sum(r["ok"] for r in rows); ntest = len(T); nraw = sum(r["ok_raw"] for r in rows)
    bias_txt = []
    for g_ in dict.fromkeys(r["group"] + " " + r["iv"] for r in rows):
        bb = [r["bias"] for r in rows if r["group"] + " " + r["iv"] == g_]; bias_txt.append(f"{g_} {min(bb) * 100:+.1f}~{max(bb) * 100:+.1f}%p")
    tsk = [r for r in rows if r["ok"]]; thin = [r for r in rows if r["thin"]]
    try:
        fb = json.loads((TMP / "front.txt").read_text(encoding="utf8").split("기저율 종류별 Brier(앞 기간 고르기 구간, 그룹 평균): ")[1].split(" -> ")[0]); ks = sorted((k for k in fb if k != "None"), key=int)
        mtxt = (f"평소 확률에서 종목 자체 비율을 그룹 비율 쪽으로 당기는 세기 m={m} 은 견준 값({', '.join(ks)}) 가운데 " + ("가장 큰 끝값에서 골라졌고, 앞 기간 오차가 " + f"{ks[-2]}→{ks[-1]} 에서 아직 줄고 있어({fb[ks[-2]]:.5f}→{fb[ks[-1]]:.5f}) 더 큰 값이 최적일 수 있습니다. 뒤 기간 숫자가 또 바뀌므로 더 넓혀 다시 고르지는 않았습니다." if str(m) == ks[-1] else "골랐습니다."))
    except Exception: mtxt = f"평소 확률의 당김 세기 m={m}."
    rs = 1 - sum(x[0] for x in rawacc) / sum(x[1] for x in rawacc)
    hi_y = np.concatenate([x[2] for x in rawacc]); lo_y = np.concatenate([x[3] for x in rawacc]); hi_d = np.concatenate([x[4] for x in rawacc]); lo_d = np.concatenate([x[5] for x in rawacc])
    rawtxt = (f"보정 전 비율(닮은 과거에서 실제로 오른 비율)을 그대로 믿으면 어땠는지도 뒤 기간에서 쟀습니다. 평소 확률만 말할 때보다 오차가 {abs(rs) * 100:.2f}% {'줄었' if rs > 0 else '늘었'}습니다. "
              f"보정 전 비율이 평소보다 10%p 넘게 높았던 {len(hi_y):,}번(평균 +{hi_d.mean() * 100:.0f}%p)은 실제로 평소보다 {hi_y.mean() * 100:+.1f}%p, 10%p 넘게 낮았던 {len(lo_y):,}번(평균 {lo_d.mean() * 100:.0f}%p)은 {lo_y.mean() * 100:+.1f}%p였습니다. 그래서 화면의 확률은 이 비율을 평소 값 쪽으로 크게 당긴 값입니다.")
    note = [
        "검증 방법: 과거의 어느 날에 서서 그날까지의 자료만으로 확률을 내고, 실제로 올랐는지와 맞춰 봤습니다. 방법과 '평소 확률 쪽으로 당기는 정도'는 앞 기간에서만 정했고, 뒤 기간(주식 2017년 이후, 코인 일봉 2023년 이후, 4시간봉 2023년 7월 이후, 1시간봉 2025년 이후)은 방법을 고른 뒤에 열었습니다. 다만 뒤 기간은 두 번 계산했습니다(두 번째는 '평소 확률'을 세는 방식을 고친 뒤이고 방법 선택은 그대로). 첫 번째 때 다른 방법 21가지의 뒤 기간 성적도 참고용으로 함께 봤으므로, 이 기간은 더 이상 한 번도 안 본 깨끗한 시험 구간이 아닙니다.",
        f"결과: {len(rows)}칸(그룹·봉·기간) 가운데 {len(rows) - ntest}칸은 앞 기간에서 계수가 0 이 되어 확률이 평소 값 그대로입니다(반영 안 함, 시험 대상 아님). 시험한 {ntest}칸 가운데 한 칸씩 따로 보면 {nraw}칸이 평소 확률보다 나았고, 여러 칸을 한꺼번에 본 것을 보정(Holm)하면 {nok}칸이 남습니다. 나머지 칸은 차이가 없거나 우연과 구별되지 않습니다.",
        ("통과한 칸 가운데 " + ", ".join(f"{r['group']} {r['iv']} {r['h']}봉(p={r['p']:.4f}, 기준 {r['p_need']:.4f})" for r in thin) + "은 여유가 얇습니다(p 가 기준의 절반을 넘음). 다시 뽑는 횟수가 적으면 판정이 뒤집힐 수 있는 정도입니다. " if thin else "통과한 칸은 모두 p 가 기준의 절반 아래입니다. ") + f"p값은 시기 묶음을 {PNB:,}번 다시 뽑아 냈습니다.",
        mtxt,
        "평소 확률 자체도 뒤 기간에서 치우쳤습니다(평소 확률 평균 - 실제로 오른 비율): " + ", ".join(bias_txt) + ". 플러스면 평소 확률이 실제보다 높았다는 뜻입니다. 화면의 확률도 같은 만큼 치우칠 수 있습니다.",
        "종목 간 순위는 검증하지 않았습니다. 통과한 칸에서 확률이 움직인 폭을 '같은 시각 전체 평균'과 '종목별 나머지'로 나누면, 시각 평균만 쓴 skill 은 " + ", ".join(f"{r['group']} {r['iv']} {r['h']}봉 {r['skill_time'] * 100:+.2f}%" for r in tsk) + "이고 종목별 나머지만 쓴 skill 은 " + ", ".join(f"{r['skill_xs'] * 100:+.2f}%" for r in tsk) + "입니다(같은 순서). 즉 통과한 칸의 개선은 대부분 '지금 시장 전체가 어떤 때인가'에서 나왔고, '어느 종목이 더 나은가'를 가려내는 몫은 0 근처입니다. 같은 날 여러 종목의 확률을 견줘 순위를 매기는 용도로는 검증되지 않았습니다.",
        "skill 은 '평소 확률만 말했을 때보다 오차가 몇 % 줄었는지'입니다. 0이면 차이 없음, 마이너스면 오히려 나빴다는 뜻입니다. 범위(skill_lo~skill_hi)는 같은 시기를 통째로 다시 뽑아 구한 90% 범위입니다.",
        "닮은 사례는 같은 날 여러 종목이 뽑혀도, 가까운 날짜가 여러 번 뽑혀도 하나로 셉니다(실질 표본 수). 그래서 사례 수백 개가 실제로는 수십 묶음입니다.",
        "한계(생존 편향): 지수 구성 종목은 2026-12-22 현재 명단입니다. 과거에 지수에서 빠지거나 상장폐지된 종목은 들어 있지 않아서 '평소 오를 확률'이 실제보다 높게 잡혀 있습니다. 코인도 지금 거래되는 것만 있습니다. 배당, 수수료, 세금, 체결 차이는 넣지 않았습니다.",
        rawtxt,
        "이 숫자는 과거에 비슷한 모양 뒤에 어땠는지를 정리한 것이지 앞날을 보장하지 않습니다. 확률이 평소 값과 1~3%p 다른 정도는 사고팔 근거로 보기 어렵습니다.",
    ]
    V = dict(rows=rows, calib=calib, cover=cover, raw_back=dict(skill=round(float(rs), 4), n_hi=int(len(hi_y)), hi=round(float(hi_y.mean()), 4), n_lo=int(len(lo_y)), lo=round(float(lo_y.mean()), 4)), note=note, const=const, m=m, wv=list(wv), long_ind=bool("장기 채널 제외" not in choice_name and wv[2]), K=K, choice=choice_name, ntried=fj["ntried"], front_ranking=fj["ranking"],
             others_back={k: [round(float(np.mean(v)), 4), int((np.array(v) > 0).sum()), len(v)] for k, v in others.items()}, pine=pine_rows,
             segments=[dict(group=g, iv=iv, seg=s, rows=r) for (g, iv, s), r in seg.items()], made=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(V, open(HERE / "valid.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
    for r in rows: print(r)
    print("범위 적중:"); [print(" ", c_) for c_ in cover]; print(rawtxt)
    print("다른 방법 뒤 기간(참고):"); [print(" ", k, v) for k, v in V["others_back"].items()]
    print("파인 간단판:"); [print(" ", r) for r in pine_rows]
    print("구간별:"); [print(" ", s["group"], s["iv"], s["seg"], s["rows"]) for s in V["segments"]]


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "part": part(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "front": front()
    elif cmd == "back": back(sys.argv[2])
