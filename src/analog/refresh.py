"""최신 시세를 받아 다시 계산하고 차트전망.html 을 새로 만든다. 매매 기능은 없다."""
import cert, sys, json, time, subprocess, os, pandas as pd
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import get, universe as UV
D = Path(__file__).resolve().parent; OUT = get.OUT; STEP = {"1d": "1D", "4h": "4h", "1h": "1h"}
def merge(p, old):
    new = pd.read_pickle(p); d = pd.concat([old[old.index < new.index[0]], new]); d.to_pickle(p); return len(d) - len(old)
def coin(tk, iv):
    p = OUT / f"{tk}_{iv}.pkl"
    if not p.exists():      # 처음(파일 없음): 전체 기간을 받는다
        return UV.upbit(tk, iv) if tk.startswith("KRW-") else get.coin((tk, iv, {"1d": "2017-01-01", "4h": "2019-01-01", "1h": "2022-01-01"}[iv]))
    old = pd.read_pickle(p); t = (old.index[-1] - pd.Timedelta(hours=9)) if not tk.startswith("KRW-") else None
    try:
        if tk.startswith("KRW-"): UV.upbit(tk, iv, pages=2)
        else: get.coin((tk, iv, str(t)))
        return merge(p, old)
    except BaseException: old.to_pickle(p); raise
if __name__ == "__main__":
    t0 = time.time(); U = json.loads((D / "universe.json").read_text("utf-8")); bad = []
    def safe(f, *a):
        try:
            r = f(*a)
            if isinstance(r, tuple) and len(r) == 2 and r[1] is None: bad.append((a[0], '받지 못함'))      # get.stock/get.coin 은 실패를 (이름, None) 으로 알린다
            return r
        except Exception as e: bad.append((a[0], type(e).__name__))
    print("1/3 최신 시세를 받는 중입니다. (몇 분 걸립니다)", flush=True)
    with ThreadPoolExecutor(4) as a, ThreadPoolExecutor(4) as b, ThreadPoolExecutor(1) as c:
        F = []
        for g, tk, nm, tv, ivs in U:
            for iv in ivs: F.append(a.submit(safe, get.stock, tk) if g != "코인" else (c if tk.startswith("KRW-") else b).submit(safe, coin, tk, iv))
        for i, f in enumerate(F, 1):
            f.result()
            if i % 200 == 0: print(f"   {i}/{len(F)}", flush=True)
    print(f"   완료 {time.time()-t0:.0f}초 · 못 받은 것 {len(bad)}개 {bad[:5]}", flush=True)
    if len(bad) > len(F) * .2: sys.exit("받지 못한 종목이 너무 많아 멈춥니다. 인터넷 연결을 확인하고 다시 실행해 주세요. 이전 파일은 그대로 있습니다.")
    if "--data" in sys.argv: sys.exit()
    web = sys.argv[sys.argv.index("--web") + 1] if "--web" in sys.argv else None      # --web <폴더>: 웹용(종목별로 나눠 받는) 묶음을 만든다
    for i, s in ((2, ["engine.py"]), (3, ["build.py"] + (["result.json", web, "--web"] if web else []))):
        print(f"{i}/3 {'확률을 계산하는' if i == 2 else '검사하고 화면을 만드는'} 중입니다.", flush=True)
        if subprocess.run([sys.executable, "-X", "utf8", str(D / s[0])] + s[1:], cwd=D).returncode: sys.exit("계산 또는 검사가 실패했습니다. 이전 파일은 그대로 있습니다.")
    print(f"끝났습니다. {time.time()-t0:.0f}초"); 
    if not web and hasattr(os, "startfile"): os.startfile(D / "차트전망.html")
