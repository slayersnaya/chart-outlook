"""result.json + template.html + 지표.pine -> 한 파일짜리 화면. 사용: python build.py [result.json] [나갈 파일]"""
import sys, gzip, base64, json, subprocess
from pathlib import Path
D = Path(__file__).resolve().parent
A = [a for a in sys.argv[1:] if not a.startswith("--")]
src = D / (A[0] if A else "result.json"); out = Path(A[1]) if len(A) > 1 else D / "차트전망.html"
if "sample" not in src.name and subprocess.run([sys.executable, "-X", "utf8", str(D / "check.py"), src.name]).returncode:
    sys.exit("검사를 통과하지 못해 화면 파일을 만들지 않았습니다.")
def bad(x): raise ValueError("JSON에 NaN/Infinity가 있음")
d = json.loads(src.read_text("utf-8"), parse_constant=bad)
pk = lambda x: base64.b64encode(gzip.compress(json.dumps(x, ensure_ascii=False, separators=(",", ":")).encode(), 9)).decode()
# 가벼운 목록(전체 종목 표·검색용)과 차트 본문을 따로 담는다. 본문은 화면에서 고른 종목만 푼다.
LK = ("id", "tk", "name", "group", "tv", "iv", "last", "asof"); PK = ("h", "up", "dn", "base", "q50")
light = dict(d, charts=[dict({k: c[k] for k in LK if k in c}, pred=[{k: p[k] for k in PK} for p in c["pred"]]) for c in d["charts"]])
light.pop("index", None)
# 매매 계획 요약: 모든 차트 평균으로 '닮은 과거에서 목표가 1 먼저 닿은 비율(win)' 대 '아무 때나 같은 계획(base)'. 화면의 계획 카드 고정 문구에 쓴다
def plan_sum(k):
    L = [s for s in (((c.get("plan") or {}).get(k) or {}).get("stat") for c in d["charts"]) if s and s.get("win") is not None and s.get("win_base") is not None]
    return dict(win=round(sum(s["win"] for s in L) / len(L), 4), base=round(sum(s["win_base"] for s in L) / len(L), 4), n=len(L)) if L else None
light["plan_sum"] = {k: v for k, v in ((k, plan_sum(k)) for k in ("pull", "brk")) if v}
for c in d["charts"]: assert "</" not in c["id"] and '"' not in c["id"]
WEB = "--web" in sys.argv      # 웹용: 차트 본문을 c/<이름>.json.gz 로 따로 두고 고른 종목만 받게 한다(휴대폰 첫 로딩을 가볍게). 사용: python build.py result.json <폴더> --web
if WEB:
    import re
    out.mkdir(parents=True, exist_ok=True); (out / "c").mkdir(exist_ok=True)
    for f in (out / "c").glob("*.json.gz"): f.unlink()
    for c in d["charts"]:
        (out / "c" / (re.sub(r"[^A-Za-z0-9._-]", "_", c["id"]) + ".json.gz")).write_bytes(gzip.compress(json.dumps(c, ensure_ascii=False, separators=(",", ":")).encode(), 9, mtime=0))
    import shutil
    for f in (D / "app").iterdir(): shutil.copy(f, out / f.name)      # 앱으로 설치할 때 쓰는 파일(아이콘, 설정, 오프라인용)
    out = out / "index.html"
body = "" if WEB else "\n".join(f'<script type="application/octet-stream" id="c:{c["id"]}">{pk(c)}</script>' for c in d["charts"])
z = pk(light)
pine = D / "analog.pine"; p = pine.read_text("utf-8") if pine.exists() else ""
assert "</script" not in p
t = (D / "template.html").read_text("utf-8"); k = '<script type="application/octet-stream" id="D">'
assert t.count(k) == 1
h = t.replace("/*DATA*/", z).replace("/*PINE*/", p).replace("</body>", body + "\n</body>")
if WEB:
    h = h.replace("<title>", '<link rel="manifest" href="manifest.webmanifest"><meta name="theme-color" content="#12161c"><link rel="apple-touch-icon" href="icon-192.png"><meta name="apple-mobile-web-app-capable" content="yes"><meta name="mobile-web-app-capable" content="yes"><meta name="apple-mobile-web-app-title" content="차트 전망"><title>', 1)
    h = h.replace("</body>", """<script>if('serviceWorker' in navigator)navigator.serviceWorker.register('sw.js');
addEventListener('beforeinstallprompt',e=>{e.preventDefault();const b=document.createElement('button');b.type='button';b.className='btn';b.textContent='앱으로 설치';b.style.cssText='margin-left:auto;white-space:nowrap';b.onclick=()=>{e.prompt();b.remove()};document.querySelector('.bar').append(b)});</script>
</body>""")
out.write_text(h, "utf-8"); print(out, round(len(h.encode()) / 1e6, 2), "MB · 차트", len(d["charts"]))
