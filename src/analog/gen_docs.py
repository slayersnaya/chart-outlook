"""valid.json 의 숫자로 REPORT.md 와 SPEC_PINE.md 를 만든다(숫자를 손으로 옮겨 적지 않기 위해)."""
import json, time
from pathlib import Path
import core, validate
from scale_const import CENTER, SCALE

H = Path(__file__).resolve().parent
V = json.loads((H / "valid.json").read_text(encoding="utf8"))
front = (H / "tmp" / "front.txt").read_text(encoding="utf8") if (H / "tmp" / "front.txt").exists() else ""
extra = json.loads((H / "tmp" / "extra.json").read_text(encoding="utf8")) if (H / "tmp" / "extra.json").exists() else {}
G = core.groups()
pct = lambda x: f"{x * 100:+.2f}%"

L = []
L.append("# 닮은 과거 찾기 엔진: 방법과 검증 결과\n")
L.append(f"만든 때: {V.get('made')} · 고른 방법: **{V['choice']}** · 견준 조합 수: **{V['ntried']}** (+ 표시용 선 연구 {extra.get('break_tests', 0)}회)\n")
nok = sum(r["ok"] for r in V["rows"]); npos = sum(r["skill"] > 0 for r in V["rows"])
L.append("## 한 줄 결론\n")
ntest = sum(bool(r.get("tested")) for r in V["rows"]); nraw = sum(bool(r.get("ok_raw")) for r in V["rows"])
L.append(f"- 뒤 기간에서 {len(V['rows'])}칸 가운데 {len(V['rows']) - ntest}칸은 앞 기간에서 계수가 0 이 되어 확률이 평소 값 그대로입니다(반영 안 함, 시험 대상 아님). 시험한 **{ntest}칸** 가운데 한 칸씩 따로 보면 {nraw}칸이 평소 확률(기저율)보다 나았고, 여러 칸을 한꺼번에 본 것을 보정(Holm, 한쪽 5%)하면 **{nok}칸**이 남습니다. 숫자상 조금이라도 나았던 칸은 {npos}칸입니다.")
L.append("- 뒤 기간은 **두 번** 계산했습니다. 두 번째는 '평소 확률'을 세는 방식을 고친 뒤(종목 자체 횟수를 성기게 뽑은 표본이 아니라 모든 봉에서 셈)이고 방법 선택은 그대로입니다. 첫 번째 때 다른 방법 21가지의 뒤 기간 성적도 참고용으로 함께 봤습니다. 따라서 이 기간은 더 이상 깨끗한 시험 구간이 아닙니다(아래 '첫 번째와 두 번째' 표).")
L.append("- 평소 확률 자체가 뒤 기간에서 치우쳤습니다(평소 확률 평균 - 실제 오른 비율): " + ", ".join(f"{g} {min(b) * 100:+.1f}~{max(b) * 100:+.1f}%p" for g, b in {g: [r['bias'] for r in V['rows'] if r['group'] + ' ' + r['iv'] == g] for g in dict.fromkeys(r['group'] + ' ' + r['iv'] for r in V['rows'])}.items()) + ". 화면 확률도 같은 만큼 치우칠 수 있습니다.")
L.append("- " + V["note"][2] + " p값만 더 많이 뽑아 다시 낸 것이고 뒤 기간 자료·계수·예측은 두 번째 계산 그대로입니다(세 번째로 연 것이 아닙니다).")
L.append("- " + V["note"][3])
L.append("- 종목 간 순위는 검증하지 않았습니다. 확률이 움직인 폭을 '같은 시각 전체 평균'과 '종목별 나머지'로 나눠 따로 잰 값은 뒤 기간 표의 '시점 몫', '종목 몫' 열에 있습니다.")
sk = [r["skill"] for r in V["rows"]]
L.append(f"- 오차가 줄어든 정도(skill)는 칸 평균 {pct(sum(sk) / len(sk))}, 가장 좋은 칸 {pct(max(sk))}, 가장 나쁜 칸 {pct(min(sk))}입니다. 좋게 봐도 '평소 확률에서 1~3%p 움직이는' 수준이고, 이것만으로 사고팔 근거가 되지는 않습니다.")
L.append(f"- 닮은 과거에서 실제로 오른 비율을 보정 없이 그대로 믿으면 평소 확률만 말할 때보다 오차가 {abs(V['raw_back']['skill']) * 100:.2f}% {'줄어듭니다' if V['raw_back']['skill'] > 0 else '늘어납니다'}. 그래서 화면 확률은 평소 값 쪽으로 크게 당긴 값입니다.\n")
L.append("## 방법\n")
L.append("""1. **지표(특징)**: 모든 값은 그 봉까지의 자료로만 계산합니다. 가격 차이는 변동성(최근 20봉·100봉 로그수익률 표준편차의 제곱평균) 단위로, MACD·매물대는 ATR(14) 단위로 나눠 종목·가격대가 달라도 견줄 수 있게 했습니다.
   - 지표 상태 24개: 10·20·60·200선과의 거리, 20·60선 기울기, RSI(14), MACD 막대·선, 볼린저 위치·폭, 거래량(직전 20봉 대비, 5봉/60봉), 매물대(최근 120봉 POC)와의 거리, 120봉 고저 안 위치, 피보나치 되돌림과 구간 방향, 60봉 회귀 채널 기울기·위치·맞음 정도, 변동성 국면, 1년 고점과의 거리, 250봉 장기 채널 위치·기울기.
   - 가격 경로 9개: 1·2·3·5·8·13·21·34·55봉 전 대비 수익률(변동성×√봉수로 나눔).
   - 스윙 고점/저점은 ATR의 4배만큼 되돌린 뒤에야 확정합니다. 피보나치 구간은 '마지막 확정 꼭짓점 → 그 뒤 지금까지의 극값'입니다(처음에는 '확정된 마지막 두 꼭짓점'이었는데, 큰 하락이 진행 중이면 늘 '전부 되돌림'이 되어 정보가 없어서 뒤 기간을 열기 전에 정의를 고쳤습니다).
   - 표준화 상수는 2015년 이전 주식 일봉에서 잰 평균·표준편차(scale_const.py)로 고정했습니다.
2. **닮은 과거 찾기**: 거리 = (지표 상태 차이 제곱 평균)×ws + (가격 경로 차이 제곱 평균)×wp. 같은 그룹·같은 봉의 모든 종목 과거(같은 종목 포함, 화면에 종목 이름 표시)에서 가장 가까운 K개. 결과(가장 긴 기간 뒤 종가)가 그 시점에 이미 나와 있는 봉만 후보입니다.
3. **겹침 제거**: 같은 시기(일봉 90일, 4시간봉 7일, 1시간봉 3일 단위)에 뽑힌 이웃은 종목이 달라도 한 묶음으로 세고 묶음마다 같은 무게를 줍니다. 실질 표본 수(neff) = 묶음 수.
4. **확률**: 평소 확률(종목 자체 비율을 그룹 비율 쪽으로 m봉만큼 당긴 값) + a×Σ(지표별 '같은 구간이었을 때 오른 비율 - 그룹 평소 비율') + k×(닮은 과거에서 오른 비율 - 그룹 평소 비율). a, k 는 앞 기간 질의에서 최소제곱으로 맞춘 값(0 이상)이고 그룹·봉·기간마다 다릅니다. 이유(pp)는 이 식의 항 그대로입니다.
5. **예상 범위(구름)**: 닮은 과거들의 실제 이후 수익률(지금 변동성/그때 변동성 배율로 크기만 맞춤)의 분위수. 오른 사례와 내린 사례의 무게를 조정해 분포에서 '오를 비율'이 위 확률과 같게 한 뒤, 80%·50% 범위가 실제로 그만큼 들어오도록 앞 기간에서 폭 배율을 정했습니다.
6. **등급**: 뒤 기간에서 skill 의 90% 범위 아래쪽이 0보다 큰 칸이고, 확률이 평소 값에서 2%p 이상이면서 닮은 사례 오차(90%)보다 크게 움직였을 때만 '상승 우세/하락 우세'. 그 밖은 '뚜렷하지 않음'. (화면은 등급 대신 확률 숫자를 보여 줍니다.)
7. **3배·인버스 상품**(SOXL, TQQQ, SOXS 등)은 일반 지수와 섞지 않고 같은 종류끼리만 견주며 평소 확률도 자기 과거만 씁니다. 따로 검증하지 못해 지수·ETF 묶음의 가중치를 빌려 씁니다. 거래량이 없는 지수는 거래량·매물대 근거를 뺍니다.
""")
L.append("## 대상과 뺀 것\n")
for (g, iv), v in G.items(): L.append(f"- {g} {iv}: {len(v)}개")
L.append(f"- 최소 길이: 일봉 {core.MINBARS['1d']}봉, 4시간봉 {core.MINBARS['4h']}봉, 1시간봉 {core.MINBARS['1h']}봉. 이보다 짧거나 마지막 봉 근처에 끊김이 있는 차트는 result.json 의 skipped 에 까닭과 함께 적습니다{(' (이번 계산에서 ' + str(extra['skipped']) + '개)') if 'skipped' in extra else ''}.")
L.append(f"- 장기 채널(250봉) 특징 때문에 지표가 자리 잡는 봉 수를 {core.WARM}봉으로 잡았습니다. 종목마다 처음 {core.WARM}봉은 사례로 쓰지 못합니다(220봉으로 잡았을 때보다 종목당 30봉씩 줄어듦).\n")
L.append("## 검증 설계\n")
L.append(f"""- 과거 시점마다 그때까지 결과가 나온 자료만으로 예측(walk-forward). 그룹당 질의 약 4만 개(성기게 뽑음), 후보는 그룹당 최대 25만 봉(성기게 뽑음).
- 앞/뒤 기간 경계: {', '.join(f'{k} {v}' for k, v in validate.SPLIT.items())}. 앞 기간은 다시 60%(계수 맞춤)와 40%(방법 고르기)로 나눴습니다.
- 기저율 종류(그룹 비율만 / 종목 비율을 m=300·1000·3000·10000봉만큼 당김) 5가지와 방법 {V['ntried'] - 5}가지를 앞 기간의 고르기 구간에서 견줬습니다(첫 번째 계산 때는 m 3가지였고, 두 번째 계산에서 종목 자체 횟수의 단위가 바뀌어 10000을 더했습니다). 고른 기준: 18칸 skill 평균이 가장 높은 것. 방법은 첫 번째 계산 때 고른 것을 그대로 두고, 두 번째 계산에서는 m·계수·구름 폭 배율만 앞 기간에서 다시 맞췄습니다.
- 오차 범위: 같은 시기 묶음(일봉 91일, 4시간봉 14일, 1시간봉 7일)을 통째로 다시 뽑는 부트스트랩 1000회의 5~95%.
- 기저율 m = {V['m']}봉.
""")
L.append("## 앞 기간(방법 고르기) 결과\n")
L.append("```\n" + front + "\n```\n")
L.append("## 뒤 기간 결과 (두 번째 계산)\n")
L.append("| 그룹 | 봉 | 기간 | 질의 수 | 시기 묶음 | Brier | 기저율 Brier | skill | 90% 범위 | 앞 기간 skill | k | 시험 | p | 보정 전 | 보정 뒤(Holm) | 평소 확률 치우침 | 시점 몫 skill | 종목 몫 skill(90% 범위) |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for r in V["rows"]:
    c = V["const"][f"{r['group']}|{r['iv']}"]["h"][str(r["h"])]
    L.append(f"| {r['group']} | {r['iv']} | {r['h']} | {r['n']:,} | {r['nblock']} | {r['brier']:.5f} | {r['brier_base']:.5f} | {pct(r['skill'])} | {pct(r['skill_lo'])} ~ {pct(r['skill_hi'])} | {pct(r['skill_front'])} | {c['k']} | {'시험' if r['tested'] else '반영 안 함'} | {r['p'] if r['tested'] else '-'} | {('O' if r['ok_raw'] else 'X') if r['tested'] else '-'} | {(('O(여유 얇음)' if r.get('thin') else 'O') if r['ok'] else 'X') if r['tested'] else '-'} | {r['bias'] * 100:+.1f}%p | {pct(r['skill_time'])} | {pct(r['skill_xs'])} ({pct(r['skill_xs_lo'])} ~ {pct(r['skill_xs_hi'])}) |")
L.append(f"\nskill = 1 - Brier/기저율 Brier. 0이면 기저율과 같고, 마이너스면 기저율보다 나쁩니다. p = 시기 묶음을 {V['rows'][0].get('p_nb', 10000):,}번 다시 뽑았을 때 skill 이 0 이하였던 비율(90% 범위는 1만 번). 통과 칸 가운데 p 가 기준의 절반을 넘는 칸은 '여유 얇음'으로 표시. 보정 뒤 = 시험한 칸만 분모로 한 Holm 보정(한쪽 5%). 평소 확률 치우침 = 평소 확률 평균 - 실제 오른 비율. 시점 몫 = 확률이 움직인 폭 가운데 같은 시각 전체 평균만 쓴 skill, 종목 몫 = 그 평균을 뺀 나머지만 쓴 skill.\n")
_v1 = H / "tmp" / "v1" / "valid.json"
if _v1.exists():
    V1 = json.loads(_v1.read_text(encoding="utf8")); o1 = {(r["group"], r["iv"], r["h"]): r for r in V1["rows"]}
    L.append("### 첫 번째와 두 번째 뒤 기간 계산\n")
    L.append(f"첫 번째({V1.get('made')}): 종목 자체 횟수를 성기게 뽑은 후보 표본에서 셈, 당김 세기 m={V1.get('m')}(단위가 달라 두 번째 값과 바로 견줄 수 없음), 통과 판정은 칸마다 따로(90% 범위 아래쪽 > 0). 두 번째({V.get('made')}): 종목의 모든 봉에서 셈, m={V.get('m')}(앞 기간에서 다시 고름), 미국 자료에서 거래 없이 채워진 날을 뺌, 지수·ETF 묶음에서 미국 후보의 준비 시각을 하루 늦춤, 통과 판정은 Holm 보정. 방법(닮은꼴 K=300)은 그대로입니다. 결과가 좋아졌든 나빠졌든 그대로 적습니다.\n")
    L.append("| 그룹 | 봉 | 기간 | 첫 번째 skill (90% 범위) | 첫 번째 k | 첫 번째 판정 | 두 번째 skill (90% 범위) | 두 번째 k | 두 번째 판정(보정 전 → 뒤) | 평소 확률 평균 첫 → 두 번째 | 실제 오른 비율 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in V["rows"]:
        a = o1.get((r["group"], r["iv"], r["h"])); c1 = V1["const"][f"{r['group']}|{r['iv']}"]["h"][str(r["h"])]; c2 = V["const"][f"{r['group']}|{r['iv']}"]["h"][str(r["h"])]
        L.append(f"| {r['group']} | {r['iv']} | {r['h']} | {pct(a['skill'])} ({pct(a['skill_lo'])} ~ {pct(a['skill_hi'])}) | {c1['k']} | {'O' if a['ok'] else 'X'} | {pct(r['skill'])} ({pct(r['skill_lo'])} ~ {pct(r['skill_hi'])}) | {c2['k']} | {'반영 안 함' if not r['tested'] else ('O' if r['ok_raw'] else 'X') + ' → ' + ('O' if r['ok'] else 'X')} | {a['base_mean'] * 100:.1f}% → {r['base_mean'] * 100:.1f}% | {r['up_rate'] * 100:.1f}% |")
    L.append(f"\n첫 번째 계산의 통과 칸은 {sum(x['ok'] for x in V1['rows'])}칸(보정 없음)이었습니다.\n")
L.append("### 보정표 (뒤 기간, 예측 구간별 실제 오른 비율)\n")
for c in V["calib"]:
    L.append(f"- {c['group']} {c['iv']}: " + ", ".join(f"예측 {b['p'] * 100:.0f}% → 실제 {b['obs'] * 100:.0f}% ({b['n']:,}건)" for b in c["bins"]))
L.append("\n### 다른 방법의 뒤 기간 성적 (참고용. 고르는 데 쓰지 않았고, 이것을 보고 방법을 바꾸지 않았습니다)\n")
for k, v in sorted(V["others_back"].items(), key=lambda x: -x[1][0]): L.append(f"- {k}: 칸 평균 skill {pct(v[0])}, 플러스 {v[1]}/{v[2]}칸")
L.append("\n### 구간별 (뒤 기간): 거래대금 순위, 처음 103개 목록과 나중에 넣은 종목\n")
for s in V["segments"]:
    L.append(f"- {s['group']} {s['iv']} · {s['seg']}: " + ", ".join(f"{r['h']}봉 {pct(r['skill'])} ({pct(r['skill_lo'])}~{pct(r['skill_hi'])}, {r['n']:,}건)" for r in s["rows"]))
L.append("\n코인 거래대금 순위는 최근 180일 일봉의 종가×거래량 중앙값(원화는 1,400원=1달러로 환산)으로 매겼습니다. 순위 자체가 지금 기준이라 과거 시점의 유동성과는 다를 수 있습니다.\n")
L.append("### 예상 범위(구름) 적중률 (뒤 기간)\n")
L.append("| 그룹 | 봉 | 기간 | 80% 범위 적중 | 50% 범위 적중 | 폭 배율(80/50) | 평소 분포 적중(80/50) | 폭(평소 분포=1) | 구간 점수(평소 분포=1, 작을수록 좋음) |")
L.append("|---|---|---|---|---|---|---|---|---|")
for c in V.get("cover", []):
    L.append(f"| {c['group']} | {c['iv']} | {c['h']} | {c['in80'] * 100:.1f}% | {c['in50'] * 100:.1f}% | {c['s80']}/{c['s50']} | {c['in80_base'] * 100:.1f}% / {c['in50_base'] * 100:.1f}% | {c['width_ratio']:.3f} | {c['score_ratio']:.3f} |")
L.append("\n'평소 분포'는 같은 그룹 과거 전체의 수익률을 변동성만 맞춰 쓴 무조건 분위수(같은 방식으로 앞 기간에서 폭 보정)입니다. 폭과 구간 점수가 1 근처면 닮은 과거로 만든 구름이 평소 분포보다 좁지도 정확하지도 않다는 뜻입니다.\n")
L.append("### 보정 전 비율\n")
L.append(V["note"][-2] + "\n")
L.append("## 트레이딩뷰 간단판(한 종목 과거만) 뒤 기간 성적\n")
L.append("| 그룹 | 봉 | 기간 | 질의 수 | 당김 상수 λ | skill(종목 자체 평소 비율 대비) | 90% 범위 |")
L.append("|---|---|---|---|---|---|---|")
for r in V["pine"]: L.append(f"| {r['group']} | {r['iv']} | {r['h']} | {r['n']:,} | {r['lam']} | {pct(r['skill'])} | {pct(r['skill_lo'])} ~ {pct(r['skill_hi'])} |")
if "break" in extra:
    L.append("\n## 선택 연구: 세 번 이상 닿은 선을 종가로 넘은(깬) 뒤 (앞 기간만)\n")
    L.append(extra["break"] + "\n")
def plan_section():
    """추천 진입가·손절가·목표가 절: 규칙 설명은 plan.py 의 상수에서, 숫자는 result.json 에서 직접 집계한다."""
    import plan as PL
    rp = H / "result.json"
    if not rp.exists(): return ["\n## 추천 진입가·손절가·목표가(plan)와 과거 빈도\n", "result.json 이 없어 집계하지 못했습니다.\n"]
    R = json.loads(rp.read_text(encoding="utf8")); o = ["\n## 추천 진입가·손절가·목표가(plan)와 과거 빈도\n"]
    o.append(f"집계한 파일: result.json (만든 때 {R.get('made')}, 차트 {len(R['charts']):,}개). 이 절의 숫자는 gen_docs.py 가 그 파일에서 직접 센 값입니다. 수준은 plan.py 가 이미 계산한 구조에서 규칙으로만 뽑고(자료에 맞춘 숫자 없음), 매수만 다루며 모든 종목·봉에 같은 규칙입니다.\n")
    o.append(f"""- **후보**: 살아 있는 고점선(저항으로만)·저점선(지지로만)과 깨진 선의 오늘 값, 장기 선, 거래가 가장 많았던 가격과 거래 많은 구간의 위·아래 끝, 피보나치, 20·60·200선, 직전 큰 꼭짓점과 최근 극값, 120봉 최고·최저. 평균 변동폭(ATR) {PL.MERGE:g}배 안의 후보는 한 묶음(값은 평균).
- **강한 자리**: 근거가 2개 이상 겹쳤거나, 선·큰 꼭짓점·120봉 최고가(최저가)·거래가 가장 많았던 가격. 이동평균 하나, 피보나치 한 줄, 매물대 끝 하나만 있는 자리는 약한 자리.
- **눌림 매수**: 현재가 아래 {PL.FAR:g} ATR 안의 가장 가까운 지지에서 진입({PL.NEAR:g} ATR 안이면 현재가, 없으면 현재가 - 1 ATR). 손절은 지지가 강한 자리면 그 아래 {PL.STOP_S:g} ATR, 약한 자리면 {PL.STOP:g} ATR(그 자리 바로 아래 {PL.MERGE:g} ATR 안에 다른 지지가 있으면 그 지지 아래 {PL.MERGE:g} ATR).
- **돌파 매수**: 현재가에서 {PL.BRK_FAR:g} ATR 안의 저항(강한 저항 먼저)보다 {PL.BRK:g} ATR 위에서 종가가 끝나면 다음 봉 시가에 진입. 손절은 넘어선 저항이 강하면 그 아래 {PL.STOP_S:g} ATR, 약하면 {PL.STOP:g} ATR. {PL.BRK_FAR:g} ATR 안에 저항이 없으면 돌파 계획을 내지 않습니다.
- **목표가 1**: 진입가 위(최소 {PL.TGAP:g} ATR) 가장 가까운 강한 저항. 너무 멀면(손익비 > {PL.RR_MAX:g}) 그 앞의 약한 저항 가운데 손익비 {PL.RR_MIN:g}~{PL.RR_MAX:g} 인 첫 자리로 당깁니다. 강한 저항이 없으면 진입 + 위험의 {PL.RR_DEF:g}배. 목표가 2 = 그다음 강한 저항.
- **flags(규칙으로 걸리는 것, 가격 구조만 봄)**: 손익비 < {PL.RR_MIN:g} 또는 > {PL.RR_MAX:g}, 목표가가 예상 범위(가장 긴 기간의 위쪽 90% 선) 밖, 손절 폭 > {PL.RISK_MAX * 100:g}% 또는 왕복 비용의 {PL.RISK_COST:g}배 미만, 하락 추세 한가운데의 눌림 매수, 가까운 지지 없음.
- **perf(닮은 과거 성적으로 본 주의, flags 와 따로)**: 닮은 과거에서 체결 건당 평균 순수익이 마이너스, 목표 먼저 도달이 {PL.WIN_MIN * 100:g}% 미만.
- **과거 빈도(stat)**: 그 차트의 닮은 과거에 같은 계획을 적용(닮은 날 종가 = 현재가, 그 뒤 경로는 '지금 변동성/그때 변동성' 배율로 맞춤). 같은 봉에서 손절과 목표가 다 닿으면 손절, 끝까지 결말이 없으면 끝 종가로 정산, 왕복 비용({', '.join(f'{k} {v * 100:.2f}%' for k, v in PL.COST.items())})을 뺍니다. '아무 때나'는 같은 계획을 같은 그룹의 무작위 과거에 똑같이 적용한 값(win_base, ev_base)입니다.
""")
    rows = []
    for c in R["charts"]:
        for kind in ("pull", "brk"):
            q = (c.get("plan") or {}).get(kind)
            if not q or q.get("entry") is None: rows.append((c["group"] + " " + c["iv"], kind, None, None, None)); continue
            st = q.get("stat") or {}
            ok = st.get("n", 0) > 0 and st.get("win") is not None and st.get("win_base") is not None and st.get("ev_base") is not None
            rows.append((c["group"] + " " + c["iv"], kind, st if ok else None, list(q.get("flags") or []), list(q.get("perf") or [])))
    nm = {"pull": "눌림 매수", "brk": "돌파 매수"}
    for kind in ("pull", "brk"):
        allk = [r for r in rows if r[1] == kind]; made = [r for r in allk if r[3] is not None]
        o.append(f"- {nm[kind]}: 차트 {len(allk):,}개 가운데 계획이 나온 것 {len(made):,}개(못 낸 것 {len(allk) - len(made):,}개), flags 없는 것 {sum(1 for r in made if not r[3]):,}개, flags 도 perf 도 없는 것 {sum(1 for r in made if not r[3] and not r[4]):,}개.")
    o.append("\n| 묶음 | 계획 | 그룹 | 계획 수 | 목표 먼저: 닮은 과거 | 아무 때나 | 차이 | 평균 순수익: 닮은 과거 | 아무 때나 | 차이 |\n|---|---|---|---|---|---|---|---|---|---|")
    sets = (("(a) 전체", lambda r: True), ("(b) flags 없음", lambda r: not r[3]), ("(c) flags·perf 없음", lambda r: not r[3] and not r[4]))
    mean = lambda v: sum(v) / len(v)
    for sn, f in sets:
        for kind in ("pull", "brk"):
            sub = [r for r in rows if r[1] == kind and r[2] is not None and f(r)]
            for g in ["전체"] + list(dict.fromkeys(r[0] for r in rows)):
                z = [r[2] for r in sub if g == "전체" or r[0] == g]
                if not z: o.append(f"| {sn} | {nm[kind]} | {g} | 0 | - | - | - | - | - | - |"); continue
                w, wb, e, eb = mean([x["win"] for x in z]), mean([x["win_base"] for x in z]), mean([x["ev"] for x in z]), mean([x["ev_base"] for x in z])
                o.append(f"| {sn} | {nm[kind]} | {g} | {len(z):,} | {w * 100:.1f}% | {wb * 100:.1f}% | {(w - wb) * 100:+.1f}%p | {e * 100:+.2f}% | {eb * 100:+.2f}% | {(e - eb) * 100:+.2f}%p |")
    o.append("""
읽는 법과 주의:

- (a)와 (b)는 가격 구조만으로 나눈 묶음이라 '닮은 과거 대 아무 때나'의 차이를 그대로 볼 수 있습니다. 차이가 0 근처면 닮은 모양이라서 유리하다는 증거가 없다는 뜻입니다.
- **(c)는 닮은 과거의 성적이 나쁜 계획(perf)을 뺀 묶음, 즉 성적으로 고른 묶음입니다. 여기서 닮은 과거 쪽 숫자가 좋아 보이는 것은 선택 효과입니다**(성적이 좋은 것만 남겼으니 남은 것의 성적이 좋은 것은 당연함). 앞으로도 그만큼 좋다는 근거가 아닙니다.
- 모든 차트가 같은 날의 계산이라 서로 독립이 아닙니다. 차이의 오차 범위는 낼 수 없고, 하루치 결과로 결론을 낼 수 없습니다.
- 순수익이 플러스로 보이는 것에는 지금 명단에 남아 있는 종목만 쓴 것(생존 편향)과 과거 상승장의 영향이 섞여 있습니다. 손절가를 뚫는 갭 말고는 미끄러짐을 넣지 않았습니다.
""")
    return o


L += plan_section()
if "more" in extra:
    L.append("\n## 결과 파일을 만들 때 더한 처리\n")
    L.append(extra["more"] + "\n")
L.append("\n## 자료 점검과 처리\n")
L.append("""- 고가<max(시가, 종가), 저가>min(시가, 종가)인 봉(한국 주식 종목당 1~5개): 고가·저가를 시가·종가에 맞춰 고침.
- 값이 0 이하이거나 빈 봉, 시각이 겹친 봉: 뺌.
- 한국 주식: 가격제한폭(2015-06-15 전 15%, 뒤 30%)을 넘는 하루 변동(2000-05-31 여러 종목 +21~27%, SK하이닉스 2001-11-12 +32%, 한화오션 2017-10-30 -57% 등)과 20일 넘는 거래정지 뒤 첫 봉(LG화학 2009-04, NAVER 2013-08, 에코프로 2021-05 분할 등)은 '끊김'으로 표시. 끊김을 지나가는 수익률은 사례에서 빼고, 끊김 뒤 60봉은 지표를 쓰지 않음. 가격을 임의로 고치지는 않았음.
- 미국 주식: 하루 +150% 초과 또는 -65% 미만(NVR 1993-10-01 +2633%, HUBB 1994-10-31 +886%, TSCO 1994-02-18 +225%, HST 1993-10-12 -81%, KDP 2018-07-10 -82%[특별배당 미반영], MO 2008-03-31 -70%[분사 미반영], HUM 1993-03-08 -66%, PWR 2002-07-02 -68%, MRNA 2026-08-19 +177% 등)과 12일 넘는 공백을 끊김으로 처리. 이 가운데 일부(MRNA, PWR)는 실제 급변일 수 있지만 가려낼 근거가 없어 보수적으로 뺌. AAPL 2000-09-29 -52%, MSTR 2000-03-20 -62%, SOXL 2026-11 의 ±40% 같은 것은 거래량과 관련 지수 움직임이 맞아 실제로 보고 그대로 둠.
- 그보다 작은 분사·특별배당 미반영(-65%보다 작은 하락)은 가려내지 못했음. 배당은 수익률에 넣지 않음(가격만).
- 코인: 봉이 4개 이상 빠진 자리(거래 없음·점검), 한 봉에 8배 넘는 변동(STRAX 2024-03-28, SUN 2021-06-18 의 액면 변경)을 끊김으로 처리. DOGE 2021-01-28 +392% 같은 실제 급등은 그대로 둠.
- 거래량이 0인 봉: 거래량 지표를 중립(0)으로. 최근 120봉의 절반 넘게 거래량이 없으면(지수) 거래량·매물대 근거를 화면과 확률 계산에서 뺌.
""")
L.append("## 한계\n")
L.append("""- **생존 편향**: 지수 구성 종목은 2026-12-22 현재 명단입니다. 과거에 지수에서 빠지거나 상장폐지된 종목이 없어서 '평소 오를 확률'이 실제보다 높습니다. 코인도 지금 거래되는 것만 있습니다.
- 같은 시기의 종목들은 함께 움직이므로 질의 수가 수만 개여도 독립된 정보는 '시기 묶음' 수(표의 시기 묶음 열) 정도입니다.
- 방법을 고르는 데 앞 기간을 썼지만 특징 정의·구간 경계·겹침 단위 같은 설계 선택은 전체 자료의 성질을 아는 상태에서 했습니다. 뒤 기간은 두 번 계산했고(두 번째는 평소 확률 계산 방식 수정), 첫 번째 때 다른 방법 21가지의 뒤 기간 성적도 함께 봤습니다. 방법 선택은 바꾸지 않았지만 이 기간은 더 이상 깨끗한 시험 구간이 아닙니다.
- 표본 선택: 과거 봉은 '그 뒤 가장 긴 기간까지 끊김(거래정지·빠진 봉·자료 오류로 본 급변)이 없는 봉'만 후보와 질의로 씁니다. 끊기기 직전의 봉들은 빠지므로, 상장폐지·거래정지 직전의 움직임은 결과에 들어 있지 않습니다.
- 미국 주식에서 하루 -33%~-65% 급락(미국 묶음 원본 기준 134건)은 분사·특별배당 미반영일 가능성이 있지만 고치지 않고 그대로 썼습니다. 고치지 않은 까닭: 어느 것이 분사·특별배당이고 어느 것이 실제 급락인지 이 자료만으로 가릴 수 없고, 자료 처리를 바꾸면 지표와 후보가 달라져 앞·뒤 기간 검증을 또 다시 해야 하기(뒤 기간을 세 번째로 열게 되기) 때문입니다. 하루 +150% 초과·-65% 미만만 자료 오류로 보고 이어 붙이지 않았습니다.
- 거래 없이 채워진 날(거래량 0, 고가=저가, 종가가 전날과 같음)은 뺐습니다(미국 91종목 14,554봉). 이런 날이 원본의 30%를 넘는 4종목(AMCR, FER, FERG, SW)은 화면에서 뺐습니다.
- 수수료·세금·체결 차이를 넣지 않았습니다. 이 프로젝트의 단타 연구처럼, 확률이 평소와 1~3%p 다른 정도로는 비용을 넘기 어렵습니다.
- 후보와 질의를 성기게 뽑았습니다(계산 시간 때문에). 닮은 사례의 날짜가 며칠 단위로 듬성듬성한 까닭입니다.
- 코인 거래대금 구간과 '나중에 넣은 종목' 성적은 같은 뒤 기간을 나눠 본 것이라 따로 검증한 것이 아닙니다.
- 표시용 선(세 번 닿은 고점선·저점선, 장기 보기)은 chan.py 가 일반 가격(로그 아님) 직선으로 계산하며 확률 계산에 들어가지 않습니다. 화면 축이 일반 가격이면 그대로 직선입니다.
""")
(H / "REPORT.md").write_text("\n".join(L), encoding="utf8")

# ---------------------------------------------------------------- SPEC_PINE.md
P = validate.PINE; S = []
S.append("# 트레이딩뷰 Pine v6 간단판 명세 (한 종목 과거만)\n")
S.append("화면의 큰 엔진과 같은 생각을 한 종목 차트 안에서만 구현합니다. 마지막 봉에서만 한 번 계산하므로(barstate.islast) 5,000봉에서도 반복 한도 안입니다(5,000봉 × 특징 9개 ≈ 4.5만 번 계산).\n")
S.append("## 1. 봉마다 저장할 값 (모두 그 봉까지의 값, 미래 참조 없음)\n")
S.append("```\nr    = math.log(close / close[1])\nsig  = math.sqrt((math.pow(ta.stdev(r, 20), 2) + math.pow(ta.stdev(r, 100), 2)) / 2)   // 변동성 단위 (ta.stdev 는 biased=false 로: 표본 표준편차)\natr  = ta.rma(ta.tr(true), 14)\n```")
S.append("| 이름 | 계산(원값) | 가운데 | 나눌 값 |\n|---|---|---|---|")
raw = {"d20": "log(close / sma(close,20)) / (sig × √10)", "d60": "log(close / sma(close,60)) / (sig × √30)", "d200": "log(close / sma(close,200)) / (sig × √100)",
       "rsi": "(ta.rsi(close,14) - 50) / 15", "macdh": "(MACD(12,26,9) 막대) / atr", "bbp": "(close - sma(close,20)) / ta.stdev(close,20,biased=true)",
       "vol1": "log(volume / sma(volume,20)[1])  (거래량 0이면 0)", "p5": "log(close / close[5]) / (sig × √5)", "p21": "log(close / close[21]) / (sig × √21)"}
for k in P: S.append(f"| {k} | {raw[k]} | {CENTER[k]} | {SCALE[k]} |")
S.append("\n특징 = clamp((원값 - 가운데) / 나눌 값, -4, 4). 9개를 배열(array<float>)에 봉마다 push 합니다. 처음 250봉은 쓰지 않습니다.\n")
S.append("## 2. 마지막 봉에서의 계산\n")
S.append(f"""기간 H 는 봉 종류에 따라 일봉 5/20/60, 4시간봉 6/18/42, 1시간봉 4/24/72 (Hmax = 가장 긴 것).

1. 후보 = 과거 봉 s 가운데 `bar_index - {validate.PINE_N} <= s <= bar_index - Hmax` 이고 250봉 예열이 끝난 봉. 후보가 300개보다 적으면 "자료 부족"만 표시.
2. 거리 d(s) = Σ(특징_i(지금) - 특징_i(s))² (9개, 가중 없음).
3. 가장 가까운 K = {validate.PINE_K}개를 고릅니다(크기 K 짜리 정렬 배열에 끼워 넣기).
4. 겹침 제거: 묶음 번호 = floor(time(s) / 묶음 길이). 묶음 길이는 일봉 90일, 4시간봉 7일, 1시간봉 3일. 같은 묶음의 이웃은 평균 내어 한 표로 셉니다.
   p_knn(H) = 묶음별 [close[s+H] > close[s] 인 비율]의 평균, neff = 묶음 수.
5. 평소 비율 base(H) = 모든 후보 s 에서 close[s+H] > close[s] 인 비율.
6. 확률 up(H) = base(H) + λ × (p_knn(H) - base(H)), 0.03~0.97 로 자름. dn = 1 - up.
7. 표시: 기간별 up/dn, base, neff, 그리고 이웃들의 H봉 뒤 수익률(지금 sig / 그때 sig 배율을 1/3~3 으로 잘라 로그수익률에 곱함)의 10/25/50/75/90 분위수. 닮은 날은 label 로 표시.
""")
S.append("## 3. 당김 상수 λ 와 뒤 기간 성적\n")
S.append("λ 는 큰 엔진과 같은 방식(앞 기간 최소제곱, 0 이상)으로 정했고, 아래는 뒤 기간에서 '그 종목 자체의 평소 비율'과 견준 성적입니다.\n")
S.append("| 그룹 | 봉 | 기간 | λ | skill | 90% 범위 | 질의 수 |\n|---|---|---|---|---|---|---|")
for r in V["pine"]: S.append(f"| {r['group']} | {r['iv']} | {r['h']} | {r['lam']} | {pct(r['skill'])} | {pct(r['skill_lo'])} ~ {pct(r['skill_hi'])} | {r['n']:,} |")
ps = [r["skill"] for r in V["pine"]]; pok = sum(r["skill_lo"] > 0 for r in V["pine"])
S.append(f"\n요약: 칸 평균 skill {pct(sum(ps) / len(ps))}, 90% 범위 아래쪽이 0보다 큰 칸 {pok}/{len(ps)}. ")
S.append("Pine 스크립트는 그룹을 알 수 없으므로 λ 를 입력값(input.float)으로 두고 기본값은 표에서 해당 그룹·봉의 값을 쓰세요(주식 일봉이면 미국/한국 값, 코인이면 코인 값). λ 가 0인 칸은 닮은 과거가 평소 비율보다 나은 근거가 없었다는 뜻이므로 평소 비율만 보여 주는 것이 정직합니다.\n")
S.append("## 4. 주의\n")
S.append("- 간단판은 한 종목 과거만 보므로 실질 표본 수가 보통 10~25묶음뿐입니다. 큰 엔진(같은 그룹 전체)과 숫자가 다릅니다.\n- request.security 로 다른 종목을 끌어오지 않습니다. 재계산(repaint) 방지를 위해 확정된 봉(barstate.isconfirmed) 기준으로 계산하세요.\n- 스윙·피보나치·매물대·채널 특징은 Pine 반복 한도를 생각해 뺐습니다(9개 특징만).")
(H / "SPEC_PINE.md").write_text("\n".join(S), encoding="utf8")
print("REPORT.md, SPEC_PINE.md 작성")
