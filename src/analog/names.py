"""분석할 차트 목록. (야후 기호, 이름, 트레이딩뷰 기호)"""
US = """NVDA 엔비디아 NASDAQ|AAPL 애플 NASDAQ|MSFT 마이크로소프트 NASDAQ|GOOGL 알파벳(구글) NASDAQ|AMZN 아마존 NASDAQ|META 메타 NASDAQ|TSLA 테슬라 NASDAQ|AVGO 브로드컴 NASDAQ|MU 마이크론 NASDAQ|AMD AMD NASDAQ|INTC 인텔 NASDAQ|QCOM 퀄컴 NASDAQ|TSM TSMC NYSE|ASML ASML NASDAQ|AMAT 어플라이드머티어리얼즈 NASDAQ|LRCX 램리서치 NASDAQ|ARM ARM NASDAQ|MRVL 마벨 NASDAQ|PLTR 팔란티어 NASDAQ|PANW 팔로알토 NASDAQ|CRWD 크라우드스트라이크 NASDAQ|ORCL 오라클 NYSE|CRM 세일즈포스 NYSE|NFLX 넷플릭스 NASDAQ|COIN 코인베이스 NASDAQ|MSTR 스트래티지 NASDAQ|RKLB 로켓랩 NASDAQ|IONQ 아이온큐 NYSE|SMCI 슈퍼마이크로 NASDAQ|MRNA 모더나 NASDAQ|LLY 일라이릴리 NYSE|UNH 유나이티드헬스 NYSE|JNJ 존슨앤드존슨 NYSE|JPM JP모건 NYSE|V 비자 NYSE|BRK-B 버크셔해서웨이 NYSE|WMT 월마트 NASDAQ|COST 코스트코 NASDAQ|KO 코카콜라 NYSE|XOM 엑슨모빌 NYSE|CAT 캐터필러 NYSE|BA 보잉 NYSE|GE GE에어로스페이스 NYSE|DIS 디즈니 NYSE"""
ETF = """^GSPC S&P500지수 SP|^IXIC 나스닥종합지수 NASDAQ|^DJI 다우지수 DJ|^KS11 코스피지수 KRX|^KQ11 코스닥지수 KRX|^SOX 필라델피아반도체지수 NASDAQ|SPY S&P500(SPY) AMEX|QQQ 나스닥100(QQQ) NASDAQ|SOXX 반도체(SOXX) NASDAQ|SOXL 반도체3배(SOXL) AMEX|TQQQ 나스닥3배(TQQQ) NASDAQ|SOXS 반도체인버스3배(SOXS) AMEX"""
KR = """005930.KS 삼성전자|000660.KS SK하이닉스|373220.KS LG에너지솔루션|207940.KS 삼성바이오로직스|005380.KS 현대차|000270.KS 기아|068270.KS 셀트리온|105560.KS KB금융|055550.KS 신한지주|035420.KS NAVER|035720.KS 카카오|012450.KS 한화에어로스페이스|329180.KS HD현대중공업|042660.KS 한화오션|034020.KS 두산에너빌리티|005490.KS POSCO홀딩스|051910.KS LG화학|006400.KS 삼성SDI|028260.KS 삼성물산|012330.KS 현대모비스|009150.KS 삼성전기|066570.KS LG전자|042700.KS 한미반도체|267260.KS HD현대일렉트릭|010140.KS 삼성중공업|079550.KS LIG넥스원|064350.KS 현대로템|015760.KS 한국전력|259960.KS 크래프톤|352820.KS 하이브|090430.KS 아모레퍼시픽|003230.KS 삼양식품|196170.KQ 알테오젠|247540.KQ 에코프로비엠|086520.KQ 에코프로|053800.KQ 안랩|277810.KQ 레인보우로보틱스"""
COIN = """BTC 비트코인|ETH 이더리움|XRP 리플|SOL 솔라나|BNB BNB|DOGE 도지코인|ADA 에이다|TRX 트론|LINK 체인링크|AVAX 아발란체|XLM 스텔라루멘|SUI 수이|HBAR 헤데라|BCH 비트코인캐시|NEAR 니어"""
def rows():
    out = []
    for g, s in (("미국", US), ("지수·ETF", ETF), ("한국", KR), ("코인", COIN)):
        for r in s.split("|"):
            p = r.split(" ")
            if g == "한국": tk, nm = p[0], " ".join(p[1:]); tv = "KRX:" + tk[:6]
            elif g == "코인": tk, nm = p[0] + "USDT", p[1]; tv = "BINANCE:" + tk
            else:
                tk, nm, ex = p[0], " ".join(p[1:-1]), p[-1]
                tv = {"^KS11": "KRX:KOSPI", "^SOX": "NASDAQ:SOX", "^KQ11": "KRX:KOSDAQ", "^GSPC": "SP:SPX", "^IXIC": "NASDAQ:IXIC", "^DJI": "DJ:DJI"}.get(tk, ex + ":" + tk.replace("-", "."))
            out.append((g, tk, nm, tv))
    return out
