import sys
import logging

sys.path.extend(['..', '.'])
import kis_auth as ka
from domestic_stock_functions import inquire_price

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

# 모의투자(VPS) 인증
print("=== 모의투자(VPS) 인증 시도 ===")
ka.auth(svr="vps")
trenv = ka.getTREnv()
print(f"서버: {trenv.my_url}")
print(f"계좌: {trenv.my_acct}")

# 삼성전자(005930) 현재가 조회
print("\n=== 삼성전자(005930) 현재가 조회 ===")
df = inquire_price("demo", "J", "005930")

if not df.empty:
    row = df.iloc[0]
    print(f"종목명    : {row.get('hts_kor_isnm', 'N/A')}")
    print(f"현재가    : {int(row.get('stck_prpr', 0)):,} 원")
    print(f"전일대비  : {row.get('prdy_vrss', 'N/A')} ({row.get('prdy_ctrt', 'N/A')}%)")
    print(f"거래량    : {int(row.get('acml_vol', 0)):,}")
    print(f"시가      : {int(row.get('stck_oprc', 0)):,} 원")
    print(f"고가      : {int(row.get('stck_hgpr', 0)):,} 원")
    print(f"저가      : {int(row.get('stck_lwpr', 0)):,} 원")
    print("\n연결 확인: OK")
else:
    print("데이터 조회 실패")
