"""폴더 이름에 한글이 있으면 curl이 인증서 파일을 못 읽는다. 영문 경로에 복사해 쓰게 한다(윈도우에서만 필요)."""
import os, sys, shutil, certifi
if sys.platform == "win32":
    D = os.path.join(os.environ.get("PUBLIC", r"C:\Users\Public"), "cacert_copy")
    os.makedirs(D, exist_ok=True)
    P = os.path.join(D, "cacert.pem")
    shutil.copyfile(certifi.where(), P)
    os.environ["CURL_CA_BUNDLE"] = os.environ["SSL_CERT_FILE"] = P
