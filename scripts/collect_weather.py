"""주요 채소 산지 기상(ASOS 시간자료) 2018-06 ~ 2026-11 → 일 단위로 묶어 저장.
환경변수 DATA_GO_KR_KEY 필요(data.go.kr 15057210 활용신청). 한 번에 999행이라 지점×월 단위로 부른다.

지점은 품목별 주산지를 보고 골랐다.
  대관령100  여름 고랭지 배추·무
  해남261  겨울 배추·대파 (진도175는 2019-09 이후 시간자료가 비어 있어 뺐다)
  제주184  겨울 무·당근·양배추
  밀양288·광주156  양파·마늘, 남부 시설채소
  이천203  상추·시금치 등 수도권 근교 시설채소
  청주131·대구143  감자·오이·호박 등 중부·남부 시설채소
  서울108  소비지 기준
API가 동시 접속이 많으면 연결을 끊어서 스레드 4개로 줄이고, 받은 달은 json 으로 남겨 두고 다시 돌리면 건너뛴다.
(처음엔 15개 지점으로 했다가 속도가 안 나와 10개로 줄였다.)
"""
import os, sys, json, time, threading, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor

OUT = sys.argv[1]
KEY = os.environ["DATA_GO_KR_KEY"]
URL = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
STN = {"100": "대관령", "261": "해남", "184": "제주", "288": "밀양",
       "156": "광주", "203": "이천", "131": "청주", "143": "대구", "108": "서울"}
CACHE = os.path.join(OUT, "weather_raw")
os.makedirs(CACHE, exist_ok=True)
keep = {"tm": "time", "stnId": "stn", "ta": "temp", "rn": "rain", "hm": "humid", "ws": "wind",
        "ss": "sun", "dsnw": "snow"}


_local = threading.local()


def session():
    # 스레드마다 연결을 재사용한다. 매번 새로 연결하면 TLS 연결 단계에서 자주 끊겼다.
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
    return _local.s


def fetch(job):
    stn, start = job
    cp = os.path.join(CACHE, f"{stn}_{start:%Y%m}.json")
    if os.path.exists(cp):
        return json.load(open(cp))
    end = min(start + pd.offsets.MonthEnd(0), pd.Timestamp("2026-12-15"))
    p = dict(serviceKey=KEY, pageNo=1, numOfRows=999, dataType="JSON", dataCd="ASOS", dateCd="HR",
             startDt=start.strftime("%Y%m%d"), startHh="00", endDt=end.strftime("%Y%m%d"), endHh="23", stnIds=stn)
    items = []
    for t in range(6):
        try:
            r = session().get(URL, params=p, timeout=60)
            items = r.json()["response"]["body"]["items"]["item"]
            break
        except Exception as e:
            print("retry", stn, start.date(), type(e).__name__, flush=True)
            _local.__dict__.pop("s", None)
            time.sleep(2 + t * 2)
    print(stn, start.date(), len(items), flush=True)
    rows = [{k: it.get(k) for k in keep} for it in items]
    if rows:
        json.dump(rows, open(cp, "w"), ensure_ascii=False)
    return rows


jobs = [(s, m) for s in STN for m in pd.date_range("2018-06-01", "2026-12-01", freq="MS")]
with ThreadPoolExecutor(3) as ex:
    rows = [r for part in ex.map(fetch, jobs) for r in part]
w = pd.DataFrame(rows).rename(columns=keep)
w["time"] = pd.to_datetime(w["time"])
w["stn"] = w["stn"].astype(str).map(STN)
for c in ["temp", "rain", "humid", "wind", "sun", "snow"]:
    w[c] = pd.to_numeric(w[c], errors="coerce")
w[["rain", "sun", "snow"]] = w[["rain", "sun", "snow"]].fillna(0)
w.to_parquet(f"{OUT}/weather_hourly.parquet", index=False)
w["date"] = w.time.dt.floor("D")
d = w.groupby(["stn", "date"]).agg(t_mean=("temp", "mean"), t_max=("temp", "max"), t_min=("temp", "min"),
                                   rain=("rain", "sum"), humid=("humid", "mean"), wind=("wind", "mean"),
                                   sun=("sun", "sum"), snow=("snow", "max"), n=("temp", "size")).reset_index()
d.to_parquet(f"{OUT}/weather_daily.parquet", index=False)
print(d.shape)
print(d.groupby("stn").agg(n=("date", "size"), first=("date", "min"), last=("date", "max")))
