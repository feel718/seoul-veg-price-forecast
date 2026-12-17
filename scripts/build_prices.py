"""경매 낱건(auction_veg.parquet) → 품목별 주간 도매가 패널(prices_weekly.parquet).

품목은 (분류, 포장 단위) 로 고정한다. 2024년 하반기부터 원자료에서 품종명이 빠지면서
'배추' 하나에 통배추·얼갈이·알배기가 다 섞여 나오는데, 포장 단위로 거르면 앞뒤가 이어진다.
등급은 특·상만 쓰고, kg당 가격의 중앙값을 주 단위(월~일)로 낸다.
"""
import sys
import pandas as pd

SPEC = {  # 표시 이름: (분류, kg)
    "배추": ("배추", 10), "무": ("무", 20), "양파": ("양파", 15), "감자": ("감자", 20),
    "당근": ("당근", 20), "양배추": ("양배추", 8), "파": ("파", 10), "오이": ("오이", 10),
    "애호박": ("호박", 8), "상추": ("상추", 4), "시금치": ("시금치", 4), "깻잎": ("깻잎", 2),
    "토마토": ("토마토", 5), "풋고추": ("고추", 10),
}
src, out = sys.argv[1], sys.argv[2]
d = pd.read_parquet(src, columns=["date", "grp", "grade", "kg", "ppk", "origin"])
d = d[d.grade.isin(["특", "상"]) & (d.date >= "2018-07-02")]
parts = []
for name, (g, kg) in SPEC.items():
    s = d[(d.grp == g) & (d.kg == kg)].copy()
    # 단위 입력 실수로 보이는 값(같은 주 중앙값의 1/5 미만, 5배 초과)은 버린다
    s["week"] = s.date.dt.to_period("W-SUN").dt.start_time
    med = s.groupby("week").ppk.transform("median")
    s = s[(s.ppk > med / 5) & (s.ppk < med * 5)]
    w = s.groupby("week").agg(price=("ppk", "median"), p25=("ppk", lambda x: x.quantile(.25)),
                              p75=("ppk", lambda x: x.quantile(.75)), lots=("ppk", "size"),
                              days=("date", "nunique")).reset_index()
    w["item"] = name
    # 주산지: 그 주 낱건 기준 최빈 시도
    top = s.groupby(["week", "origin"]).size().reset_index(name="n").sort_values("n").drop_duplicates("week", keep="last")
    w = w.merge(top[["week", "origin"]], on="week", how="left")
    parts.append(w)
p = pd.concat(parts, ignore_index=True)
p.to_parquet(out, index=False)
print(p.groupby("item").agg(weeks=("week", "size"), first=("week", "min"), last=("week", "max"),
                            lots_med=("lots", "median"), price_med=("price", "median")).round(0))
