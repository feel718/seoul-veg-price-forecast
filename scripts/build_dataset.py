"""주간 도매가 + 산지 날씨 → 모델용 데이터셋(dataset.parquet).

한 행 = (품목, 주). 주 t 의 피처는 모두 t 주 일요일까지 알 수 있는 값이고,
목표는 t+h 주 가격의 로그 변화(h = 1, 2, 4)다.

사용: python build_dataset.py <data 폴더>
"""
import sys
import numpy as np
import pandas as pd

D = sys.argv[1]

# 경매 산지(시도 첫 단어) → 날씨 관측소
ORIGIN_STN = {
    "강원": "대관령", "강원도": "대관령", "강원특별자치도": "대관령",
    "전남": "해남", "전라남도": "해남", "제주": "제주", "제주도": "제주", "제주특별자치도": "제주",
    "경남": "밀양", "경상남도": "밀양", "부산": "밀양", "울산": "밀양", "부산광역시": "밀양",
    "경북": "대구", "경상북도": "대구", "대구": "대구", "대구광역시": "대구",
    "전북": "광주", "전라북도": "광주", "전북특별자치도": "광주", "광주": "광주", "광주광역시": "광주",
    "충북": "청주", "충청북도": "청주", "충남": "청주", "충청남도": "청주", "대전": "청주", "세종": "청주",
    "경기": "이천", "경기도": "이천", "서울": "이천", "인천": "이천", "서울특별시": "이천", "인천광역시": "이천",
}
HORIZONS = [1, 2, 4]


# ---------------- 날씨 ----------------
w = pd.read_parquet(f"{D}/weather_daily.parquet")
w = w[w.n >= 18].copy()                       # 하루 18시간 이상 관측된 날만
w["doy"] = w.date.dt.dayofyear.clip(upper=365)
clim_src = w[(w.date >= "2018-07-01") & (w.date < "2026-01-01")]
clim = []
for stn, g in clim_src.groupby("stn"):
    m = g.groupby("doy")[["t_mean", "sun", "rain"]].mean().reindex(range(1, 366))
    m = pd.concat([m.iloc[-15:], m, m.iloc[:15]]).rolling(31, center=True, min_periods=10).mean().iloc[15:-15]
    m["stn"] = stn
    clim.append(m.reset_index())
clim = pd.concat(clim).rename(columns={"t_mean": "c_t", "sun": "c_sun", "rain": "c_rain"})
w = w.merge(clim, on=["stn", "doy"], how="left")
w["t_anom"] = w.t_mean - w.c_t
w["sun_anom"] = w.sun - w.c_sun
w["heavy"] = (w.rain >= 30).astype(int)
w["wet"] = (w.rain >= 1).astype(int)
w["heat"] = (w.t_max >= 33).astype(int)
w["cold"] = (w.t_min <= -10).astype(int)
w["week"] = w.date.dt.to_period("W-SUN").dt.start_time
wk = w.groupby(["stn", "week"]).agg(t_anom=("t_anom", "mean"), rain=("rain", "sum"), heavy=("heavy", "sum"),
                                    wet=("wet", "sum"), heat=("heat", "sum"), cold=("cold", "sum"),
                                    sun_anom=("sun_anom", "sum"), t_max=("t_max", "max"),
                                    t_min=("t_min", "min")).reset_index()
wk.to_parquet(f"{D}/weather_weekly.parquet", index=False)

feat = []
for stn, g in wk.groupby("stn"):
    g = g.set_index("week").asfreq("W-MON")
    out = pd.DataFrame(index=g.index)
    for k in [1, 2, 4, 8, 13]:
        r = g.rolling(k, min_periods=max(1, k // 2))
        out[f"t_anom_{k}"] = r.t_anom.mean()
        out[f"rain_{k}"] = r.rain.sum()
        out[f"sun_anom_{k}"] = r.sun_anom.sum()
        if k in (2, 4, 8):
            out[f"heavy_{k}"] = r.heavy.sum()
            out[f"wet_{k}"] = r.wet.sum()
            out[f"heat_{k}"] = r.heat.sum()
            out[f"cold_{k}"] = r.cold.sum()
    out["stn"] = stn
    feat.append(out.reset_index())
wf = pd.concat(feat)
wcols = [c for c in wf.columns if c not in ("week", "stn")]

# 전국 평균(10개 지점) 4·8주 이상치
nat = wf.groupby("week")[["t_anom_4", "rain_4", "sun_anom_4", "t_anom_8", "rain_8", "sun_anom_8"]].mean()
nat.columns = ["n_" + c for c in nat.columns]

# ---------------- 가격 ----------------
p = pd.read_parquet(f"{D}/prices_weekly.parquet")
rows = []
for item, g in p.groupby("item"):
    g = g.set_index("week").asfreq("W-MON")
    g["item"] = item
    lp = np.log(g.price)
    g["lp"] = lp
    for k in [1, 2, 4, 8, 13, 26, 52]:
        g[f"d{k}"] = lp - lp.shift(k)
    # 평년: 1·2·3년 전 같은 주(앞뒤 1주 포함) 평균
    past = pd.concat([lp.shift(52 * y + s) for y in (1, 2, 3) for s in (-1, 0, 1)], axis=1)
    g["rel_norm"] = lp - past.mean(axis=1)
    g["rel_52"] = lp - lp.rolling(52, min_periods=30).mean()
    g["vol8"] = lp.diff().rolling(8, min_periods=5).std()
    g["spread"] = np.log(g.p75 / g.p25)
    g["lots_ratio"] = np.log(g.lots / g.lots.shift(1).rolling(8, min_periods=4).median())
    for h in HORIZONS:
        g[f"y{h}"] = lp.shift(-h) - lp
        g[f"snaive{h}"] = lp.shift(52 - h) - lp.shift(52)     # 작년 같은 시기 h주 변화
    g["origin"] = g.origin.ffill(limit=4)
    rows.append(g.reset_index())
ds = pd.concat(rows, ignore_index=True)
ds = ds[ds.price.notna()]
ds["woy"] = ds.week.dt.isocalendar().week.astype(int)
ds["woy_sin"] = np.sin(2 * np.pi * ds.woy / 52.18)
ds["woy_cos"] = np.cos(2 * np.pi * ds.woy / 52.18)
ds["month"] = ds.week.dt.month
ds["stn"] = ds.origin.map(ORIGIN_STN).fillna("이천")
ds = ds.merge(wf, on=["week", "stn"], how="left").merge(nat, left_on="week", right_index=True, how="left")
ds["surge4"] = (ds.y4 > np.log(1.3)).astype(float).where(ds.y4.notna())

GROUP = {"상추": "잎채소", "시금치": "잎채소", "깻잎": "잎채소",
         "오이": "열매채소", "애호박": "열매채소", "토마토": "열매채소", "풋고추": "열매채소",
         "배추": "노지·저장", "무": "노지·저장", "양파": "노지·저장", "감자": "노지·저장",
         "당근": "노지·저장", "양배추": "노지·저장", "파": "노지·저장"}
ds["group"] = ds.item.map(GROUP)
ds.to_parquet(f"{D}/dataset.parquet", index=False)
print(ds.shape, ds.week.min(), ds.week.max())
print(ds.stn.value_counts().to_dict())
print("weather missing", ds[wcols].isna().mean().max().round(3))
