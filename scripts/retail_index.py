"""소매가(retail_raw.parquet) → 품목별 월 소매가 지수(로그, 연쇄).
품목 이름이 해마다 바뀌어서('상추 100g' → '상추(적상추) 100g', '배추(2.5~3kg)' → '배추(월동) 1포기' 등)
같은 이름끼리 전월 대비 로그 변화를 구하고, 그 달에 겹치는 이름들의 중앙값으로 이어 붙인다.
"""
import re
import numpy as np
import pandas as pd

RULE = {  # 도매 품목 → 소매 품목 이름 정규식
    "배추": r"^배추(?:\(2\.5~3kg\)|\((?:여름|가을|월동|봄|고랭지)\) 1포기| 1포기)",
    "무": r"^무(?:\(1kg\)|\((?:여름|가을|월동|봄|고랭지)\) 1개| 1개)",
    "양파": r"^양파(?: 1망|\(1\.5kg망\))", "감자": r"^감자 (?:100g|1kg)", "당근": r"^당근 1kg",
    "오이": r"^오이\(다다기\)", "상추": r"^상추.*100g", "시금치": r"^시금치 1단", "애호박": r"^호박\(인큐베이터\)",
    "파": r"^(?:대파 1(?:단|kg)|파 1단)", "깻잎": r"^깻잎 100g", "양배추": r"^양배추", "토마토": r"^토마토 1kg",
    "풋고추": r"^(?:청양고추 100g|풋고추)",
}


def retail_index(r):
    r = r.copy()
    r["ym"] = r.date.dt.to_period("M")
    out = []
    for item, pat in RULE.items():
        s = r[r.name.str.contains(pat, regex=True) & (r.price > 0)]
        if s.empty:
            continue
        m = s.groupby(["name", "ym"]).price.median().unstack(0)
        m = np.log(m).asfreq("M") if hasattr(m.index, "freq") else np.log(m)
        m = m.reindex(pd.period_range(m.index.min(), m.index.max(), freq="M"))
        d = m.diff().median(axis=1)          # 겹치는 이름들의 전월 대비 변화
        avail = m.notna().any(axis=1)
        idx = d.fillna(0).cumsum().where(avail)
        # 이전 달 자료가 없으면(공백) 변화율이 끊기므로 표시
        gap = avail & ~m.notna().any(axis=1).shift(1, fill_value=False)
        out.append(pd.DataFrame({"item": item, "ym": idx.index, "r_idx": idx.values, "r_d": d.where(~gap).values,
                                 "n_names": m.notna().sum(axis=1).values}))
    return pd.concat(out, ignore_index=True)
