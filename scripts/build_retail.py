"""서울시 생필품 농수축산물 가격(OA-1170) 연도 파일들 → 품목별 월 소매가.
파일마다 따옴표·구분자(',' 또는 ';')가 달라서 본문 첫 줄을 보고 구분자를 정한다.
사용: python build_retail.py <원본 폴더> <출력 parquet>
"""
import io, sys, glob, re
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
parts = []
for f in sorted(glob.glob(f"{src}/seq*.bin")) + [f"{src}/oa1170.csv"]:
    raw = open(f, "rb").read().decode("cp949", errors="replace").replace("\r", "")
    lines = raw.split("\n")
    head = [c.strip().strip('"') for c in re.split(r'[,;]', lines[0])]
    sep = ";" if lines[1].count('";"') > lines[1].count('","') or (lines[1].count(";") > lines[1].count(",")) else ","
    d = pd.read_csv(io.StringIO("\n".join(lines[1:])), sep=sep, header=None, dtype=str, on_bad_lines="skip")
    d = d.iloc[:, :len(head)]
    d.columns = head[:d.shape[1]]
    d = d[["품목 이름", "가격(원)", "점검일자", "시장유형 구분(시장/마트) 이름", "시장/마트 이름"]]
    d.columns = ["name", "price", "date", "mtype", "market"]
    parts.append(d)
r = pd.concat(parts, ignore_index=True)
r["date"] = pd.to_datetime(r.date.astype(str).str.strip().str[:10], errors="coerce")
r["price"] = pd.to_numeric(r.price, errors="coerce")
r = r.dropna(subset=["date", "price"]).drop_duplicates()
r["name"] = r.name.astype(str).str.strip()
r.to_parquet(out, index=False)
print(len(r), r.date.min(), r.date.max())
print(r.groupby(r.date.dt.year).agg(n=("price", "size"), days=("date", "nunique")))
