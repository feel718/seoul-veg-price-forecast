"""가락시장 경매결과(OA-2662) 원본 CSV들을 읽어 주요 채소의 일별 kg당 가격 패널로 묶는다.

원본 형식이 해마다 조금씩 다르다.
- 2017~2018 일부 파일은 구분자가 ';' 이고, 2019 상반기 파일은 헤더만 ','·본문은 ';' 인 경우도 있다.
- 2024 중반까지는 품목명이 '[배추]배추(월동)' 처럼 대분류가 대괄호에 들어 있고, 이후엔 '배추' 만 있다.
- 단위는 '10kg', '.5kg', '500g', '1속' 처럼 제각각이라 kg 로 바꿀 수 있는 것만 쓴다.

사용: python build_auction.py <경매 압축 푼 폴더들의 상위 폴더> <출력 parquet>
"""
import io
import re
import sys
import glob
from multiprocessing import Pool

import numpy as np
import pandas as pd

ITEMS = ["배추", "무", "양파", "파", "감자", "당근", "오이", "상추",
         "시금치", "호박", "깻잎", "양배추", "토마토", "고추", "마늘"]
COLS = ["품목명", "단위", "등급", "가격", "산지", "친환경구분", "입력일"]


def unit_kg(u):
    u = str(u).strip().lower()
    m = re.fullmatch(r"(\d*\.?\d+)\s*kg", u)
    if m:
        return float(m.group(1))
    m = re.fullmatch(r"(\d*\.?\d+)\s*g", u)
    if m:
        return float(m.group(1)) / 1000
    return np.nan


def group_of(name):
    name = str(name).strip()
    m = re.match(r"\[([^\]]+)\]", name)
    return m.group(1).strip() if m else re.sub(r"\(.*", "", name).strip()


def grade_of(g):
    g = str(g)
    if g.startswith("특"):
        return "특"
    if g.startswith("상"):
        return "상"
    if g.startswith("보통") or g.startswith("중"):
        return "보통"
    return "기타"


def read_one(path):
    raw = open(path, "rb").read().decode("cp949", errors="replace")
    lines = raw.splitlines()
    body = lines[1:]
    sep = ";" if sum(l.count(";") for l in body[:50]) > sum(l.count(",") for l in body[:50]) else ","
    df = pd.read_csv(io.StringIO("\n".join(body)), sep=sep, header=None, names=COLS + ["x1", "x2", "x3"],
                     dtype=str, on_bad_lines="skip", engine="c")
    df["grp"] = df["품목명"].map(group_of)
    df = df[df["grp"].isin(ITEMS)].copy()
    df["kg"] = pd.to_numeric(df["단위"].astype(object).map(unit_kg), errors="coerce")
    df["price"] = pd.to_numeric(df["가격"], errors="coerce")
    df["date"] = pd.to_datetime(df["입력일"].str.strip(), format="%Y%m%d", errors="coerce")
    df["grade"] = df["등급"].map(grade_of)
    df = df.dropna(subset=["kg", "price", "date"])
    df = df[(df.kg > 0) & (df.price > 0)]
    df["ppk"] = df.price / df.kg
    df["origin"] = df["산지"].astype(str).str.strip().str.split().str[0]
    df["variety"] = df["품목명"].astype(str).str.replace(r"\[[^\]]+\]", "", regex=True).str.strip()
    return df[["date", "grp", "variety", "grade", "kg", "price", "ppk", "origin"]]


def main(root, out):
    files = sorted(glob.glob(f"{root}/u_*/*.csv"))
    print(len(files), "files")
    with Pool(8) as p:
        parts = p.map(read_one, files)
    df = pd.concat(parts, ignore_index=True)
    df["grp"] = df["grp"].astype("category")
    df["grade"] = df["grade"].astype("category")
    df.to_parquet(out, index=False)
    print(df.shape, df.date.min(), df.date.max())
    print(df.groupby(df.date.dt.year).size())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
