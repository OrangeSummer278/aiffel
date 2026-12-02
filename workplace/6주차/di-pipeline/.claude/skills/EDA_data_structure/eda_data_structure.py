"""EDA_data_structure: CSV 한 파일의 구조(.info 형식), 숫자형 이상치(IQR, 표시만), 숫자 요약, 범주형 요약.

사용: python eda_data_structure.py <csv경로> [--out outputs/eda] [--iqr 1.5] [--top 10]
원본은 읽기만 한다. 결과는 --out 아래에만 쓴다. 행은 지우지 않는다.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--out", default="outputs/eda")
ap.add_argument("--iqr", type=float, default=1.5, help="IQR 배수 (로그 변환 없음)")
ap.add_argument("--top", type=int, default=10, help="범주가 많을 때 보여 줄 상위 개수")
a = ap.parse_args()

src = os.path.abspath(a.path)
out = os.path.abspath(a.out)
if out == os.path.dirname(src) or out.startswith(os.path.dirname(src) + os.sep):
    sys.exit(f"중단: 저장 경로({out})가 원본 폴더 안이다. 원본을 보호하려고 멈춘다.")
os.makedirs(out, exist_ok=True)
name = os.path.splitext(os.path.basename(src))[0]

df = pd.read_csv(src)
n = len(df)
print(f"## 사용한 기준: 숫자형 이상치=IQR×{a.iqr} (로그 변환 없음, 표시만) / "
      f"범주형=값별 건수와 비율, 고유값이 많으면 상위 {a.top}개")

# 1. 구조 (.info 형식)
print(f"\n## 1. 구조 (.info)")
print(f"행 {n}, 열 {df.shape[1]}, 메모리 약 {df.memory_usage(deep=True).sum() / 1024:.0f} KB")
rows = [(i, c, int(df[c].notna().sum()), str(df[c].dtype)) for i, c in enumerate(df.columns)]
print(pd.DataFrame(rows, columns=["#", "열", "non-null", "dtype"]).to_string(index=False))

def _is_date(s):
    s = s.dropna()
    if s.empty:
        return False
    try:
        d = pd.to_datetime(s, format="mixed", errors="coerce")
    except (ValueError, TypeError):
        return False
    return d.notna().mean() >= 0.99


def _is_id(c):
    return c == "id" or c.endswith("_id")


# 숫자로 저장돼도 식별자(이름이 id/_id)는 숫자형이 아니라 범주형(고유 개수만)으로 본다
num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not _is_id(c)]
dates = [c for c in df.columns if c not in num and not _is_id(c) and _is_date(df[c])]
cat = [c for c in df.columns if c not in num and c not in dates]

# 2. 숫자형
print("\n## 2. 숫자형")
if not num:
    print("(숫자형 열 없음)")
else:
    # 2-a 이상치 (IQR, 표시만)
    flags = pd.DataFrame(index=df.index)
    rows = []
    for c in num:
        s = df[c]
        q1, q3 = s.quantile(.25), s.quantile(.75)
        lo, hi = q1 - a.iqr * (q3 - q1), q3 + a.iqr * (q3 - q1)
        f = (s < lo) | (s > hi)
        flags[f"outlier_{c}"] = f
        rows.append((c, round(lo, 2), round(hi, 2), int(f.sum()), round(f.mean() * 100, 2)))
    print("\n### 2-a. 이상치 (IQR, 표시만)")
    print(pd.DataFrame(rows, columns=["열", "하한", "상한", "이상치 수", "%"]).to_string(index=False))

    # 2-b 숫자 요약
    print("\n### 2-b. 숫자 요약")
    desc = df[num].describe().T
    desc["왜도"] = df[num].skew()
    print(desc.round(2).to_string())

    # 저장: 원본 행을 그대로 두고 플래그 열만 붙인다
    df.join(flags).to_csv(os.path.join(out, f"{name}_outliers.csv"), index=False, encoding="utf-8-sig")
    k = min(len(num), 6)
    fg, ax = plt.subplots(1, k, figsize=(3.2 * k, 4), squeeze=False)
    for i, c in enumerate(num[:k]):
        ax[0][i].boxplot(df[c].dropna())
        ax[0][i].set_title(c, fontsize=9)
    fg.tight_layout()
    fg.savefig(os.path.join(out, f"{name}_boxplot.png"), dpi=120)

# 3. 날짜형
if dates:
    print("\n## 3. 날짜형")
    for c in dates:
        d = pd.to_datetime(df[c], format="mixed", errors="coerce")
        span = (d.max() - d.min()).days
        print(f"\n### {c}: {d.min()} ~ {d.max()} ({span}일), 빈 값 {int(d.isna().sum())}개")
        by_m = d.dt.to_period("M").value_counts().sort_index()
        print("월별 건수: " + ", ".join(f"{k}: {v}" for k, v in by_m.items()))

# 4. 범주형
print("\n## 4. 범주형")
if not cat:
    print("(범주형 열 없음)")
for c in cat:
    k_uniq = df[c].nunique()
    blank = int(df[c].isna().sum())
    # 식별자: 이름이 id 또는 _id로 끝나거나, 고유값이 거의 전부인 열 -> 고유 개수만
    if c == "id" or c.endswith("_id") or k_uniq / max(n, 1) >= 0.9:
        print(f"\n### {c} (식별자): 고유 {k_uniq}개, 빈 값 {blank}개")
        continue
    vc = df[c].fillna("(빈 값)").value_counts()
    t = pd.DataFrame({"값": vc.index.astype(str), "건수": vc.values, "비율%": (vc.values / n * 100).round(1)})
    if len(t) > a.top:
        rest = t.iloc[a.top:]
        tail = pd.DataFrame([{"값": f"(나머지 {len(rest)}개)", "건수": int(rest["건수"].sum()),
                              "비율%": round(rest["건수"].sum() / n * 100, 1)}])
        t = pd.concat([t.head(a.top), tail], ignore_index=True)
    print(f"\n### {c}: 고유 {k_uniq}개, 빈 값 {blank}개 (기준 {n}행)")
    print(t.to_string(index=False))

print(f"\n## 저장: {out}")
print(f"- {name}_outliers.csv (원본 행 그대로, 이상치 플래그 열 추가. 제거 없음)")
if num:
    print(f"- {name}_boxplot.png (숫자형 열 박스플롯, 로그 축 없음)")
