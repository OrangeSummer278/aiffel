"""첫 유효 주문 월 코호트별 30일 재구매율 + 첫 주문 쿠폰(campaign_code) 구분.

사용: python cohort_repurchase.py [데이터폴더]
원본 CSV는 읽기만 한다.
"""
import sys
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "input/data"
o = pd.read_csv(f"{D}/orders.csv", parse_dates=["order_ts"])
cu = pd.read_csv(f"{D}/customers.csv")
o = o.merge(cu, on="customer_id", how="left")

cv = o.order_id.str.startswith("C")
off = set(o.loc[cv, "ref_order_id"].dropna())
v = o[~((o.status == "canceled") | cv | o.order_id.isin(off))].sort_values("order_ts")

end = o.order_ts.max()
f = v.groupby("member_id").first()[["order_ts", "campaign_code"]]
f.columns = ["t0", "camp"]
nxt = v.join(f, on="member_id")
rep = nxt[(nxt.order_ts > nxt.t0) & (nxt.order_ts <= nxt.t0 + pd.Timedelta(days=30))].member_id.unique()
f["re30"] = f.index.isin(rep)
f["cohort"] = f.t0.dt.to_period("M").astype(str)
f["obs"] = f.t0 + pd.Timedelta(days=30) <= end
f["campaign"] = f.camp.fillna("없음")

print(f"데이터 마지막 시각: {end} | 유효 주문 {len(v)}건 | 첫 구매 고객 {len(f)}명")


def table(g):
    t = g.re30.agg(["size", "sum"]).rename(columns={"size": "고객", "sum": "재구매"})
    t["재구매율%"] = (t["재구매"] / t["고객"] * 100).round(1)
    return t


full = f.groupby("cohort").obs.all()
print("\n[코호트별] (비교 대상 = 30일 관찰이 모두 끝난 코호트)")
t = table(f.groupby("cohort"))
t["관찰완료"] = f.groupby("cohort").obs.sum()
t["비교대상"] = full.map({True: "O", False: "제외(관찰 미완료)"})
print(t.to_string())

print("\n[비교 대상 코호트 x 첫 주문 캠페인]")
print(table(f[f.cohort.isin(full[full].index)].groupby(["cohort", "campaign"])).to_string())
