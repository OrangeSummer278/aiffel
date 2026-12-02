"""9월 주문 요약 (context.md 공식 정의 기준). 원본 CSV는 읽기만 한다."""
import pandas as pd

D = "input/data/"
o = pd.read_csv(D + "orders.csv", parse_dates=["order_ts"])
it = pd.read_csv(D + "order_items.csv")
cu = pd.read_csv(D + "customers.csv")

o["amt"] = o.order_id.map((it.qty * it.unit_price).groupby(it.order_id).sum()).fillna(0)
o = o.merge(cu, on="customer_id", how="left")

is_cancel_voucher = o.order_id.str.startswith("C")
offset = set(o.loc[is_cancel_voucher, "ref_order_id"].dropna())
o["valid"] = ~((o.status == "canceled") | is_cancel_voucher | o.order_id.isin(offset))

o["ym"] = o.order_ts.dt.to_period("M")
print("status:", o.status.value_counts().to_dict())
print("취소전표:", is_cancel_voucher.sum(), "상쇄된 원주문:", len(offset))
print("중복 order_id:", o.order_id.duplicated().sum(), "| 아이템 없는 주문:", (o.amt == 0).sum())

g = o.groupby("ym")
t = pd.DataFrame({
    "전체행": g.size(),
    "유효주문": g.valid.sum(),
    "유효_주문회원수": o[o.valid].groupby("ym").member_id.nunique(),
    "순매출": o[o.valid].groupby("ym").amt.sum(),
})
print(t)

s = o[(o.ym == "2026-09")]
sv = s[s.valid]
print("\n9월 유효 주문 중 캠페인:", sv.campaign_code.fillna("없음").value_counts().to_dict())
print("9월 일평균 유효주문:", round(len(sv) / 30, 1))
